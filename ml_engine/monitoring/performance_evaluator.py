"""Production Model Performance Evaluator and Degradation Detection Engine (TASK 10, TASK 20 PostgreSQL)."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
import uuid

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
import yaml

from backend.app.db.models.customer import Customer, CustomerScore
from backend.app.db.models.monitoring import PerformanceHistory
from backend.app.db.session import SessionLocal
from ml_engine.registry.model_registry import (
    ModelNotFoundError,
    ModelRegistry,
    RegistryCorruptedError,
)


def load_performance_rules_config() -> dict[str, Any]:
    """Load configurable performance degradation rules and threshold policies."""
    config_path = Path("ml_engine/config/performance_rules.yaml")
    if not config_path.exists():
        return {
            "f1_drop_warning": 0.05,
            "f1_drop_critical": 0.10,
            "roc_auc_drop_warning": 0.05,
            "roc_auc_drop_critical": 0.10,
            "precision_drop_warning": 0.05,
            "precision_drop_critical": 0.10,
            "recall_drop_warning": 0.05,
            "recall_drop_critical": 0.10,
        }
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _extract_numeric_metric(metrics_dict: dict[str, Any] | None, key: str) -> float | None:
    if not isinstance(metrics_dict, dict):
        return None
    val = metrics_dict.get(key)
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    return None


def _extract_offline_evaluation(model_info: dict[str, Any] | None) -> dict[str, Any] | None:
    """Extract genuine offline evaluation metrics bound to a specific model version."""
    if not isinstance(model_info, dict):
        return None
    raw_metrics = model_info.get("metrics") if isinstance(model_info.get("metrics"), dict) else {}
    extracted = {
        "precision": _extract_numeric_metric(raw_metrics, "precision"),
        "recall": _extract_numeric_metric(raw_metrics, "recall"),
        "f1": _extract_numeric_metric(raw_metrics, "f1"),
        "roc_auc": _extract_numeric_metric(raw_metrics, "roc_auc"),
        "pr_auc": _extract_numeric_metric(raw_metrics, "pr_auc"),
    }
    raw_cm = raw_metrics.get("confusion_matrix")
    cm = None
    if isinstance(raw_cm, dict) and all(k in raw_cm for k in ("tn", "fp", "fn", "tp")):
        cm = {
            "tn": int(raw_cm["tn"]),
            "fp": int(raw_cm["fp"]),
            "fn": int(raw_cm["fn"]),
            "tp": int(raw_cm["tp"]),
        }
    has_any = any(v is not None for v in extracted.values()) or cm is not None
    return {
        "model_name": model_info.get("model_name"),
        "model_version": model_info.get("version"),
        "evaluation_run_id": model_info.get("evaluation_run_id") or model_info.get("version"),
        "registered_at": model_info.get("registered_at"),
        "evaluation_status": "EVALUATED" if has_any else "NOT_EVALUATED",
        **extracted,
        "confusion_matrix": cm,
    }


class PerformanceEvaluator:
    """Production Model Performance Monitoring Engine (PostgreSQL / SQLAlchemy)."""

    def __init__(self, db_path: str | None = None):
        self.db_path = db_path
        self.rules = load_performance_rules_config()

    def evaluate_production_performance(
        self,
        model_name: str | None = None,
        model_version: str | None = None,
        threshold: float = 0.50,
    ) -> dict[str, Any]:
        """Perform statistical evaluation of production classification performance against ground-truth labels."""
        now_str = datetime.now(timezone.utc).isoformat()
        perf_id = f"PERF-{int(datetime.now(timezone.utc).timestamp() * 1000)}-{uuid.uuid4().hex[:4]}"

        registry = ModelRegistry()
        registry_status = "HEALTHY"
        integrity_verified = False
        model_info: dict[str, Any] | None = None

        try:
            if model_version:
                _, model_info = registry.get_model(version=model_version)
            else:
                model_info = registry.get_active_model_info()
            m_name = model_name or model_info.get("model_name")
            m_version = model_version or model_info.get("version")
            integrity_verified = registry.verify_integrity(m_version)
            if not integrity_verified:
                registry_status = "INTEGRITY_FAILED"
        except RegistryCorruptedError as exc:
            registry_status = "REGISTRY_CORRUPTED"
            m_name = model_name
            m_version = model_version
            model_info = None
            registry_error = str(exc)
        except (ModelNotFoundError, FileNotFoundError) as exc:
            registry_status = "NO_ACTIVE_MODEL"
            m_name = model_name
            m_version = model_version
            model_info = None
            registry_error = str(exc)
        else:
            registry_error = None

        offline_eval = _extract_offline_evaluation(model_info)
        baseline_metrics = (
            {
                "precision": offline_eval["precision"],
                "recall": offline_eval["recall"],
                "f1": offline_eval["f1"],
                "roc_auc": offline_eval["roc_auc"],
                "pr_auc": offline_eval["pr_auc"],
            }
            if offline_eval and offline_eval["evaluation_status"] == "EVALUATED"
            else None
        )

        # Query production prediction statistics and ground-truth labels separately
        session = SessionLocal()
        try:
            all_probs = [
                float(r[0])
                for r in session.query(CustomerScore.churn_probability)
                .filter(CustomerScore.churn_probability.isnot(None))
                .all()
            ]
            joined_records = (
                session.query(
                    CustomerScore.customer_id,
                    CustomerScore.churn_probability,
                    Customer.churn,
                )
                .join(Customer, CustomerScore.customer_id == Customer.customer_id)
                .filter(Customer.churn.isnot(None))
                .all()
            )
            rows = [
                {
                    "customer_id": r[0],
                    "churn_probability": r[1],
                    "actual_churn": r[2],
                }
                for r in joined_records
            ]
        finally:
            session.close()

        prob_dist = (
            {
                "min": round(float(np.min(all_probs)), 4),
                "max": round(float(np.max(all_probs)), 4),
                "mean": round(float(np.mean(all_probs)), 4),
                "median": round(float(np.median(all_probs)), 4),
                "std": round(float(np.std(all_probs)), 4),
            }
            if all_probs
            else None
        )
        predicted_positive_rate_pct = (
            round(float(np.mean(np.array(all_probs) >= threshold) * 100), 2)
            if all_probs
            else None
        )
        prediction_statistics = {
            "total_scored_subscribers": len(all_probs),
            "predicted_churn_rate_pct": predicted_positive_rate_pct,
            "probability_distribution": prob_dist,
            "threshold": threshold,
        }

        if model_info is None:
            return {
                "performance_id": perf_id,
                "timestamp": now_str,
                "model_name": m_name,
                "model_version": m_version,
                "registry_status": registry_status,
                "integrity_verified": False,
                "status": "UNAVAILABLE",
                "evaluation_status": "NOT_EVALUATED",
                "sample_size": len(rows),
                "sample_count": len(rows),
                "threshold": threshold,
                "decision_threshold": threshold,
                "ground_truth_available": False,
                "offline_evaluation": None,
                "prediction_statistics": prediction_statistics,
                "production_performance": None,
                "metrics": None,
                "baseline": None,
                "baseline_comparison": {},
                "deltas": None,
                "confusion_matrix": None,
                "probability_distribution": prob_dist,
                "alerts": [
                    {
                        "severity": "CRITICAL",
                        "title": "Active Model Metadata Unavailable",
                        "message": registry_error or "No active model found in registry.",
                        "timestamp": now_str,
                    }
                ],
                "recommended_action": "Register and promote a valid model artifact in the model registry before evaluating performance.",
            }

        if not rows or len(rows) < 5:
            alerts = [
                {
                    "severity": "WARNING",
                    "title": "Ground-Truth Labels Unavailable",
                    "message": f"Only {len(rows)} labeled production records found. Minimum 5 required for ground-truth evaluation.",
                    "timestamp": now_str,
                }
            ]
            if not integrity_verified:
                alerts.append(
                    {
                        "severity": "CRITICAL",
                        "title": "Model Artifact Integrity Check Failed",
                        "message": f"SHA-256 verification failed or checksum missing for model '{m_version}'.",
                        "timestamp": now_str,
                    }
                )
            return {
                "performance_id": perf_id,
                "timestamp": now_str,
                "model_name": m_name,
                "model_version": m_version,
                "registry_status": registry_status,
                "integrity_verified": integrity_verified,
                "status": "UNAVAILABLE",
                "evaluation_status": "NOT_EVALUATED",
                "sample_size": len(rows),
                "sample_count": len(rows),
                "threshold": threshold,
                "decision_threshold": threshold,
                "ground_truth_available": False,
                "offline_evaluation": offline_eval,
                "prediction_statistics": prediction_statistics,
                "production_performance": None,
                "metrics": None,
                "baseline": baseline_metrics,
                "baseline_comparison": {},
                "deltas": None,
                "confusion_matrix": None,
                "probability_distribution": prob_dist,
                "alerts": alerts,
                "recommended_action": "Collect ground-truth churn outcomes before evaluating production classification metrics.",
            }

        y_true = np.array([int(r["actual_churn"]) for r in rows])
        y_prob = np.array([float(r["churn_probability"]) for r in rows])
        y_pred = (y_prob >= threshold).astype(int)

        prec = round(float(precision_score(y_true, y_pred, zero_division=0)), 4)
        rec = round(float(recall_score(y_true, y_pred, zero_division=0)), 4)
        f1 = round(float(f1_score(y_true, y_pred, zero_division=0)), 4)
        acc = round(float(accuracy_score(y_true, y_pred)), 4)

        has_both_classes = len(np.unique(y_true)) >= 2
        roc_auc: float | None = None
        pr_auc: float | None = None
        lloss: float | None = None
        if has_both_classes:
            try:
                roc_auc = round(float(roc_auc_score(y_true, y_prob)), 4)
            except Exception:
                roc_auc = None
            try:
                pr_auc = round(float(average_precision_score(y_true, y_prob)), 4)
            except Exception:
                pr_auc = None
            try:
                lloss = round(float(log_loss(y_true, y_prob)), 4)
            except Exception:
                lloss = None

        clf_metrics = {
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "accuracy": acc,
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "log_loss": lloss,
        }

        # Compare against genuine offline baseline metrics only when both are available
        base_comp: dict[str, Any] = {}
        alerts: list[dict[str, Any]] = []
        is_critical = False
        is_warning = False

        if not integrity_verified:
            is_warning = True
            alerts.append(
                {
                    "severity": "WARNING",
                    "title": "Model Artifact Integrity Check Failed",
                    "message": f"SHA-256 verification failed or checksum missing for model '{m_version}'.",
                    "timestamp": now_str,
                }
            )

        for metric_name in ["f1", "roc_auc", "precision", "recall", "pr_auc"]:
            current_val = clf_metrics.get(metric_name)
            base_val = baseline_metrics.get(metric_name) if baseline_metrics else None
            if current_val is None or base_val is None:
                continue

            delta = round(current_val - base_val, 4)
            pct_change = round((delta / base_val * 100) if base_val > 0 else 0.0, 2)

            warn_thresh = self.rules.get(f"{metric_name}_drop_warning", 0.05)
            crit_thresh = self.rules.get(f"{metric_name}_drop_critical", 0.10)

            metric_status = "HEALTHY"
            if delta < -crit_thresh:
                metric_status = "CRITICAL_DROP"
                is_critical = True
                alerts.append(
                    {
                        "severity": "CRITICAL",
                        "title": f"Critical Degradation in {metric_name.upper()}",
                        "message": f"{metric_name.upper()} dropped by {abs(delta):.4f} ({abs(pct_change):.1f}%) from baseline {base_val:.4f} to {current_val:.4f}.",
                        "timestamp": now_str,
                    }
                )
            elif delta < -warn_thresh:
                metric_status = "WARNING_DROP"
                is_warning = True
                alerts.append(
                    {
                        "severity": "WARNING",
                        "title": f"Warning: Degradation in {metric_name.upper()}",
                        "message": f"{metric_name.upper()} dropped by {abs(delta):.4f} ({abs(pct_change):.1f}%) from baseline {base_val:.4f} to {current_val:.4f}.",
                        "timestamp": now_str,
                    }
                )

            base_comp[metric_name] = {
                "current": current_val,
                "baseline": base_val,
                "delta": delta,
                "pct_change": pct_change,
                "status": metric_status,
            }

        if is_critical:
            status = "CRITICAL"
            recommendation = (
                "Significant performance degradation detected. Trigger model retraining and inspect production feature drift."
            )
        elif is_warning:
            status = "WARNING"
            recommendation = (
                "Moderate performance degradation or integrity warning detected. Verify model artifact integrity and feature distributions."
            )
        else:
            status = "HEALTHY"
            recommendation = "Model performance is within the expected SLA benchmarks. Continuous monitoring active."

        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        cm_dict = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}

        actual_churn_rate_pct = round(float(y_true.mean() * 100), 2)
        predicted_churn_rate_pct = round(float(y_pred.mean() * 100), 2)
        churn_rate_diff_pct = round(predicted_churn_rate_pct - actual_churn_rate_pct, 2)

        deltas_dict = (
            {
                "precision_delta": base_comp.get("precision", {}).get("delta"),
                "recall_delta": base_comp.get("recall", {}).get("delta"),
                "f1_delta": base_comp.get("f1", {}).get("delta"),
                "roc_auc_delta": base_comp.get("roc_auc", {}).get("delta"),
                "pr_auc_delta": base_comp.get("pr_auc", {}).get("delta"),
            }
            if base_comp
            else None
        )

        labeled_prob_dist = {
            "min": round(float(np.min(y_prob)), 4),
            "max": round(float(np.max(y_prob)), 4),
            "mean": round(float(np.mean(y_prob)), 4),
            "median": round(float(np.median(y_prob)), 4),
            "std": round(float(np.std(y_prob)), 4),
        }

        production_performance = {
            "sample_count": len(rows),
            "threshold": threshold,
            "metrics": clf_metrics,
            "confusion_matrix": cm_dict,
            "churn_rate_analysis": {
                "actual_churn_rate_pct": actual_churn_rate_pct,
                "predicted_churn_rate_pct": predicted_churn_rate_pct,
                "churn_rate_diff_pct": churn_rate_diff_pct,
            },
        }

        result = {
            "performance_id": perf_id,
            "timestamp": now_str,
            "model_name": m_name,
            "model_version": m_version,
            "registry_status": registry_status,
            "integrity_verified": integrity_verified,
            "status": status,
            "evaluation_status": "EVALUATED",
            "sample_size": len(rows),
            "sample_count": len(rows),
            "threshold": threshold,
            "decision_threshold": threshold,
            "ground_truth_available": True,
            "offline_evaluation": offline_eval,
            "prediction_statistics": prediction_statistics,
            "production_performance": production_performance,
            "metrics": clf_metrics,
            "baseline": baseline_metrics,
            "baseline_comparison": base_comp,
            "deltas": deltas_dict,
            "confusion_matrix": cm_dict,
            "churn_rate_analysis": production_performance["churn_rate_analysis"],
            "probability_distribution": labeled_prob_dist,
            "alerts": alerts if alerts else [
                {
                    "severity": "INFO",
                    "title": "Model Performance Healthy",
                    "message": f"Classification metrics (F1={clf_metrics['f1']}, Recall={clf_metrics['recall']}) within SLA targets.",
                    "timestamp": now_str,
                }
            ],
            "recommended_action": recommendation,
        }

        if m_name and m_version:
            session = SessionLocal()
            try:
                perf_record = PerformanceHistory(
                    performance_id=perf_id,
                    timestamp=now_str,
                    model_name=m_name,
                    model_version=m_version,
                    status=status,
                    precision=clf_metrics["precision"],
                    recall=clf_metrics["recall"],
                    f1=clf_metrics["f1"],
                    roc_auc=clf_metrics["roc_auc"],
                    pr_auc=clf_metrics["pr_auc"],
                    report_json=json.dumps(result),
                )
                session.merge(perf_record)
                session.commit()
            except Exception:
                session.rollback()
            finally:
                session.close()

        return result

    def get_performance_history(self, limit: int = 10) -> list[dict[str, Any]]:
        """Retrieve historical performance evaluation runs."""
        session = SessionLocal()
        try:
            records = session.query(PerformanceHistory).order_by(
                PerformanceHistory.id.desc()
            ).limit(limit).all()

            history = []
            for r in records:
                history.append(
                    {
                        "performance_id": r.performance_id,
                        "timestamp": r.timestamp,
                        "model_name": r.model_name,
                        "model_version": r.model_version,
                        "status": r.status,
                        "precision": r.precision,
                        "recall": r.recall,
                        "f1": r.f1,
                        "roc_auc": r.roc_auc,
                        "pr_auc": r.pr_auc,
                    }
                )
            return history
        finally:
            session.close()
