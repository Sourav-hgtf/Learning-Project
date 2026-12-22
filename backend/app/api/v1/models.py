from typing import Any
from fastapi import APIRouter, Depends, HTTPException, Path
from backend.app.core.audit import log_audit_event
from backend.app.core.rate_limiter import rate_limit_admin, rate_limit_read
from backend.app.core.rbac import UserContext, require_roles
from backend.app.schemas.model_metrics import (
    ConfusionMatrixData,
    FeatureDriftItem,
    MetricRun,
    ModelMetricsResponse,
)
from ml_engine.monitoring.drift_detector import DriftDetector
from ml_engine.monitoring.performance_evaluator import PerformanceEvaluator
from ml_engine.registry.model_registry import (
    ModelNotFoundError,
    ModelRegistry,
    RegistryCorruptedError,
)

router = APIRouter()


def _extract_metric_value(metrics: dict[str, Any], key: str) -> float | None:
    val = metrics.get(key)
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    return None


def _build_metric_run(m: dict[str, Any], integrity_verified: bool) -> MetricRun:
    raw_metrics = m.get("metrics") if isinstance(m.get("metrics"), dict) else {}
    precision = _extract_metric_value(raw_metrics, "precision")
    recall = _extract_metric_value(raw_metrics, "recall")
    f1 = _extract_metric_value(raw_metrics, "f1")
    roc_auc = _extract_metric_value(raw_metrics, "roc_auc")
    pr_auc = _extract_metric_value(raw_metrics, "pr_auc")

    raw_cm = raw_metrics.get("confusion_matrix")
    cm = None
    if isinstance(raw_cm, dict) and all(k in raw_cm for k in ("tn", "fp", "fn", "tp")):
        cm = ConfusionMatrixData(
            tn=int(raw_cm["tn"]),
            fp=int(raw_cm["fp"]),
            fn=int(raw_cm["fn"]),
            tp=int(raw_cm["tp"]),
        )

    has_metrics = any(v is not None for v in (precision, recall, f1, roc_auc, pr_auc)) or cm is not None
    return MetricRun(
        version=m["version"],
        model_name=m["model_name"],
        registered_at=m.get("registered_at", ""),
        status=m.get("status", "CANDIDATE"),
        evaluation_status="EVALUATED" if has_metrics else "NOT_EVALUATED",
        evaluation_run_id=m.get("evaluation_run_id") or m["version"],
        integrity_verified=integrity_verified,
        precision=precision,
        recall=recall,
        f1=f1,
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        confusion_matrix=cm,
    )


@router.get("/model-info")
@router.get("/models/registry")
def get_model_registry(
    current_user: UserContext = Depends(require_roles(["Admin", "ModelManager", "Analyst", "RetentionManager", "Operations", "Viewer"])),
):
    """GET /api/v1/model-info - Return authoritative metadata for the active production model."""
    registry = ModelRegistry()
    try:
        active_info = registry.get_active_model_info()
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"No active production model found: {exc}")
    except RegistryCorruptedError as exc:
        raise HTTPException(status_code=503, detail=f"Model registry metadata is corrupted: {exc}")

    version = active_info["version"]
    integrity_ok = registry.verify_integrity(version)
    metric_run = _build_metric_run(active_info, integrity_verified=integrity_ok)
    raw_metrics = active_info.get("metrics") if isinstance(active_info.get("metrics"), dict) else {}

    return {
        "status": "SUCCESS" if integrity_ok else "INTEGRITY_FAILED",
        "model_ready": integrity_ok,
        "model_name": active_info["model_name"],
        "model_version": version,
        "registered_at": active_info.get("registered_at"),
        "model_status": active_info.get("status", "PROMOTED"),
        "evaluation_status": metric_run.evaluation_status,
        "evaluation_run_id": metric_run.evaluation_run_id,
        "metrics": raw_metrics if metric_run.evaluation_status == "EVALUATED" else None,
        "feature_count": len(active_info.get("feature_names", [])),
        "hyperparameters": active_info.get("hyperparameters", {}),
        "sha256": active_info.get("sha256") or None,
        "integrity_verified": integrity_ok,
        "threshold": active_info.get("threshold", 0.50),
    }


@router.get("/monitoring/status")
@router.get("/monitoring/drift")
def get_monitoring_status(
    current_user: UserContext = Depends(require_roles(["Admin", "ModelManager", "Analyst", "RetentionManager", "Operations", "Viewer"])),
):
    """GET /api/v1/monitoring/status - Real-time feature drift & statistical model monitoring analysis."""
    registry = ModelRegistry()
    try:
        active_m = registry.get_active_model_info()
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"No active production model found: {exc}")
    except RegistryCorruptedError as exc:
        raise HTTPException(status_code=503, detail=f"Model registry metadata is corrupted: {exc}")

    detector = DriftDetector()
    return detector.run_drift_analysis(
        model_name=active_m["model_name"],
        model_version=active_m["version"],
    )


@router.get("/monitoring/history")
def get_monitoring_history(
    limit: int = 10,
    current_user: UserContext = Depends(require_roles(["Admin", "ModelManager", "Analyst", "RetentionManager", "Operations", "Viewer"])),
):
    """GET /api/v1/monitoring/history - Retrieve historical monitoring run logs."""
    detector = DriftDetector()
    return detector.get_monitoring_history(limit=limit)


@router.post("/monitoring/run")
def trigger_monitoring_run(
    current_user: UserContext = Depends(require_roles(["Admin", "ModelManager", "Analyst"])),
):
    """POST /api/v1/monitoring/run - Execute immediate data drift calculation and persist run."""
    registry = ModelRegistry()
    try:
        active_m = registry.get_active_model_info()
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"No active production model found: {exc}")
    except RegistryCorruptedError as exc:
        raise HTTPException(status_code=503, detail=f"Model registry metadata is corrupted: {exc}")

    model_name = active_m["model_name"]
    model_version = active_m["version"]
    detector = DriftDetector()
    result = detector.run_drift_analysis(
        model_name=model_name,
        model_version=model_version,
    )
    log_audit_event(
        actor_email=current_user.email,
        actor_role=current_user.role,
        action="MONITORING_RUN",
        target_resource=f"model:{model_version}",
        details=f"Executed data drift scan: Status {result['status']}, Score {result['overall_score']}",
        model_version=model_version,
        event_type="MONITORING_RUN",
        status="SUCCESS",
    )
    return {"status": "SUCCESS", "run": result}


@router.get("/monitoring/performance")
def get_performance_monitoring(
    threshold: float = 0.50,
    current_user: UserContext = Depends(require_roles(["Admin", "ModelManager", "Analyst", "RetentionManager", "Operations", "Viewer"])),
):
    """TASK 9: GET /api/v1/monitoring/performance - Production classification quality evaluation."""
    evaluator = PerformanceEvaluator()
    return evaluator.evaluate_production_performance(threshold=threshold)


@router.get("/monitoring/performance/history")
def get_performance_history(
    limit: int = 10,
    current_user: UserContext = Depends(require_roles(["Admin", "ModelManager", "Analyst", "RetentionManager", "Operations", "Viewer"])),
):
    """TASK 9: GET /api/v1/monitoring/performance/history - Historical performance run logs."""
    evaluator = PerformanceEvaluator()
    return evaluator.get_performance_history(limit=limit)


@router.post("/monitoring/performance/run")
def trigger_performance_run(
    threshold: float = 0.50,
    current_user: UserContext = Depends(require_roles(["Admin", "ModelManager", "Analyst"])),
):
    """TASK 9: POST /api/v1/monitoring/performance/run - Execute model performance evaluation scan."""
    evaluator = PerformanceEvaluator()
    result = evaluator.evaluate_production_performance(threshold=threshold)
    m_version = result.get("model_version")
    log_audit_event(
        actor_email=current_user.email,
        actor_role=current_user.role,
        action="PERFORMANCE_EVALUATION",
        target_resource=f"model:{m_version or 'unavailable'}",
        details=f"Executed performance evaluation: Status {result['status']}",
        model_version=m_version,
        event_type="PERFORMANCE_EVALUATION",
        status="SUCCESS" if result["status"] != "UNAVAILABLE" else "WARNING",
    )
    return {"status": "SUCCESS", "run": result}


@router.get("/models/metrics", response_model=ModelMetricsResponse)
def get_model_metrics(
    current_user: UserContext = Depends(require_roles(["Admin", "ModelManager", "Analyst", "RetentionManager", "Operations", "Viewer", "Executive"])),
):
    """TICKET-505 / TASK 8 / TASK 9: GET /api/v1/models/metrics (authoritative offline evaluation & drift)."""
    registry = ModelRegistry()
    try:
        all_models = registry.list_models()
    except RegistryCorruptedError as exc:
        raise HTTPException(status_code=503, detail=f"Model registry metadata is corrupted: {exc}")

    try:
        active_info = registry.get_active_model_info()
    except ModelNotFoundError:
        active_info = None
    except RegistryCorruptedError as exc:
        raise HTTPException(status_code=503, detail=f"Model registry metadata is corrupted: {exc}")

    history: list[MetricRun] = []
    offline_evaluation: MetricRun | None = None
    active_version = active_info["version"] if active_info else None
    active_name = active_info["model_name"] if active_info else None

    for m in all_models:
        if not isinstance(m, dict) or not m.get("version") or not m.get("model_name"):
            raise HTTPException(
                status_code=503,
                detail="Model registry metadata contains an incomplete or corrupted model entry.",
            )
        m_integrity = registry.verify_integrity(m["version"])
        run_item = _build_metric_run(m, integrity_verified=m_integrity)
        history.append(run_item)
        if active_version and m["version"] == active_version:
            offline_evaluation = run_item

    if not active_info or not active_version or not active_name:
        return ModelMetricsResponse(
            current_model_version=None,
            promoted_model_name=None,
            registry_status="NO_ACTIVE_MODEL",
            integrity_verified=False,
            offline_evaluation=None,
            history=history,
            drift_report=[],
        )

    integrity_ok = registry.verify_integrity(active_version)
    registry_status = "HEALTHY" if integrity_ok else "INTEGRITY_FAILED"

    detector = DriftDetector()
    real_drift = detector.run_drift_analysis(model_name=active_name, model_version=active_version)

    drift_items = []
    for f in real_drift.get("features", []):
        b_mean = f.get("baseline_stats", {}).get("mean", 0.0)
        c_mean = f.get("current_stats", {}).get("mean", 0.0)
        drift_items.append(
            FeatureDriftItem(
                feature_name=f["name"],
                baseline_mean=b_mean,
                current_mean=c_mean,
                drift_score=f["drift_score"],
                status="DRIFTING" if f["drift_detected"] else "STABLE",
            )
        )

    return ModelMetricsResponse(
        current_model_version=active_version,
        promoted_model_name=active_name,
        registry_status=registry_status,
        integrity_verified=integrity_ok,
        offline_evaluation=offline_evaluation,
        history=history,
        drift_report=drift_items,
    )


@router.post("/models/promote/{version}", dependencies=[Depends(rate_limit_admin)])
def promote_model_version(
    version: str = Path(..., pattern=r"^[a-zA-Z0-9_.-]+$", min_length=1, max_length=100, description="Model version identifier"),
    current_user: UserContext = Depends(require_roles(["Admin", "ModelManager", "Analyst"])),
):
    """Promote a registered model version to active production model."""
    if ".." in version or "/" in version or "\\" in version:
        raise HTTPException(status_code=400, detail="Invalid model version identifier.")

    registry = ModelRegistry()
    try:
        promoted_info = registry.promote_model(version)
        log_audit_event(
            actor_email=current_user.email,
            actor_role=current_user.role,
            action="MODEL_PROMOTION",
            target_resource=f"model:{version}",
            details=f"Promoted model {version} ({promoted_info['model_name']})",
            model_version=version,
            event_type="MODEL_PROMOTION",
            status="SUCCESS",
        )
        return {"status": "SUCCESS", "promoted": promoted_info}
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except RegistryCorruptedError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
