"""Repository for Versioned Scoring Runs and Historical Prediction Snapshots (TASK 4)."""

from datetime import datetime, timezone
import json
from typing import Any, Optional
import uuid

from sqlalchemy import func
from sqlalchemy.orm import Session

from backend.app.db.models.scoring_run import CustomerPredictionSnapshot, ScoringRun

COMPLETED_RUN_STATUSES = ("SUCCEEDED", "PARTIALLY_SUCCEEDED")


class ScoringRunRepository:
    def __init__(self, db: Session):
        self.db = db

    def create_run(
        self,
        model_name: str,
        model_version: str,
        triggered_by_user_id: Optional[str] = None,
        run_id: Optional[str] = None,
        schema_version: Optional[str] = None,
        feature_contract_version: Optional[str] = None,
        commit: bool = True,
    ) -> ScoringRun:
        now = datetime.now(timezone.utc)
        run = ScoringRun(
            id=run_id or str(uuid.uuid4()),
            status="PENDING",
            model_name=model_name,
            model_version=model_version,
            schema_version=schema_version,
            feature_contract_version=feature_contract_version,
            started_at=now,
            total_records=0,
            successful_records=0,
            failed_records=0,
            triggered_by_user_id=triggered_by_user_id,
            created_at=now,
            updated_at=now,
        )
        self.db.add(run)
        if commit:
            self.db.commit()
            self.db.refresh(run)
        return run

    def mark_running(
        self,
        run_id: str,
        total_records: int = 0,
        commit: bool = True,
    ) -> Optional[ScoringRun]:
        run = self.get_run_by_id(run_id)
        if not run:
            return None
        now = datetime.now(timezone.utc)
        run.status = "RUNNING"
        run.started_at = run.started_at or now
        run.total_records = total_records
        run.updated_at = now
        if commit:
            self.db.commit()
            self.db.refresh(run)
        return run

    def persist_prediction_batch(
        self,
        scoring_run_id: str,
        snapshots: list[dict[str, Any]],
        commit: bool = False,
    ) -> int:
        """Persist successful customer prediction snapshots idempotently within a scoring run."""
        if not snapshots:
            return 0

        existing_customer_ids = {
            row[0]
            for row in self.db.query(CustomerPredictionSnapshot.customer_id)
            .filter(CustomerPredictionSnapshot.scoring_run_id == scoring_run_id)
            .all()
        }

        now = datetime.now(timezone.utc)
        inserted = 0
        new_objects: list[CustomerPredictionSnapshot] = []
        for item in snapshots:
            cid = str(item["customer_id"])
            if cid in existing_customer_ids:
                continue
            existing_customer_ids.add(cid)

            metadata_val = item.get("metadata_json")
            if isinstance(metadata_val, dict):
                metadata_val = json.dumps(metadata_val)

            shap_val = item.get("shap_json")
            if isinstance(shap_val, (dict, list)):
                shap_val = json.dumps(shap_val)

            rec_val = item.get("recommendation_json")
            if isinstance(rec_val, dict):
                rec_val = json.dumps(rec_val)

            new_objects.append(
                CustomerPredictionSnapshot(
                    id=item.get("id") or str(uuid.uuid4()),
                    scoring_run_id=scoring_run_id,
                    customer_id=cid,
                    model_name=item["model_name"],
                    model_version=item["model_version"],
                    churn_probability=item["churn_probability"],
                    risk_tier=item["risk_tier"],
                    priority_score=item.get("priority_score"),
                    clv=item.get("clv"),
                    cluster_id=item.get("cluster_id"),
                    threshold=item.get("threshold", 0.50),
                    status="SUCCEEDED",
                    error_reason=None,
                    prediction_timestamp=item.get("prediction_timestamp") or now,
                    metadata_json=metadata_val,
                    shap_json=shap_val,
                    recommendation_json=rec_val,
                    created_at=now,
                )
            )
            inserted += 1

        if new_objects:
            self.db.add_all(new_objects)

        if commit:
            self.db.commit()
        return inserted

    def record_failed_records(
        self,
        scoring_run_id: str,
        model_name: str,
        model_version: str,
        failed_records: list[dict[str, str]],
        commit: bool = False,
    ) -> int:
        """Record per-customer inference failures without fabricating predictions."""
        if not failed_records:
            return 0

        existing_customer_ids = {
            row[0]
            for row in self.db.query(CustomerPredictionSnapshot.customer_id)
            .filter(CustomerPredictionSnapshot.scoring_run_id == scoring_run_id)
            .all()
        }

        now = datetime.now(timezone.utc)
        inserted = 0
        new_objects: list[CustomerPredictionSnapshot] = []
        for rec in failed_records:
            cid = str(rec.get("record_id", "unknown"))
            if cid in existing_customer_ids:
                continue
            existing_customer_ids.add(cid)
            new_objects.append(
                CustomerPredictionSnapshot(
                    id=str(uuid.uuid4()),
                    scoring_run_id=scoring_run_id,
                    customer_id=cid,
                    model_name=model_name,
                    model_version=model_version,
                    churn_probability=None,
                    risk_tier=None,
                    priority_score=None,
                    clv=None,
                    cluster_id=None,
                    status="FAILED",
                    error_reason=rec.get("reason", "Inference validation failed"),
                    prediction_timestamp=now,
                    created_at=now,
                )
            )
            inserted += 1

        if new_objects:
            self.db.add_all(new_objects)

        if commit:
            self.db.commit()
        return inserted

    def complete_run(
        self,
        run_id: str,
        total_records: int,
        successful_records: int,
        failed_records: int,
        status: Optional[str] = None,
        error_summary: Optional[str] = None,
        commit: bool = True,
    ) -> Optional[ScoringRun]:
        run = self.get_run_by_id(run_id)
        if not run:
            return None

        if status is None:
            if successful_records > 0 and failed_records == 0:
                resolved_status = "SUCCEEDED"
            elif successful_records > 0 and failed_records > 0:
                resolved_status = "PARTIALLY_SUCCEEDED"
            else:
                resolved_status = "FAILED"
        else:
            resolved_status = status

        now = datetime.now(timezone.utc)
        run.status = resolved_status
        run.total_records = total_records
        run.successful_records = successful_records
        run.failed_records = failed_records
        run.error_summary = error_summary
        run.completed_at = now
        run.updated_at = now
        if commit:
            self.db.commit()
            self.db.refresh(run)
        return run

    def fail_run(
        self,
        run_id: str,
        error_summary: str,
        total_records: int = 0,
        successful_records: int = 0,
        failed_records: int = 0,
        commit: bool = True,
    ) -> Optional[ScoringRun]:
        return self.complete_run(
            run_id=run_id,
            total_records=total_records,
            successful_records=successful_records,
            failed_records=failed_records,
            status="FAILED",
            error_summary=error_summary,
            commit=commit,
        )

    def get_run_by_id(self, run_id: str) -> Optional[ScoringRun]:
        if not run_id:
            return None
        return self.db.query(ScoringRun).filter(ScoringRun.id == run_id).first()

    def list_runs(
        self,
        limit: int = 20,
        offset: int = 0,
        status: Optional[str] = None,
        model_version: Optional[str] = None,
    ) -> tuple[list[ScoringRun], int]:
        query = self.db.query(ScoringRun)
        if status:
            query = query.filter(ScoringRun.status == status.strip().upper())
        if model_version:
            query = query.filter(ScoringRun.model_version == model_version.strip())

        total = query.count()
        items = (
            query.order_by(ScoringRun.created_at.desc())
            .offset(offset)
            .limit(limit)
            .all()
        )
        return items, total

    def get_customer_prediction_history(
        self,
        customer_id: str,
        limit: int = 20,
        offset: int = 0,
        model_version: Optional[str] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        include_failed: bool = False,
    ) -> tuple[list[CustomerPredictionSnapshot], int]:
        """Retrieve completed historical prediction snapshots for a customer, newest first."""
        query = (
            self.db.query(CustomerPredictionSnapshot)
            .join(ScoringRun, CustomerPredictionSnapshot.scoring_run_id == ScoringRun.id)
            .filter(
                CustomerPredictionSnapshot.customer_id == customer_id,
                ScoringRun.status.in_(COMPLETED_RUN_STATUSES),
            )
        )
        if not include_failed:
            query = query.filter(CustomerPredictionSnapshot.status == "SUCCEEDED")
        if model_version:
            query = query.filter(CustomerPredictionSnapshot.model_version == model_version.strip())
        if start_date:
            query = query.filter(CustomerPredictionSnapshot.prediction_timestamp >= start_date)
        if end_date:
            query = query.filter(CustomerPredictionSnapshot.prediction_timestamp <= end_date)

        total = query.count()
        items = (
            query.order_by(CustomerPredictionSnapshot.prediction_timestamp.desc())
            .offset(offset)
            .limit(limit)
            .all()
        )
        return items, total

    def get_latest_successful_prediction(
        self,
        customer_id: str,
    ) -> Optional[CustomerPredictionSnapshot]:
        """Retrieve the latest valid prediction snapshot from a completed scoring run."""
        cid = (customer_id or "").strip().lower()
        if not cid:
            return None
        return (
            self.db.query(CustomerPredictionSnapshot)
            .join(ScoringRun, CustomerPredictionSnapshot.scoring_run_id == ScoringRun.id)
            .filter(
                func.lower(CustomerPredictionSnapshot.customer_id) == cid,
                CustomerPredictionSnapshot.status == "SUCCEEDED",
                ScoringRun.status.in_(COMPLETED_RUN_STATUSES),
            )
            .order_by(
                CustomerPredictionSnapshot.prediction_timestamp.desc(),
                CustomerPredictionSnapshot.created_at.desc(),
            )
            .first()
        )
