"""Versioned Scoring Run and Customer Prediction Snapshot ORM Models (TASK 4)."""

from datetime import datetime, timezone
import uuid
from sqlalchemy import (
    CheckConstraint,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from backend.app.db.base import Base


SCORING_RUN_STATUSES = (
    "PENDING",
    "RUNNING",
    "SUCCEEDED",
    "PARTIALLY_SUCCEEDED",
    "FAILED",
)


class ScoringRun(Base):
    """Persistent execution record for each batch scoring run."""

    __tablename__ = "scoring_runs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('PENDING', 'RUNNING', 'SUCCEEDED', 'PARTIALLY_SUCCEEDED', 'FAILED')",
            name="ck_scoring_runs_status",
        ),
    )

    id = Column(String(64), primary_key=True, index=True, default=lambda: str(uuid.uuid4()))
    status = Column(String(32), nullable=False, default="PENDING", index=True)
    model_name = Column(String(128), nullable=False)
    model_version = Column(String(64), nullable=False, index=True)
    schema_version = Column(String(32), nullable=True)
    feature_contract_version = Column(String(32), nullable=True)
    started_at = Column(DateTime(timezone=True), nullable=True, index=True)
    completed_at = Column(DateTime(timezone=True), nullable=True)
    total_records = Column(Integer, nullable=False, default=0)
    successful_records = Column(Integer, nullable=False, default=0)
    failed_records = Column(Integer, nullable=False, default=0)
    error_summary = Column(Text, nullable=True)
    triggered_by_user_id = Column(
        String(64),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    updated_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


class CustomerPredictionSnapshot(Base):
    """Immutable versioned customer prediction snapshot bound to a ScoringRun."""

    __tablename__ = "customer_prediction_snapshots"
    __table_args__ = (
        UniqueConstraint("scoring_run_id", "customer_id", name="uq_snapshot_run_customer"),
        Index("ix_snapshot_customer_ts", "customer_id", "prediction_timestamp"),
        Index("ix_snapshot_run_status", "scoring_run_id", "status"),
    )

    id = Column(String(64), primary_key=True, default=lambda: str(uuid.uuid4()))
    scoring_run_id = Column(
        String(64),
        ForeignKey("scoring_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    customer_id = Column(String(128), nullable=False, index=True)
    model_name = Column(String(128), nullable=False)
    model_version = Column(String(64), nullable=False, index=True)
    churn_probability = Column(Float, nullable=True)
    risk_tier = Column(String(32), nullable=True, index=True)
    priority_score = Column(Float, nullable=True)
    clv = Column(Float, nullable=True)
    cluster_id = Column(Integer, nullable=True)
    threshold = Column(Float, nullable=False, default=0.50)
    status = Column(String(16), nullable=False, default="SUCCEEDED", index=True)
    error_reason = Column(Text, nullable=True)
    prediction_timestamp = Column(DateTime(timezone=True), nullable=False, index=True)
    metadata_json = Column(Text, nullable=True)
    shap_json = Column(Text, nullable=True)
    recommendation_json = Column(Text, nullable=True)
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
