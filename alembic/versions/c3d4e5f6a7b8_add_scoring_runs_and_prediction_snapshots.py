"""Add scoring_runs and customer_prediction_snapshots tables

Revision ID: c3d4e5f6a7b8
Revises: b2c3d4e5f6a7
Create Date: 2026-12-22 22:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "c3d4e5f6a7b8"
down_revision: Union[str, Sequence[str], None] = "b2c3d4e5f6a7"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create scoring_runs and customer_prediction_snapshots tables."""
    op.create_table(
        "scoring_runs",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("model_name", sa.String(length=128), nullable=False),
        sa.Column("model_version", sa.String(length=64), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("total_records", sa.Integer(), nullable=False),
        sa.Column("successful_records", sa.Integer(), nullable=False),
        sa.Column("failed_records", sa.Integer(), nullable=False),
        sa.Column("error_summary", sa.Text(), nullable=True),
        sa.Column("triggered_by_user_id", sa.String(length=64), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "status IN ('PENDING', 'RUNNING', 'SUCCEEDED', 'PARTIALLY_SUCCEEDED', 'FAILED')",
            name="ck_scoring_runs_status",
        ),
        sa.ForeignKeyConstraint(["triggered_by_user_id"], ["users.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_scoring_runs_id"), "scoring_runs", ["id"], unique=False)
    op.create_index(op.f("ix_scoring_runs_model_version"), "scoring_runs", ["model_version"], unique=False)
    op.create_index(op.f("ix_scoring_runs_started_at"), "scoring_runs", ["started_at"], unique=False)
    op.create_index(op.f("ix_scoring_runs_status"), "scoring_runs", ["status"], unique=False)
    op.create_index(
        op.f("ix_scoring_runs_triggered_by_user_id"),
        "scoring_runs",
        ["triggered_by_user_id"],
        unique=False,
    )

    op.create_table(
        "customer_prediction_snapshots",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("scoring_run_id", sa.String(length=64), nullable=False),
        sa.Column("customer_id", sa.String(length=128), nullable=False),
        sa.Column("model_name", sa.String(length=128), nullable=False),
        sa.Column("model_version", sa.String(length=64), nullable=False),
        sa.Column("churn_probability", sa.Float(), nullable=True),
        sa.Column("risk_tier", sa.String(length=32), nullable=True),
        sa.Column("priority_score", sa.Float(), nullable=True),
        sa.Column("clv", sa.Float(), nullable=True),
        sa.Column("cluster_id", sa.Integer(), nullable=True),
        sa.Column("threshold", sa.Float(), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("error_reason", sa.Text(), nullable=True),
        sa.Column("prediction_timestamp", sa.DateTime(timezone=True), nullable=False),
        sa.Column("metadata_json", sa.Text(), nullable=True),
        sa.Column("shap_json", sa.Text(), nullable=True),
        sa.Column("recommendation_json", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["scoring_run_id"], ["scoring_runs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("scoring_run_id", "customer_id", name="uq_snapshot_run_customer"),
    )
    op.create_index(
        op.f("ix_customer_prediction_snapshots_customer_id"),
        "customer_prediction_snapshots",
        ["customer_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_customer_prediction_snapshots_model_version"),
        "customer_prediction_snapshots",
        ["model_version"],
        unique=False,
    )
    op.create_index(
        op.f("ix_customer_prediction_snapshots_prediction_timestamp"),
        "customer_prediction_snapshots",
        ["prediction_timestamp"],
        unique=False,
    )
    op.create_index(
        op.f("ix_customer_prediction_snapshots_risk_tier"),
        "customer_prediction_snapshots",
        ["risk_tier"],
        unique=False,
    )
    op.create_index(
        op.f("ix_customer_prediction_snapshots_scoring_run_id"),
        "customer_prediction_snapshots",
        ["scoring_run_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_customer_prediction_snapshots_status"),
        "customer_prediction_snapshots",
        ["status"],
        unique=False,
    )
    op.create_index(
        "ix_snapshot_customer_ts",
        "customer_prediction_snapshots",
        ["customer_id", "prediction_timestamp"],
        unique=False,
    )
    op.create_index(
        "ix_snapshot_run_status",
        "customer_prediction_snapshots",
        ["scoring_run_id", "status"],
        unique=False,
    )


def downgrade() -> None:
    """Drop customer_prediction_snapshots and scoring_runs tables."""
    op.drop_index("ix_snapshot_run_status", table_name="customer_prediction_snapshots")
    op.drop_index("ix_snapshot_customer_ts", table_name="customer_prediction_snapshots")
    op.drop_index(op.f("ix_customer_prediction_snapshots_status"), table_name="customer_prediction_snapshots")
    op.drop_index(op.f("ix_customer_prediction_snapshots_scoring_run_id"), table_name="customer_prediction_snapshots")
    op.drop_index(op.f("ix_customer_prediction_snapshots_risk_tier"), table_name="customer_prediction_snapshots")
    op.drop_index(op.f("ix_customer_prediction_snapshots_prediction_timestamp"), table_name="customer_prediction_snapshots")
    op.drop_index(op.f("ix_customer_prediction_snapshots_model_version"), table_name="customer_prediction_snapshots")
    op.drop_index(op.f("ix_customer_prediction_snapshots_customer_id"), table_name="customer_prediction_snapshots")
    op.drop_table("customer_prediction_snapshots")

    op.drop_index(op.f("ix_scoring_runs_triggered_by_user_id"), table_name="scoring_runs")
    op.drop_index(op.f("ix_scoring_runs_status"), table_name="scoring_runs")
    op.drop_index(op.f("ix_scoring_runs_started_at"), table_name="scoring_runs")
    op.drop_index(op.f("ix_scoring_runs_model_version"), table_name="scoring_runs")
    op.drop_index(op.f("ix_scoring_runs_id"), table_name="scoring_runs")
    op.drop_table("scoring_runs")
