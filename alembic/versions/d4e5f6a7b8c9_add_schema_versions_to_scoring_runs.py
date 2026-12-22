"""Add schema_version and feature_contract_version to scoring_runs

Revision ID: d4e5f6a7b8c9
Revises: c3d4e5f6a7b8
Create Date: 2026-12-22 22:30:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "d4e5f6a7b8c9"
down_revision: Union[str, Sequence[str], None] = "c3d4e5f6a7b8"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add schema_version and feature_contract_version columns to scoring_runs."""
    op.add_column("scoring_runs", sa.Column("schema_version", sa.String(length=32), nullable=True))
    op.add_column(
        "scoring_runs",
        sa.Column("feature_contract_version", sa.String(length=32), nullable=True),
    )


def downgrade() -> None:
    """Drop schema_version and feature_contract_version columns from scoring_runs."""
    op.drop_column("scoring_runs", "feature_contract_version")
    op.drop_column("scoring_runs", "schema_version")
