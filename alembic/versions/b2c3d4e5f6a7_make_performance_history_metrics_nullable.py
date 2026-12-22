"""Make performance_history metric columns nullable when ground-truth metrics are partial

Revision ID: b2c3d4e5f6a7
Revises: a1b2c3d4e5f6
Create Date: 2026-12-22 21:30:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "b2c3d4e5f6a7"
down_revision: Union[str, Sequence[str], None] = "a1b2c3d4e5f6"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Allow nullable classification metrics in performance_history."""
    with op.batch_alter_table("performance_history") as batch_op:
        batch_op.alter_column("precision", existing_type=sa.Float(), nullable=True)
        batch_op.alter_column("recall", existing_type=sa.Float(), nullable=True)
        batch_op.alter_column("f1", existing_type=sa.Float(), nullable=True)
        batch_op.alter_column("roc_auc", existing_type=sa.Float(), nullable=True)
        batch_op.alter_column("pr_auc", existing_type=sa.Float(), nullable=True)


def downgrade() -> None:
    """Revert nullable classification metrics in performance_history."""
    with op.batch_alter_table("performance_history") as batch_op:
        batch_op.alter_column("precision", existing_type=sa.Float(), nullable=False)
        batch_op.alter_column("recall", existing_type=sa.Float(), nullable=False)
        batch_op.alter_column("f1", existing_type=sa.Float(), nullable=False)
        batch_op.alter_column("roc_auc", existing_type=sa.Float(), nullable=False)
        batch_op.alter_column("pr_auc", existing_type=sa.Float(), nullable=False)
