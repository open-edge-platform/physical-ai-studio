"""Make snapshot dataset_id nullable

Revision ID: f8b5a6c7d8e9
Revises: e5f6a7b8c9d0
Create Date: 2026-12-31 00:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "f8b5a6c7d8e9"
down_revision: str | Sequence[str] | None = "e5f6a7b8c9d0"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Allow snapshots to outlive the dataset they were created from."""
    with op.batch_alter_table("snapshots", schema=None) as batch_op:
        batch_op.alter_column("dataset_id", existing_type=sa.Text(), nullable=True)


def downgrade() -> None:
    """Restore NOT NULL on snapshots.dataset_id, dropping detached snapshots."""
    op.execute(
        sa.text(
            "UPDATE models SET snapshot_id = NULL "
            "WHERE snapshot_id IN (SELECT id FROM snapshots WHERE dataset_id IS NULL)"
        )
    )
    op.execute(sa.text("DELETE FROM snapshots WHERE dataset_id IS NULL"))
    with op.batch_alter_table("snapshots", schema=None) as batch_op:
        batch_op.alter_column("dataset_id", existing_type=sa.Text(), nullable=False)
