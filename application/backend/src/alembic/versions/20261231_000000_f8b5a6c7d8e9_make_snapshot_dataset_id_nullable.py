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


def _set_foreign_keys(*, enabled: bool) -> None:
    # SQLite ignores this PRAGMA inside a transaction. The batch rebuild temporarily
    # drops snapshots, so enforcement would otherwise reject the drop while models
    # still reference snapshots.
    connection = op.get_bind()
    if connection.dialect.name == "sqlite":
        with op.get_context().autocommit_block():
            connection.exec_driver_sql("PRAGMA foreign_keys = ON" if enabled else "PRAGMA foreign_keys = OFF")


def upgrade() -> None:
    """Allow snapshots to outlive the dataset they were created from."""
    _set_foreign_keys(enabled=False)
    try:
        with op.batch_alter_table("snapshots", schema=None) as batch_op:
            batch_op.alter_column("dataset_id", existing_type=sa.Text(), nullable=True)
    finally:
        _set_foreign_keys(enabled=True)


def downgrade() -> None:
    """Restore NOT NULL on snapshots.dataset_id, dropping detached snapshots."""
    op.execute(
        sa.text(
            "UPDATE models SET snapshot_id = NULL "
            "WHERE snapshot_id IN (SELECT id FROM snapshots WHERE dataset_id IS NULL)"
        )
    )
    op.execute(sa.text("DELETE FROM snapshots WHERE dataset_id IS NULL"))
    _set_foreign_keys(enabled=False)
    try:
        with op.batch_alter_table("snapshots", schema=None) as batch_op:
            batch_op.alter_column("dataset_id", existing_type=sa.Text(), nullable=False)
    finally:
        _set_foreign_keys(enabled=True)
