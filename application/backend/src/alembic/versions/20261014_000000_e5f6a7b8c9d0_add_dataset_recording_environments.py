"""Move dataset recording environments to a separate table.

Revision ID: e5f6a7b8c9d0
Revises: b2c4e6f8a012
Create Date: 2026-10-14 00:00:00.000000
"""

from collections.abc import Sequence
from uuid import uuid4

import sqlalchemy as sa
from alembic.util import CommandError

from alembic import op

revision: str = "e5f6a7b8c9d0"
down_revision: str | Sequence[str] | None = "b2c4e6f8a012"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _set_foreign_keys(*, enabled: bool) -> None:
    # SQLite ignores this PRAGMA inside a transaction. The batch rebuild temporarily
    # drops datasets, so enforcement would otherwise reject the drop or cascade it.
    connection = op.get_bind()
    if connection.dialect.name == "sqlite":
        with op.get_context().autocommit_block():
            connection.exec_driver_sql("PRAGMA foreign_keys = ON" if enabled else "PRAGMA foreign_keys = OFF")


def upgrade() -> None:
    """Move each legacy dataset assignment to the association table."""
    connection = op.get_bind()
    _set_foreign_keys(enabled=False)
    recording_environments = op.create_table(
        "dataset_recording_environments",
        sa.Column("id", sa.Text(), primary_key=True),
        sa.Column("dataset_id", sa.Text(), nullable=False),
        sa.Column("environment_id", sa.Text(), nullable=False),
        sa.Column("mappings", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(), server_default=sa.text("(CURRENT_TIMESTAMP)"), nullable=False),
        sa.ForeignKeyConstraint(["dataset_id"], ["datasets.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["environment_id"], ["project_environments.id"], ondelete="CASCADE"),
        sa.UniqueConstraint(
            "dataset_id",
            "environment_id",
            name="uq_dataset_recording_environments_dataset_environment",
        ),
    )
    assignments = connection.execute(sa.text("SELECT id, environment_id FROM datasets"))
    rows = [
        {"id": str(uuid4()), "dataset_id": dataset_id, "environment_id": environment_id}
        for dataset_id, environment_id in assignments
    ]
    if rows:
        connection.execute(recording_environments.insert(), rows)
    with op.batch_alter_table("datasets") as batch_op:
        batch_op.drop_column("environment_id")
    _set_foreign_keys(enabled=True)


def downgrade() -> None:
    """Restore the required legacy environment when there is one association per dataset."""
    connection = op.get_bind()
    incompatible_dataset = connection.scalar(
        sa.text(
            "SELECT id FROM datasets WHERE (SELECT COUNT(*) FROM dataset_recording_environments "
            "WHERE dataset_id = datasets.id) != 1 LIMIT 1"
        )
    )
    if incompatible_dataset is not None:
        raise CommandError(
            "Cannot downgrade: the previous schema requires exactly one recording environment per dataset. "
            f"Dataset {incompatible_dataset} does not meet that requirement."
        )

    _set_foreign_keys(enabled=False)
    op.add_column("datasets", sa.Column("environment_id", sa.Text(), nullable=True))
    op.execute(
        sa.text(
            "UPDATE datasets SET environment_id = (SELECT environment_id FROM dataset_recording_environments "
            "WHERE dataset_id = datasets.id)"
        )
    )
    with op.batch_alter_table("datasets") as batch_op:
        batch_op.alter_column("environment_id", existing_type=sa.Text(), nullable=False)
        batch_op.create_foreign_key(
            "fk_datasets_environment_id_project_environments",
            "project_environments",
            ["environment_id"],
            ["id"],
        )
    op.drop_table("dataset_recording_environments")
    _set_foreign_keys(enabled=True)
