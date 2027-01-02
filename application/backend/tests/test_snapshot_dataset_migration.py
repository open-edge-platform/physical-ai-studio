import sqlite3
from pathlib import Path

from alembic import command
from db.migration import MigrationManager
from settings import Settings


def test_upgrade_preserves_snapshots_referenced_by_models(tmp_path: Path) -> None:
    settings = Settings(STORAGE_DIR=tmp_path, DATABASE_FILE="test.db")
    config = MigrationManager(settings).get_alembic_config()
    command.upgrade(config, "e5f6a7b8c9d0")

    with sqlite3.connect(settings.data_dir / settings.database_file) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("INSERT INTO projects (id, name) VALUES ('project', 'Project')")
        connection.execute(
            "INSERT INTO datasets (id, name, path, project_id, default_task) "
            "VALUES ('dataset', 'Dataset', '/dataset', 'project', '')"
        )
        connection.execute("INSERT INTO snapshots (id, path, dataset_id) VALUES ('snapshot', '/snapshot', 'dataset')")
        connection.execute(
            "INSERT INTO models (id, name, path, policy, properties, dataset_id, project_id, snapshot_id) "
            "VALUES ('model', 'Model', '/model', 'act', '{}', 'dataset', 'project', 'snapshot')"
        )
        connection.commit()

    command.upgrade(config, "head")

    with sqlite3.connect(settings.data_dir / settings.database_file) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        assert connection.execute("SELECT dataset_id FROM snapshots WHERE id = 'snapshot'").fetchone() == ("dataset",)
        assert connection.execute("SELECT dataset_id, snapshot_id FROM models WHERE id = 'model'").fetchone() == (
            "dataset",
            "snapshot",
        )
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
