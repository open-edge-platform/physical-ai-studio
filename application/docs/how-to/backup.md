---
sidebar_position: 7
---

# Backup

**Goal:** preserve the local data and configuration needed to recover a Studio installation.

## What to back up

The backend host is the canonical store, not the browser. Studio stores persistent state under `STORAGE_DIR`:

| Deployment | Default `STORAGE_DIR` |
| ---------- | --------------------- |
| Linux (native) | `$XDG_DATA_HOME/physicalai` or `~/.local/share/physicalai` |
| macOS (native) | `~/Library/Application Support/physicalai` |
| Windows (native) | `%LOCALAPPDATA%\physicalai` |
| Docker Compose | `/app/storage` (named volume `docker_physical-ai-studio-storage`) |

Key files and directories inside `STORAGE_DIR`:

- `data/physicalai.db` — SQLite database of projects, robots, cameras, environments, datasets, models, and jobs.
- `datasets/` — recorded and imported LeRobot v3 datasets (Parquet shards, videos, and metadata).
- `snapshots/` — dataset snapshots captured for training jobs.
- `models/` — checkpoints, exports, and optimized INT8 variants.
- `robots/` — persisted robot calibration and hardware assets.

### Settings file (`settings.json`)

User settings (video recording, hotkeys, Rerun, and optional tokens) are resolved **independently of `STORAGE_DIR`**: Studio reads `SETTINGS_FILE` if set, or `<platform-default-storage-dir>/settings.json` (for example, `~/.local/share/physicalai/settings.json` on Linux). Backing up only a custom `STORAGE_DIR` or the Docker storage volume omits `settings.json` unless `SETTINGS_FILE` points inside it. Include the active `settings.json` file alongside `STORAGE_DIR` when backing up.

## Preparation checklist

1. Record the Studio version, deployment configuration, `SETTINGS_FILE` path, and persistent-volume mapping.
2. Stop active recording, model execution, and other writers, or use a supported consistent snapshot mechanism. Resolve active training jobs before copying their outputs.
3. Preserve the entire `STORAGE_DIR` together with the active `settings.json` file so database rows, metadata, configuration, and video/data shards stay consistent.
4. Protect copies containing `settings.json` or other secrets with restrictive file permissions. Keep secrets out of version control.
5. Test restoration into an isolated, compatible installation before relying on the backup. Verify project and environment identity, dataset readability, model metadata, and calibration without enabling physical motion.

## Back up a Docker volume

From `application/docker/`, stop Studio first (`docker compose stop`) or ensure no writers are active, then archive the named storage volume:

```bash
docker run --rm \
  -v docker_physical-ai-studio-storage:/storage \
  -v "$(pwd)":/backup \
  alpine tar czf /backup/physical-ai-studio-storage-backup.tar.gz -C /storage .
```

To inspect volume contents without modifying them:

```bash
docker run --rm -v docker_physical-ai-studio-storage:/storage alpine ls -la /storage
```

Exporting a LeRobot dataset alone does not preserve the full application or all model metadata. See [Datasets](datasets.md) for export, and [Storage and data privacy](../explanation/storage.md) for what stays on the host and what remote workflows transfer.

Local backups also do not establish remote-provider retention or deletion. See the selected [training backend](../reference/training-backends/README.md) for that separate boundary.

## Next

- [Updating Studio](updating.md) before you change an installation.
- [Troubleshooting](troubleshooting.md) when a restore does not load.
