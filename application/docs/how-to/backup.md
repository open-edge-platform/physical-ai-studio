---
sidebar_position: 7
---

# Backup

**Goal:** preserve the local data and configuration needed to recover a Studio installation. This is a preparation checklist, not a verified backup and restore recipe for every release or storage backend. Confirm the installed release's supported snapshot and restore procedures before relying on a backup.

1. Record the Studio version, deployment configuration, and persistent-volume mapping. The backend host is the canonical store, not the browser.
2. Stop active recording, model execution, and other writers, or use a supported consistent snapshot mechanism. Resolve active training jobs before copying their outputs.
3. Preserve application state, complete datasets, model, checkpoint, and export directories, environment configurations, and hardware calibration. Keep metadata and video/data shards together.
4. Protect copies containing tokens or other secrets with appropriate access controls. Keep secrets out of version control.
5. Test restoration into an isolated, compatible installation before using the backup as a recovery guarantee. Verify project and environment identity, dataset readability, model metadata, and calibration without enabling physical motion.

Exporting a LeRobot dataset alone does not preserve the full application or all model metadata. See [Datasets](datasets.md) for export, and [Storage and data privacy](../explanation/storage.md) for what stays on the host and what remote workflows transfer.

Local backups also do not establish remote-provider retention or deletion. See the selected [training backend](../reference/training-backends/README.md) for that separate boundary.

## Next

- [Updating Studio](updating.md) before you change an installation.
- [Troubleshooting](troubleshooting.md) when a restore does not load.
