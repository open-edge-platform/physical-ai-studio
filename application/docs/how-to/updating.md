---
sidebar_position: 6
---

# Updating Studio

Use this guide after pulling new changes, so the UI and backend stay in sync.

Back up persistent data and configuration first. Stop active recording and execution sessions and resolve running training jobs. See [Backup](backup.md).

First, make sure you are on the latest `main` branch:

```bash
git fetch origin
git rebase origin/main
```

## Update Docker setup

From `application/docker/`:

```bash
docker compose build
docker compose up -d --force-recreate
```

Then open `http://localhost:7860` and confirm your project loads.

Keep the storage mounts and secrets from your existing configuration. Avoid `docker compose down -v`: it can remove persistent volumes.

## Update native setup

### Update the backend

To update the backend, first go to `./application/backend` and update its dependencies:

```bash
uv sync --extra xpu # or --extra cpu, --extra cuda
```

Then restart the backend with the same command used to start it:

```bash
uv run --extra xpu physicalai-studio serve
```

Alternatively, run `./run.sh` from `application/backend`, which forwards to `physicalai-studio serve`.

### Update the UI

Make sure your Node.js and npm versions meet the [frontend prerequisites](../getting-started/installation.md#frontend), then update the UI dependencies from `./application/ui`:

```bash
npm install
```

Then start the UI by running `npm run start`.

## Next

- If this is your first run on a new machine, go to [Installation](../getting-started/installation.md).
- For the full workflow, continue with [Quickstart](../getting-started/quickstart.md).
