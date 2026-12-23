---
sidebar_position: 1
---

# Commands

The Studio application and the remote training service have separate entry points. They are not Runtime robot-execution commands or replacements for the library's `fit` and `export` workflows.

## Entry points

| Entry point            | Owner                  | Responsibility                                        |
| ---------------------- | ---------------------- | ----------------------------------------------------- |
| `physicalai-studio serve` | Studio application  | Serve the backend and application                     |
| `physicalai-trainer`   | Studio remote service  | Serve remote training jobs                            |
| `physicalai`           | Runtime                | Run policies and Runtime commands; `pai` is an alias  |

Use the installed command's `--help` output for accepted flags and deployment options. Container operations must target the backend environment, not a Python environment on the browser host.

The remote trainer is optional for local Studio training. It has security, network, and retention constraints; do not expose it publicly or infer authentication from the existence of a service command. Read [Self-hosted remote training](training-backends/remote.md) before deployment.

## Studio backend

From `application/backend`:

```bash
cp .env.example .env
uv run --extra xpu physicalai-studio serve # or --extra cpu, --extra cuda
```

`application/backend/run.sh` forwards to `physicalai-studio serve` with no argument, and passes its arguments through otherwise.

The backend serves the UI and the API at `http://localhost:7860`. The OpenAPI document is served at `/api/openapi.json`; the installed FastAPI schema is authoritative for client integration.

Generate an OpenAPI JSON file for development tooling from `application/backend`:

```bash
uv run physicalai-studio gen-api --target-path ../ui/src/api/openapi-spec.json
```

### Hugging Face Hub CLI (`physicalai-studio hf`)

Inspect, import, and publish Studio datasets and models on Hugging Face Hub directly against local Studio storage (uses the same `STORAGE_DIR` and `SETTINGS_FILE` as the backend):

```bash
uv run physicalai-studio hf dataset inspect OWNER/DATASET --json
uv run physicalai-studio hf dataset import OWNER/DATASET --project-id <project-uuid>
uv run physicalai-studio hf dataset export OWNER/DATASET --dataset-id <dataset-uuid>

uv run physicalai-studio hf model inspect OWNER/MODEL --json
uv run physicalai-studio hf model import OWNER/MODEL --project-id <project-uuid> --dataset-id <dataset-uuid>
uv run physicalai-studio hf model export OWNER/MODEL --model-id <model-uuid>
```

Transfers support `--dry-run`, `--json`, and `--resume <transfer-uuid>`. New export repositories are private unless `--public` is supplied. Run `uv run physicalai-studio hf --help` for all options.

## Studio UI

From `application/ui`, with Node.js 26.3.0 or later and npm 12.2.3 or later:

```bash
npm install
npm run start
```

The development UI runs at `http://localhost:3000`.

## Docker

From `application/docker`:

```bash
cp .env.example .env
./setup-devices.sh --xpu # or --cuda, --cpu
docker compose up -d
```

| Task                    | Command                                        |
| ----------------------- | ---------------------------------------------- |
| Check container state   | `docker compose ps`                            |
| Inspect startup failure | `docker compose logs`                          |
| Rebuild after an update | `docker compose build`                         |
| Recreate containers     | `docker compose up -d --force-recreate`        |

The stack is served at `http://localhost:7860`. See the [Docker guide](https://github.com/open-edge-platform/physical-ai-studio/blob/main/application/docker/README.md) for hardware profiles and environment variables, and [Updating Studio](../how-to/updating.md) for the update sequence.

## Remote trainer

From `application/backend`, or inside the backend container:

```bash
uv run --no-sync physicalai-trainer
```

Pass `--no-sync` (or repeat the `--extra <cuda|xpu|cpu>` flag) so `uv run` does not resync without the hardware extra and replace the installed PyTorch wheels.

The trainer serves training jobs over HTTP and is separate from the Studio backend. Both call the same training code, so a policy trains identically whether it runs locally or on the trainer. See the [remote trainer contract](https://github.com/open-edge-platform/physical-ai-studio/blob/main/application/backend/docs/remote-trainer.md) and [Self-hosted remote training](training-backends/remote.md).

## Serial devices

The backend exposes detected serial devices for the robot forms:

```bash
curl http://localhost:7860/api/hardware/serial_devices | jq
```

See [Virtual USB ports](../how-to/virtual-usb-ports.md) for a worked example.

## Related

- [Training backends](training-backends/README.md) for where a job runs.
- [OpenVINO PhysicalAI CLI reference](https://github.com/openvinotoolkit/physicalai/blob/main/docs/reference/cli.md) for Runtime commands.
