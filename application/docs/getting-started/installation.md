---
sidebar_position: 1
---

# Installation

This guide installs Physical AI Studio and confirms that the UI is ready.

## Choose how to run

Docker is the recommended path for most users:

- Docker starts both backend and UI together.
- You open one URL and can begin setting up projects right away.

Use the native setup if you plan to contribute to the project and want to change either the backend or the UI. Native setup requires installing prerequisites on your system and running two processes.

## Install with Docker (recommended)

Install [Docker Engine](https://docs.docker.com/engine/install/ubuntu/) 24.0+ with Docker Compose v2.24.0+. The host also needs drivers and permissions for any attached GPUs, cameras, and serial devices.

Check your installed versions with:

```bash
docker version
docker compose version
```

Then clone the repository and start the stack:

```bash
git clone https://github.com/open-edge-platform/physical-ai-studio.git
cd physical-ai-studio/application/docker
cp .env.example .env
./setup-devices.sh --xpu # or use --cuda, or --cpu
docker compose up -d
```

When startup is done, open `http://localhost:7860`.

For hardware-specific setup, see the [Docker guide](https://github.com/open-edge-platform/physical-ai-studio/blob/main/application/docker/README.md).

For reproducible deployments, check out a reviewed Studio release before running its setup commands and keep the matching Compose configuration. Do not mix an old configuration with an unrelated image version.

:::warning Device access

Device setup and Docker access can grant substantial host privileges. Review the setup script and mounts before use. Run Studio on a trusted host, not as a publicly exposed multi-tenant service.

:::

## First UI check

| **Project list**               |
| ------------------------------ |
| ![Project list](../assets/03-projects-list.png) |


After opening the app, you should see the projects page. You can now create your first project. See [Quickstart](quickstart.md).

## If something does not open

- Confirm Docker is running.
- Confirm no other app is already using the same port.
- Restart the stack from `application/docker/`.
- Check container state with `docker compose ps` and inspect startup failures with `docker compose logs`.

## Configure Hugging Face access

Some policies download pretrained assets from Hugging Face Hub. In Docker, configure a read-only `HF_TOKEN` in `application/docker/.env`, then recreate the containers:

```env
HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

```bash
docker compose up -d --force-recreate
```

In a native installation, use **Settings > General > Hugging Face** in the UI instead. Use a token scoped to the required repositories and never commit it. See [Hugging Face integration](https://github.com/open-edge-platform/physical-ai-studio/blob/main/application/backend/docs/huggingface_integration.md) and [Training](../how-to/training.md#hugging-face-hub-access) for token permissions.

## Alternatively install natively

You can run the backend and UI directly on your system using your local Python and Node.js setup. This is mainly intended as a development setup and requires installing prerequisites on your system.

### Prerequisites

Before starting the backend, install the system libraries.

On Debian/Ubuntu:

```bash
sudo apt-get update
sudo apt-get install -y \
  ffmpeg \
  libgl1 \
  libglib2.0-0 \
  libusb-1.0-0 \
  libusb-1.0-0-dev \
  libclang-dev \
  pkg-config \
  build-essential \
  g++ \
  git
```

If you use another Linux distribution, install equivalent packages before running the native setup steps below.

### Backend

Install the [uv package manager](https://docs.astral.sh/uv/getting-started/installation/), then run from `application/backend`:

```bash
cd application/backend
cp .env.example .env
# or `--extra cpu` or `--extra cuda`
uv run --extra xpu physicalai-studio serve
```

The backend runs at `http://localhost:7860`.

### Frontend

Use [Node.js 26.3.0 or later](https://nodejs.org/en/download) and npm 12.2.3 or later. If you use nvm, run `nvm install` from `application/ui` to install and use the version pinned in `.nvmrc`. If your Node.js installation comes with an older npm, install the npm version used by CI before installing dependencies:

```bash
cd application/ui
npm i -g npm@12.2.3 # only needed if your npm is older
npm install
npm run start
```

The UI runs at `http://localhost:3000`.

## Next

- Continue with [Quickstart](quickstart.md).
- If you are upgrading an existing setup, use [Updating Studio](../how-to/updating.md).
- To run the backend and UI from source as a contributor, see [Contributing](../development/contributing.md).
