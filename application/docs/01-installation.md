# Installation

This guide helps you install Physical AI Studio and confirm that the UI is ready.

## Choose how to run

- **Ubuntu 26.04 on Intel hardware:** use the native installer below. It installs
  Studio from PyPI, including its prebuilt web UI, and sets up Intel drivers.
- **Containers or other supported hosts:** use [Docker](#install-with-docker-recommended).
- **Contributing to Studio:** use the [native development setup](#alternatively-install-natively).

## Native Ubuntu 26.04 installer

On a fresh **Ubuntu 26.04 amd64** system, download the installer, inspect it, and
run it as your normal user. Do **not** run the script with `sudo`; it requests
elevated privileges only for host setup.

```bash
curl -fL https://raw.githubusercontent.com/open-edge-platform/physical-ai-studio/main/scripts/install-studio.sh -o install-studio.sh
less install-studio.sh
bash install-studio.sh
```

If `curl` is missing, install it first with `sudo apt-get update && sudo apt-get install -y curl`.
For a versioned installer, replace `main` in the URL with the corresponding Git tag.

The installer:

- Installs the current `uv` if missing, uses managed Python 3.13, and installs
  the latest compatible stable Studio PyPI wheel. No Docker, source checkout,
  Node.js, or npm is needed. Python 3.13 is a compatibility requirement, not an
  exact patch pin.
- Enables Ubuntu's `universe` and `multiverse` repositories. On Intel GPU hosts,
  adds the signed Kobuk Intel graphics PPA using Ubuntu's repository tools.
  It uses Ubuntu 26.04 packages, not packages from older releases.
- Installs Intel GPU compute and media runtimes when an Intel GPU is detected.
  Selects XPU PyTorch/TorchVision wheels explicitly; TorchCodec uses CPU decoding
  wheels, so video decoding does not pull in CUDA dependencies.
- Builds PyAV against Ubuntu's FFmpeg for QSV encoding, and configures `video`,
  `render`, `dialout`, and `plugdev` group membership for cameras and robots.
- Checks the CLI, bundled UI, compiled PyAV QSV encoder, XPU computation, and
  OpenVINO GPU discovery. These are basic readiness checks, not a full video
  encoding test. The installer does not start Studio or install a boot service.

The application environment and dependency lockfile live in
`~/.local/share/physicalai-studio` (or `$XDG_DATA_HOME/physicalai-studio`).
The launcher is `~/.local/bin/physicalai-studio`. Studio's application data remains
in its separate default location, `~/.local/share/physicalai`.

After any requested logout or reboot, check device access and start Studio:

```bash
bash install-studio.sh --check
~/.local/bin/physicalai-studio serve --host 127.0.0.1
```

Open <http://localhost:7860>. Studio has no authentication; keep it bound to
loopback unless you have configured appropriate network protection.

Run `bash install-studio.sh --help` for options, including `--yes`,
`--backend cpu`, and `--install-dir PATH`.
Use the same custom install directory when running `--check`. Stop Studio before
rerunning the installer. Reruns update Studio to the latest compatible stable
release, reusing the environment and compatible locked dependencies. They never
delete Studio's stored data or overwrite unrelated launchers.

Exit code `0` means checks passed, `1` indicates an installation/software error,
and `2` means software is installed but hardware verification failed. After driver
or group changes, reboot and rerun `--check`; if checks still fail, inspect the
reported device, permission, or runtime error. The installer does not replace
the kernel, disable Secure Boot, or reboot automatically.

This installer targets Intel hardware, standard USB cameras, and serial robots.
NPU driver installation is deferred for now. The script does not install or
remove NPU drivers, NVIDIA drivers, or RealSense-specific udev rules. RealSense
devices can require additional model-specific setup from the camera vendor.

## Install with Docker (recommended)

Install [Docker Engine](https://docs.docker.com/engine/install/ubuntu/) 24.0+ with Docker Compose v2.24.0+.
For hardware-specific setup, see the [Docker README](../docker/README.md).

Check your installed versions with:

```bash
docker version
docker compose version
```

Then from `application/docker/`:

```bash
./setup-devices.sh --xpu # or use --cuda, or --cpu
docker compose up -d
```

When startup is done, open `http://localhost:7860`.

## First UI check

| **Project list**               |
|--------------------------------|
| ![Project list][projects-list] |

[projects-list]: ./assets/03-projects-list.png

After opening the app, you should see the projects page.
You can now create your first project. See [our getting started guide](./03-getting-started.md).

## If something does not open
[//]: # (Screenshot suggestion: Docker Desktop or terminal status indicating containers running, plus browser URL bar at localhost:7860.)

- Confirm Docker is running.
- Confirm no other app is already using the same port.
- Restart the stack from `application/docker/`.

## Alternatively install natively

This source-based development setup runs the backend and UI separately using
Python and Node.js. For a packaged installation without Node.js, use the
[Ubuntu installer](#native-ubuntu-2604-installer) above.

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

If you are using another Linux distribution, install equivalent packages before running
the native setup steps below.

### Backend

Install the [uv package manager](https://docs.astral.sh/uv/getting-started/installation/), then run:

```bash
cd backend
cp .env.example .env
# or `--extra cpu` or `--extra cuda`
uv run --extra xpu physicalai-studio serve
```

The backend runs at http://localhost:7860

If you plan to train Hugging Face Hub-backed policies (for example, SmolVLA,
Pi0.5, and others), configure a token in Settings > General > Hugging Face in
the UI. See [Hugging Face Integration](../backend/docs/huggingface_integration.md).

### Frontend

Use [Node.js 26.3.0 or later](https://nodejs.org/en/download) and npm 12.2.3 or later. If you use nvm, run `nvm install` from `ui/` to install and use the version pinned in `.nvmrc`. If your Node.js installation comes with an older npm, install the npm version used by CI before installing dependencies:

```bash
cd ui
npm i -g npm@12.2.3 # only needed if your npm is older
npm install
npm run start
```

UI runs at http://localhost:3000

## Next

- Continue with [Getting Started](./03-getting-started.md).
- If you are upgrading an existing setup, use [Update Existing Installation](./02-update-existing-installation.md).
