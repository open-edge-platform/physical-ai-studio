---
sidebar_position: 11
---

# Simulation

Use MuJoCo simulation to test Studio's recording, training, and inference workflow without physical robot hardware.

## Prerequisites

Install the simulation and IP camera plugins from the **Plugins** page (see [Plugins](plugins.md)), then restart Studio:

- **Mujoco Robot Plugin** (`physicalai-mujoco-plugin`) — provides simulated robot environments.
- **IP Camera Plugin** (`physicalai-ip-camera-plugin`) — provides the HTTP/RTSP camera integration used by simulation cameras.

For native development setups, you can also install the backend extras directly:

```bash
cd application/backend
uv sync --extra xpu --extra mujoco --extra ipcam # or --extra cpu, --extra cuda
```

## Run a simulated workflow

1. **Start a simulation:** open the **Simulations** panel in Studio and start a simulation scenario. Studio runs one active simulation process at a time and streams its status and logs.
2. **Create a simulated environment:** add the simulated robot and accept the prompt to register its simulation cameras (or add them under **Cameras**), then combine them in **Environments**.
3. **Record episodes:** open **Datasets**, create a dataset linked to the simulated environment, and record demonstrations either manually or with **Automatic recording** (autopilot) when supported by the scenario.
4. **Train and evaluate:** follow [Training](training.md) to train a policy on the recorded dataset, then run the trained model against the live simulation in [Deployment](deployment.md).

## Next

- Record and review episodes in [Datasets](datasets.md).
- Train a policy in [Training](training.md).
- Run the automated simulation E2E suite in [Testing and standards](../development/testing-and-standards.md#end-to-end-simulation-testing).
