---
sidebar_position: 5
---

# Deployment

| **Run model policy**               | **Model inference screen**                  |
| ---------------------------------- | ------------------------------------------- |
| ![Run model policy](../assets/07-inference-run.png) | ![Model inference screen](../assets/07-inference-screen.png) |


Models can run inside Physical AI Studio or be deployed with [OpenVINO PhysicalAI](https://github.com/openvinotoolkit/physicalai).

## Run a model in Studio

On the Models screen, click **Run model** for a trained policy, then select the inference backend, model format (for example, **Original** or **INT8** for OpenVINO), and device. Studio currently supports PyTorch and OpenVINO on GPU or CPU.

When you start the model, Studio loads the environment used to record the dataset the model was trained on. After the environment and model load, you will see a screen similar to the recording view. Pick the task the model should perform and click **Play**.

Reset the task scene, confirm camera mappings and robot configuration, and start a supervised trial.

### Inspect live runs with Rerun

Pressing **Play** starts a Rerun recording on `127.0.0.1:9876` (joints, target actions, camera frames, predictions, queue depth, inference latency, and host CPU/memory). Connect a native Rerun viewer while the run is active:

```bash
rerun rerun+http://127.0.0.1:9876/proxy
```

Configure Rerun logging, local port, auto-opening the native viewer, or remote connect mode under **Settings > General > Rerun visualization**. In Docker, keep the native-viewer option off and connect from the Docker host to `127.0.0.1:9876`. See the [Rerun visualization guide](https://github.com/open-edge-platform/physical-ai-studio/blob/main/application/backend/docs/rerun-visualization.md) for details.

:::warning Trial execution

Keep the workspace clear and use the hardware emergency stop for unsafe motion. Stopping a software session is not a safety-rated protective function.

:::

Studio execution support is narrower than all downloadable export formats. Do not infer that every downloadable model format is an available in-app backend. Consult the installed UI for the available backends and devices.

Studio loads the environment associated with the model's recording dataset. Changes to hardware, calibration, camera names, or action semantics require explicit compatibility checks.

## Export for standalone deployment

When training finishes, Studio exports the model to the backends the policy supports. Download the supported export for your target backend, extract the entire deployment package, and keep its manifest, preprocessing statistics, and model files together. Runtime consumes exports; it does not require the Studio UI or training environment for its base OpenVINO/ONNX deployment path.

Follow [Studio to Runtime](../getting-started/studio-to-runtime.md) to construct a matching application configuration. For the export and runtime boundary, see [Runtime session architecture](../explanation/runtime-session-architecture.md#export) and the repository's [model export notes](https://github.com/open-edge-platform/physical-ai-studio/blob/main/docs/development/model-exports.md).

## Next

- For training, see [Training](training.md).
- For behavior that differs between Studio and the deployment host, see [Troubleshooting](troubleshooting.md#model-execution).
