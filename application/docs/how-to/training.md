---
sidebar_position: 3
---

# Training

| **Train model policy**                           | **Open model training logs**            | **Model formats**                                   |
| ------------------------------------------------ | --------------------------------------- | --------------------------------------------------- |
| ![Train model policy](../assets/06-models-train.png) | ![Open model training logs](../assets/06-model-logs.png) | ![Download optimized model formats](../assets/06-models-formats.png) |


This guide describes how users train models from the Models page. Studio creates training jobs from datasets and retrieves model artifacts for review, export, and execution.

## Train a new model policy

Once you've collected enough episodes for your dataset you can begin to train a new model policy. First, choose the model policy. We currently support:

- ACT
- SmolVLA
- Pi0.5
- Patch Policy

Patch Policy predicts actions from camera images and needs a dataset with at least one camera. Studio uses DINOv2 with a VQ-BeT action head. Set the batch size manually and use FP32 (the default) or BF16 Mixed. Each new model fits an action tokenizer before the training loss curve starts, so progress may stay at zero during setup. Trained models can be exported to Torch or OpenVINO.

Some policies download assets from Hugging Face Hub during setup or training. Configure a Hugging Face token before training Hub-backed policies such as SmolVLA or Pi0.5, especially on shared networks or when using gated or private models.

Depending on the amount of VRAM available on your GPU, you may need to adjust the advanced settings. These settings include _batch size_, _training steps_, _amount of data workers_, _precision_, and an option to _compile model_ before training. You may need to tune these settings to get an optimal result.

The installed Studio picker is the available UI surface. Newer library documentation may list additional policy families; do not assume every library policy appears in Studio.

## Hugging Face Hub access

If no token is configured, the backend uses unauthenticated Hugging Face Hub access and may log a warning. Downloads can fail without a token because of anonymous rate limits or access restrictions on gated or private repositories.

Use a token with read-only model access:

- Required: `Read` permission for model repositories.
- Not required: `Write` or admin permissions.
- For gated or private models, use a Hugging Face account that has access to those repositories.
- For fine-grained tokens, grant read access to the specific model repositories you plan to use.

To create a token:

1. Sign in to [huggingface.co](https://huggingface.co/).
2. Open **Settings** -> **Access Tokens**.
3. Create a new token.
4. Set permissions to read-only model access.
5. Copy the token value.

For Docker deployments, add the token to `application/docker/.env`:

```env
HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

Then recreate or start the Docker stack from `application/docker/`:

```bash
docker compose up -d --force-recreate
```

For native backend deployments, set the token from the UI: **Settings > General > Hugging Face**. This persists the token to the backend's `settings.json` file. Alternatively, edit `settings.json` directly. Setting `HF_TOKEN` in `application/backend/.env` has no effect for the native backend.

Never commit real tokens to source control. Store them only in `settings.json`, the Docker `.env` file, or your secret manager, and rotate the token immediately if it is exposed.

## Weights & Biases tracking

To log training metrics to Weights & Biases, set an API key under **Settings > General > Weights & Biases**.

- Studio stores the API key in plaintext in the backend's `settings.json` file (under `wandb.api_key`). Protect `settings.json` with restrictive file permissions and never commit it to source control.
- When set in Settings, Studio sends the key with every local and remote training job (HTTP/SSH trainers, Modal, and AWS Batch).
- When unset in Settings, Studio does not forward a key to remote targets. Local runs still fall back to `WANDB_API_KEY` in the Studio backend process environment if set.
- For AWS Batch jobs, Studio passes `WANDB_API_KEY` in plaintext via `containerOverrides.environment`. Anyone with read-only access to the AWS Batch job record can read the key, and the value can appear in CloudTrail logs.

## Choose where training runs

Studio can execute training on the Studio backend host or on a registered remote trainer. Local training uses the compute resources of the Studio backend host. Remote training uploads a dataset snapshot to the trainer and downloads the model artifacts when training finishes.

To train remotely, follow [Remote training](remote-training/README.md) to provision and register a trainer, then return here. Select the trainer when you create a model. If it reports multiple GPUs, the **GPU** field selects the first free GPU by default; you can choose another. Jobs on different GPUs can run together; jobs targeting the same GPU wait for it to finish. GPU availability combines Studio job state with best-effort GPU-memory telemetry from the trainer, so workloads outside Studio can also mark a GPU busy.

Compare the available [training backends](../reference/training-backends/README.md) before choosing a target.

## Monitor training progress

| **Training job in progress**                             | **Open model training logs**            |
| -------------------------------------------------------- | --------------------------------------- |
| ![Training job in progress](../assets/06-model-train-job-in-progress.png) | ![Open model training logs](../assets/06-model-logs.png) |


After you start training, you can see its progress in the Models screen. Click the job to see a live view of its loss curve. You may also view the training logs.

Track job status, loss curves, and logs. Record the dataset version, configuration, seed, target hardware, and software versions when comparing experiments. Low training loss can coexist with poor closed-loop performance.

To end a running job early, select **Stop**. **Keep model weights** is checked by default. Confirm **Stop** to save the checkpoint, training metrics, and selected export formats, or clear the checkbox before confirming to discard the results. Once saving finishes, the model appears under trained models and can be run or evaluated.

For remote training, the trainer must also support stopping and keeping checkpoints. Update the remote trainer or cloud runner before using this option; older versions can continue training to completion.

## Model formats

| **Model formats**                                   |
| --------------------------------------------------- |
| ![Download optimized model formats](../assets/06-models-formats.png) |

When training finishes we export the model to all its supported backends: [PyTorch](https://github.com/pytorch/pytorch), [OpenVINO](https://github.com/openvinotoolkit/openvino), [ONNX](https://github.com/onnx/onnx) and [ExecuTorch](https://github.com/pytorch/executorch).

Download the model and then use [OpenVINO PhysicalAI](https://github.com/openvinotoolkit/physicalai) to deploy it on your hardware. A missing format can reflect an unavailable optional dependency, an unsupported policy backend, or a failed export. In-app execution supports a narrower set than all downloadable formats; see [Deployment](deployment.md).

Model exports and model formats are described in the repository's [model export notes](https://github.com/open-edge-platform/physical-ai-studio/blob/main/docs/development/model-exports.md).

## Next

- Run or export the model: [Deployment](deployment.md).
- Diagnose a failed job: [Troubleshooting](troubleshooting.md#training-and-remote-jobs).
