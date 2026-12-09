# Physical AI FLUX 3 Action Policy Plugin

Trains [FLUX 3 Action](https://github.com/black-forest-labs/flux-action) with Black Forest Labs' own trainer
in a locked worker environment managed by `physicalai.isolate`. The worker project (`envs/default/`) pins
`flux-action` to commit `aea7863f` with torch 2.10 (CUDA 12.8) and the matching NATTEN wheel. Linux and NVIDIA
GPUs are required.

## Train on a LeRobot dataset

Install with the library's `flux3` extra (`uv sync --extra flux3 --extra cu132` from `library/`), then:

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 uv run physicalai train flux3 \
  --dataset-path ~/data/so101_sort_10 \
  --camera scene=observation.images.overview --camera wrist=observation.images.wrist \
  --output-dir runs/flux3-so101 \
  --max-steps 2000 --global-batch-size 32 --save-steps 500 --save-total-limit 1
```

This indexes the dataset, resolves upstream's SO-101 recipe (`recipes/so101.json`, copied unchanged) into
`<output-dir>/flux3_train.json`, and trains on every visible GPU, under `torchrun` when there are several. It
splits the global batch across GPUs, scales the LR warmup schedule to `--max-steps`, sizes `visits_per_epoch`
so small datasets fill an update, and indexes windows as long as the policy's action chunk. The base model
defaults to `black-forest-labs/flux-3-action-base` (gated on the Hub); `--base-model-path` takes another repository
or a local folder. `--override KEY=VALUE` sets any training field. Run `physicalai train flux3 --help` for all options.

Full fine-tuning updates 6.9B parameters: plan on several 80 GB GPUs, and on PCIe-only machines where NCCL
peer-to-peer hangs, set `NCCL_P2P_DISABLE=1`. Note that cancelling a multi-GPU `torchrun` job via Studio's
training hook currently sends `SIGTERM` to the `torchrun` parent PID only (upstream `physicalai.isolate`
caveat), so verify worker GPU processes exit cleanly after cancellation.

A first argument that is not an option runs that `flux-action` command in the worker environment:

```bash
uv run physicalai train flux3 export-checkpoint --checkpoint runs/flux3-so101/step-2000 \
  --output runs/flux3-so101/export --dtype bfloat16
uv run physicalai train flux3 evaluate --checkpoint runs/flux3-so101/export \
  --source-root ~/data/so101_sort_10 --index-dir runs/flux3-so101/index
```

## Python API & Runtime deployment

`Flux3Engine.run()` indexes a dataset and trains the same way over the engine protocol, with progress (every
`log_every` steps) and cancellation. Its settings are `config` (a `flux-action` training JSON), `cameras`, and optional
`overrides` and `index` (`index-lerobot` options).

`Flux3Engine.export()` stages an atomic Physical AI Runtime package (`manifest.json` + `flux3_action.flux3/` with
`package.json` and the standalone `model/` checkpoint) from a training `Run`, a training run directory, a `step-N`
checkpoint, or an already-exported standalone directory. The plugin's lightweight base install registers the `flux3`
Runtime adapter (`physicalai.inference.adapters`) without `physicalai-train` or `torch` on the host:

```python
from physicalai.engine import Engine
from physicalai.inference import InferenceModel

package = Engine.get("flux3").export(
    "runs/flux3-so101",
    "exports/flux3-so101",
    cameras={"images.scene": "overview", "images.wrist": "wrist"},
)

with InferenceModel(package, device="cuda", seed=42) as model:
    action = model.select_action(obs)
    model.reset()
```

Optional `video_vae_id` and `text_encoder_id` overrides may be passed to `export()` or `InferenceModel(...)` to point
the isolated worker at cached or local shared frozen components. Pass `frame_hw=(H, W)` explicitly when exporting a
standalone directory that has no accompanying `flux3_train.json` (for example `(256, 256)` for SO-101 or `(360, 640)`
for DROID). On `Flux3RuntimeAdapter`, `offline=False` (default) allows `uv` to provision the locked worker environment
on first run while `hub_offline=True` (default) forces `HF_HUB_OFFLINE=1` inside the worker during inference.

### Security / Trust Model

Treat `.flux3` packages and local `video_vae_id` / `text_encoder_id` overrides as trusted artifacts (equivalent to
code). Upstream `flux_action.models.video_vae.load_video_vae` can read PyTorch distributed checkpoint metadata when
given local directory paths.

```bash
uv run --project plugins/policies/flux3 --extra train --extra tests pytest plugins/policies/flux3/tests
```
