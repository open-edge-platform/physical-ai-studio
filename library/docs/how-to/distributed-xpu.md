---
sidebar_position: 5
sidebar_label: Distributed Training (XPU)
---

# Multi-GPU training on Intel XPU

## Why XPU needs its own DDP setup

Lightning's `DDPStrategy` opens a CUDA stream when wrapping the model. The
[`XPUDDPStrategy`](../../src/physicalai/devices/xpu/strategy.py) replaces
that stream with an XPU stream and uses Intel's `xccl` backend (oneCCL) for
collective communication. `physicalai.train` registers this as `xpu_ddp` and
registers [`XPUAccelerator`](../../src/physicalai/devices/xpu/accelerator.py)
as `xpu`.

## Configuring and running

Select any available number of devices. An integer count such as `4` resolves to
the first four XPU indices; an explicit list can select non-contiguous devices.

```yaml
trainer:
  accelerator: xpu
  strategy: xpu_ddp
  devices: 4
  precision: bf16-mixed
```

From the standard `library/` `uv` environment, run, for example:

```bash
uv run physicalai fit \
  --config configs/physicalai/act/pusht/default.yaml \
  --trainer.accelerator=xpu \
  --trainer.strategy=xpu_ddp \
  --trainer.devices=4
```

The current locked PyTorch/oneCCL stack supports four-device DDP. Still run a
short `--trainer.fast_dev_run=true` smoke test because drivers and PCIe topology
can differ between hosts. For a distributed hang, retry with
`TORCH_DISTRIBUTED_DEBUG=DETAIL`.

## Optional CCL fallback

No extra CCL environment variables are required when the standard launch works.
If XCCL initialization or PCIe communication hangs, retry with the known
host-staging/TCP settings collected in
[`library/scripts/intel_env_combo.sh`](../../scripts/intel_env_combo.sh):

```bash
source library/scripts/intel_env_combo.sh
```

This is a compatibility fallback, not a requirement or a guaranteed fix.

## Memory limits for large policies

DDP replicates the model on every rank, so adding devices does not reduce
per-device memory use. For memory-constrained Pi0.5 training, prefer the PEFT
LoRA configuration:

```bash
uv run physicalai fit --config configs/physicalai/pi05/aloha/lora.yaml \
  --trainer.accelerator=xpu \
  --trainer.strategy=xpu_ddp \
  --trainer.devices=4 \
  --data.init_args.train_batch_size=8 \
  --data.init_args.val_batch_size=8
```

The checked-in batch size is 16 per device. On a 24 GiB B60, batch 16 ran out
of memory during the first step, while batch 8 completed one train/validation
batch. Tune batch size for the target model and device. If LoRA is unsuitable,
`train_expert_only=true` is a lower-memory alternative but freezes the
vision-language backbone and trains only the action expert.
