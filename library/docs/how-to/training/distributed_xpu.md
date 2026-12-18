# Multi-GPU training on Intel XPU

## Why XPU needs its own DDP setup

On PCIe-only Intel Arc Pro / BMG (B-series) cards there is no XeLink bridge
between GPUs, so standard Level-Zero peer-to-peer (P2P) transfers between
devices are unsupported. Running collectives (`all_reduce`, `broadcast`, ...)
without accounting for that can silently corrupt results or hang the process
indefinitely. `physicalai.devices.xpu` provides the accelerator and strategy
that configure this correctly:

- [`XPUAccelerator`](../../../src/physicalai/devices/xpu/accelerator.py) (registered as `"xpu"`)
- [`XPUDDPStrategy`](../../../src/physicalai/devices/xpu/strategy.py) (registered as `"xpu_ddp"`), which wraps
  Lightning's `DDPStrategy` and uses Intel's `xccl` backend (oneCCL) for the collective communication.

Both are registered as soon as `physicalai.devices.xpu` is imported (the
`physicalai.train` package does this for you).

## PCIe compatibility environment

The following settings force oneCCL and libfabric through a PCIe-friendly path.
Source them before launching `torchrun` (or `accelerate`) on Intel XPU when the
host does not provide direct peer-to-peer access between cards:

```bash
# Force oneCCL to handle rank synchronization via torchrun's rendezvous env-vars
export CCL_PROCESS_LAUNCHER=torchrun

# Force host-staging (USM) instead of Level-Zero direct P2P on non-XeLink cards
export CCL_TOPO_P2P_ACCESS=0

# Select TCP as the libfabric provider (recommended for stability)
export FI_PROVIDER=tcp

# Route Level-Zero IPC handles via pidfd_getfd(2) (Linux kernel >= 5.6)
export CCL_ZE_IPC_EXCHANGE=pidfd

# Use the libfabric transport layer instead of MPI transport
export CCL_ATL_TRANSPORT=ofi

# Optional: share the Xeon + Xe memory pool
export CCL_ZE_SHARED_DEV_POOL=1
```

These are collected in [`library/scripts/intel_env_combo.sh`](../../../scripts/intel_env_combo.sh); source it directly
instead of retyping them. Some driver and topology combinations work without the
overrides, but using the script is the reproducible starting point for PCIe hosts.

```bash
source library/scripts/intel_env_combo.sh
```

## Configuring the trainer

### Python

```python
import lightning.pytorch as pl
# Importing registers "xpu" and "xpu_ddp" with Lightning
from physicalai.devices.xpu import XPUAccelerator, XPUDDPStrategy

trainer = pl.Trainer(
    accelerator="xpu",
    strategy="xpu_ddp",
    devices=2,  # use the first 2 XPU indices
    precision="bf16-mixed",
)
```

### YAML

```yaml
trainer:
  max_epochs: 30
  accelerator: xpu
  strategy: xpu_ddp
  devices: 2 # an integer count resolves to the first N XPU indices, e.g. [0, 1]
  precision: bf16-mixed
```

## Running

```bash
source library/.venv/bin/activate
source library/scripts/intel_env_combo.sh

torchrun --nproc_per_node=2 path/to/your_training_script.py \
    --device xpu \
    --devices 2 \
    [any other arguments...]
```

## Validate the target topology

Earlier XCCL and `torch-xpu-ops` releases had reports of hangs and initialization
failures above two ranks, including [intel/torch-xpu-ops#2700](https://github.com/intel/torch-xpu-ops/issues/2700),
[#2701](https://github.com/intel/torch-xpu-ops/issues/2701), and
[#2702](https://github.com/intel/torch-xpu-ops/issues/2702). The current locked
stack uses PyTorch `2.15.0+xpu` and oneCCL `2022.1.2`; run a short distributed
smoke test on the target host before launching a full job because PCIe topology,
driver, firmware, and oneCCL transport behavior can still differ by system.

For a distributed hang, retry with `TORCH_DISTRIBUTED_DEBUG=DETAIL` to collect a
more useful failure trace before filing an issue.

## Memory limits for large policies

Training larger policy networks (e.g. **Pi0.5**, 4.14B parameters) on 32 GB B70 cards requires
`train_expert_only=true`. Standard Adam over the full 4.14B trainable parameters needs multiple fp32 buffers
(master weights + moments) per parameter, which overruns 32 GB VRAM and crashes the driver
(`UR_RESULT_ERROR_DEVICE_LOST` / `UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY`). Freeze the vision-language backbone and
train only the expert heads (693M params) instead:

```python test="skip" reason="requires a configured Pi05 import and model environment"
model = Pi05(
    pretrained_name_or_path="lerobot/pi05_base",
    dtype="bfloat16",
    train_expert_only=True,  # keep this True to stay under 32 GB VRAM
)
```
