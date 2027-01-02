# Physical AI GR00T Policy Plugin

This plugin connects NVIDIA [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) N1.7 to the Physical AI engine and Runtime:

- **Train** with GR00T's own `launch_finetune.py` through `Engine.create("gr00t")` or `physicalai train gr00t`.
- **Infer** through Runtime's `InferenceModel` with a native PyTorch package.
- **Export** an OpenVINO package by applying the [Robotics AI Suite `gr00t-n1d7-ov`](https://github.com/open-edge-platform/robotics-ai-suite/tree/main/src/pipelines/gr00t-n1d7-ov) patch series to the same upstream commit.

## How it is built

The plugin follows the canonical rich plugin layout (`envs/`, `engine/`, `runtime/`, `worker/`). It declares each project source and `physicalai.isolate` sync profile in `envs/__init__.py`. Runtime can prepare these environments with only `physicalai` and the plugin installed; `envs/` and `runtime/` never import `physicalai.engine` or require `physicalai-train`. The optional `engine/` package wires the same declarations to `Gr00tEngine` and `Enablement` metadata for training and export:

| Environment                  | Source (`envs/__init__.py`)                                                            | Used for                                |
| ---------------------------- | -------------------------------------------------------------------------------------- | --------------------------------------- |
| `default`                    | `GitProject`: Isaac-GR00T at the pinned commit, its own `uv.lock`                      | Training and PyTorch inference (CUDA)   |
| `robotics-ai-suite-openvino` | Same commit plus the Suite's 8 OpenVINO patches, declared by the OpenVINO `Enablement` | OpenVINO export and inference (CPU/GPU) |

GR00T pins `transformers==4.57.3`, `numpy==1.26.4`, `torch==2.7.1`, and Python `<3.13`; Physical AI Runtime requires `transformers>=5.15`. GR00T is therefore never imported in the host: training and export run through Engine's `run_worker`, and Runtime inference runs in a worker of the package's environment.

To materialize the `robotics-ai-suite-openvino` environment, Runtime isolate fetches the pinned upstream commit and checks `HEAD`. It then reads each patch, verifies its SHA-256, applies the series with `git am`, checks the resulting Git tree, and runs `uv sync --frozen` on the checkout's lock.

Runtime isolate caches environments under `~/.cache/physicalai/isolate/<key>` (override with `PHYSICALAI_ISOLATE_CACHE`). The key hashes the source and sync profile, including the Python version; a changed commit, reviewed patched tree, or profile builds a new environment.

With `physicalai-train` installed, the CLI and the Runtime adapter prepare environments through the engine, as training and export do: every path uses the uv installed with Studio and records the labels that let `physicalai engine list` show the environment and `physicalai engine prune` remove it. A Runtime-only install prepares the same cached environment through isolate, with the uv the plugin depends on. The Runtime adapter starts its inference worker through isolate as well, in its own process group, which stops with the host.

## Where the patches live

The Robotics AI Suite team owns the OpenVINO patches today, so `envs/__init__.py` declares them as `PublishedPatches` pinned to the Suite revision. Runtime isolate downloads them and verifies the per-file digests.

If the patch maintainers contribute here instead, the patches live in the plugin, and only the declaration changes:

```python
OPENVINO_PATCHES = BundledPatches(_PACKAGE / "patches" / "openvino", tree="d657bcb...", license="Apache-2.0")
OPENVINO = Environment(..., source=GitProject(UPSTREAM.repository, UPSTREAM.revision, patches=OPENVINO_PATCHES))
```

Their workflow stays Git-native:

1. Develop on the pinned Isaac-GR00T commit, then run `git format-patch <commit>..HEAD -o src/physicalai_gr00t_policy_plugin/patches/openvino/`.
2. Run `physicalai engine prepare gr00t --enablement robotics-ai-suite-openvino`. With a stale tree pin, the error reports the new tree; pin it after review.
3. Run the validation checks below and open a pull request reviewed by the patch owners.

Bundled digests are computed from the files, so adding or editing a patch builds a new environment without editing any checksum; the tree pin is the reviewed result. Moving the Suite's eight patches unchanged into the plugin reproduces tree `d657bcb` and keeps the environment key, so existing environments and packages stay valid. Layers allow a gradual move:

```python
patches = (
    PublishedPatches(..., files=suite_files[:4], tree=intermediate_tree),
    BundledPatches(local, files=own_files, tree=final_tree),
)
```

## Workflow

```python
from physicalai.engine import Engine
from physicalai_gr00t_policy_plugin.engine import FinetuneConfig

engine = Engine.create("gr00t")
run = engine.train(
    FinetuneConfig(
        base_model_path="nvidia/GR00T-N1.7-3B",
        dataset_path="/data/libero_demo",  # LeRobot v2.1 or v3.0, with meta/modality.json
        embodiment_tag="LIBERO_PANDA",
        output_dir="runs/gr00t-libero",
        max_steps=2000,
        global_batch_size=32,
    ),
)

native = engine.export(run, "exports/gr00t-native")  # PyTorch package
openvino = engine.export(run, "exports/gr00t-openvino", backend="openvino")  # Suite patches

with Engine.load(openvino) as model:
    actions = model.predict_action_chunk(
        {
            "images": {"image": front_rgb, "wrist_image": wrist_rgb},  # HWC uint8
            "state": state_vector,  # flat, per meta/modality.json
            "task": "put the white mug on the plate",
        },
    )
```

The native CLI passes flags unchanged to `launch_finetune.py`:

```bash
physicalai train gr00t --base-model-path nvidia/GR00T-N1.7-3B \
  --dataset-path /data/libero_demo --embodiment-tag LIBERO_PANDA --output-dir runs/gr00t-libero
physicalai engine prepare gr00t                                          # optional pre-provisioning
physicalai engine prepare gr00t --enablement robotics-ai-suite-openvino
```

`FinetuneConfig` is NVIDIA's own `gr00t.configs.finetune_config.FinetuneConfig`, the dataclass upstream's launcher parses with `tyro`. It imports only `dataclasses`, so the plugin vendors it verbatim from the pinned Isaac-GR00T commit (`engine/finetune_config.py`, guarded by a revision and SHA-256 pin) instead of importing GR00T, whose Python/Torch/Transformers dependencies conflict with Runtime. `engine.train()` renders every field as the native flags the worker passes to `launch_finetune.py`, so the Python and CLI interfaces are the same. Studio's settings schema is `FinetuneConfig` without `dataset_path` and `output_dir`, which Studio owns, and with `base_model_path` defaulting to `nvidia/GR00T-N1.7-3B`.

By default training runs on one GPU. `device="cuda:N"` picks it; otherwise the worker keeps the first GPU that `CUDA_VISIBLE_DEVICES` lists, because GR00T cannot run under the `DataParallel` wrapper that Transformers' `Trainer` uses when it sees several. Each checkpoint holds the fp32 weights (about 12.6 GB) and, by default, the optimizer state (about 9 GB more with the diffusion head tuned), and upstream keeps five. `save_only_model=True` (`--save-only-model`) drops the optimizer state, so that checkpoint cannot resume training; `save_total_limit` (`--save-total-limit`) caps how many are kept. Starting the same command again resumes from the last complete checkpoint in the output directory.

### Several GPUs

`num_gpus=N` (`--num-gpus N`) trains on the first `N` visible GPUs of this machine, with one process per GPU under `torchrun`. Each GPU gets `global_batch_size / N` samples per step.

```bash
CUDA_VISIBLE_DEVICES=1,2,3,4 physicalai train gr00t --num-gpus 4 --global-batch-size 64 \
  --base-model-path nvidia/GR00T-N1.7-3B --dataset-path /data/libero_demo --embodiment-tag LIBERO_PANDA \
  --output-dir runs/gr00t-libero
```

```python
Gr00tEngine(device="cuda:2,3").train(dataclasses.replace(config, num_gpus=2, global_batch_size=64))
```

- **Accuracy.** Upstream's own recipe uses DeepSpeed, which keeps the trained weights in bf16, and draws the same random noise on every GPU. The plugin uses plain DDP with fp32 weights, as on one GPU, and other noise on each GPU, because that trains a better model (see the table).
- **Memory.** Every GPU holds the whole model and optimizer: about 45 GB with 32 samples per GPU.
- **Resuming.** A checkpoint from several GPUs also resumes on one.
- **Stopping.** Ctrl+C, or `hooks.should_stop()`, stops every GPU after the same step. After Ctrl+C upstream still saves the model; the engine API ends the worker 5 s after it cancels, usually before that save finishes. A second Ctrl+C stops at once.
- **Logs.** The console shows the first GPU's output. Every GPU's log is in `<output_dir>/logs/torchrun-<time>-*/`, and an error shows the end of the log of the GPU that failed first.
- **Hangs before the first step.** If every GPU sits at 100 % with under 1 GB allocated, the machine cannot copy between GPUs directly. Set `NCCL_P2P_DISABLE=1`.

Prediction error on 300 recorded frames of a bimanual WidowX dataset, after 1,000 steps with `global_batch_size=128`, trained once each. The two one-GPU runs differ only in their random noise.

| Training                         | Error | Against one GPU |
| -------------------------------- | ----- | --------------- |
| 1 GPU                            | 1.80  |                 |
| 1 GPU, other noise               | 1.76  | -2.3 %          |
| 4 GPUs, upstream's recipe        | 1.96  | +8.5 %          |
| 4 GPUs, DeepSpeed, own noise     | 1.88  | +4.1 %          |
| 4 GPUs, DDP, same noise          | 1.85  | +2.4 %          |
| **4 GPUs, as the plugin trains** | 1.80  | -0.2 %          |

For a robot that GR00T has no embodiment for, train with `NEW_EMBODIMENT` and an upstream modality config, which names the state and action groups, the action horizon, and which actions are relative. Upstream's SO-100 config is `examples/SO100/so100_config.py` in the Isaac-GR00T checkout:

```bash
physicalai train gr00t --base-model-path nvidia/GR00T-N1.7-3B --dataset-path /data/so101 \
  --embodiment-tag NEW_EMBODIMENT --modality-config-path so100_config.py --output-dir runs/gr00t-so101
```

The checkpoint keeps that config, so export and inference need only the dataset's `meta/modality.json`.

Upstream-released checkpoints package the same way; pass the dataset that defines the I/O mapping and the embodiment:

```python
Gr00tEngine.export_openvino(
    "GR00T-N1.7-LIBERO/libero_10", "exports/libero", dataset_path="/data/libero_demo", embodiment_tag="LIBERO_PANDA"
)
```

Three export options fit the package to the robot or simulator; every export method takes them:

- `n_action_steps` runs only the first _n_ actions of each predicted chunk before predicting again (Runtime's `action_chunk_trimmer`). By default Runtime runs the whole chunk.
- `gripper` sends a binary command in place of the gripper prediction, for a model that learned another gripper convention than the robot or simulator takes.
- `cameras` renames the dataset's cameras to the names the robot or simulator sends, such as `{"wrist_image": "image2"}` for Studio's LIBERO gym. Cameras left out keep the dataset's name.

NVIDIA's own LIBERO evaluation runs the released checkpoints with 8 actions per chunk and converts their gripper (learned in [0, 1] with 1 = open) to LIBERO's -1 = open, +1 = close. `LIBERO_GRIPPER` does the same:

```python
from physicalai_gr00t_policy_plugin.runtime.descriptor import LIBERO_GRIPPER

Gr00tEngine.export_native(
    "GR00T-N1.7-LIBERO/libero_spatial",
    "exports/libero_spatial",
    dataset_path="/data/libero_demo",
    embodiment_tag="LIBERO_PANDA",
    n_action_steps=8,
    gripper=LIBERO_GRIPPER,
)
```

To drive a robot or a simulator, give the package to Runtime's control loop. `PolicySource` names each camera's image after its key in `cameras`, so the keys must be the dataset's camera names, or the ones the `cameras` export option gave them:

```python
from physicalai.inference import InferenceModel
from physicalai.runtime import AsyncExecution, PolicySource, RobotRuntime

runtime = RobotRuntime(
    robot=robot,
    cameras={"front": front_camera, "wrist": wrist_camera},  # the dataset's camera names
    fps=30.0,
    action_source=PolicySource(
        InferenceModel("exports/gr00t-native"),
        execution=AsyncExecution(),  # predicts the next chunk while the current one plays
        task="sort the blocks",
    ),
)
with runtime:
    runtime.run(duration_s=60)
```

## Datasets

GR00T trains on LeRobot datasets that carry GR00T's `meta/modality.json`, which names the state and action slices, the cameras, and the task annotation (see upstream's [data preparation guide](https://github.com/NVIDIA/Isaac-GR00T/blob/main/getting_started/data_preparation.md)). Upstream reads only LeRobot v2.1. The training and export workers also read LeRobot v3.0, the format Studio records, in place:

- The episode and task tables come from `meta/episodes/` and `meta/tasks.parquet`.
- Each episode's rows come from the parquet file it shares with other episodes.
- Each frame is decoded from the shared video file by position, as upstream decodes v2.1: the episode's start time times the frame rate counts the frames before it. Training stops if an episode starts between two frames.

GR00T normalizes states and absolute actions with the dataset's 1st and 99th percentiles (q01 and q99) and clips values outside them. LeRobot's `meta/stats.json` cannot supply these: LeRobot combines the percentiles of single episodes, which can give a much narrower range than the whole dataset's. Before training on a v3.0 dataset, the worker therefore computes every statistic GR00T uses from the recorded data, with upstream's own function, and writes them to `meta/gr00t_stats.json`. It leaves `meta/stats.json` as it is, and recomputes its own file for every run, so episodes added since count. As for v2.1, upstream adds `meta/relative_stats.json` for actions that the modality config makes relative.

Checkpoints keep the statistics they trained with. A checkpoint trained on a v3.0 dataset before this change normalizes with LeRobot's percentiles; train it again to use the dataset's.

## Runtime packages

```text
<package>/
├── manifest.json            backend "gr00t", postprocessors from the export options
└── gr00t_n1d7.gr00t/
    ├── package.json         format, embodiment, I/O mapping, pins, export verification
    ├── model/               native checkpoint (safetensors and JSON only)
    └── openvino/            Suite single IR plus config/
```

`package.json` records the environment name, its stable package identity key, and its pins (upstream commit, patch digests, patched tree). Runtime refuses a package whose environment key differs from the installed plugin's. The I/O mapping comes from the dataset's `meta/modality.json`: camera names, state slices, and action slices.

`Engine.load(package, seed=0)` draws GR00T's flow-matching noise from a seeded CPU generator, so native and OpenVINO packages receive identical noise and their actions can be compared directly.

## Model access

`nvidia/GR00T-N1.7-3B` and `nvidia/GR00T-N1.7-LIBERO` are public. Their backbone repository, `nvidia/Cosmos-Reason2-2B`, is gated: accept its license on Hugging Face before training or inference. GR00T builds the backbone from that repository's configuration and processor files, then overwrites every backbone weight with the checkpoint's.

For development without that access, `Gr00tEngine(backbone_source="Qwen/Qwen3-VL-2B-Instruct")` (or `PHYSICALAI_GR00T_BACKBONE_SOURCE=Qwen/Qwen3-VL-2B-Instruct`) builds the identically shaped public Qwen3-VL-2B architecture instead. Tokenization and image preprocessing then differ from NVIDIA's model, so packages record the substitution and Runtime warns when loading them. Do not deploy such packages.

## Security

- No pickle crosses the process boundary: frames carry JSON plus raw buffers of numeric dtypes.
- Workers refuse to execute code from model repositories, even though upstream requests `trust_remote_code=True`.
- Packages copy only safetensors, JSON, and YAML; checkpoint pickles such as `training_args.bin` are excluded.
- GR00T's ZMQ `PolicyServer` is not used: it binds `0.0.0.0` and decodes msgpack-numpy (which unpickles object arrays) before checking its token.

## Validation

Unit tests run without network, GPU, or model weights:

```bash
cd plugins/policies/gr00t && uv run --extra train --extra tests pytest tests
```

With `PHYSICALAI_RUN_GR00T_ENV_TESTS=1`, `tests/test_lerobot_v3.py` also reads LeRobot v3.0 datasets through upstream's own loader in the prepared `robotics-ai-suite-openvino` environment (CPU, about 2 GB, needs the `ffmpeg` command).

For live GPU end-to-end validation (requires a CUDA GPU and about 20 GB of environment and weight downloads), run native fine-tuning via the CLI, then export and load native and OpenVINO packages with `Gr00tEngine.export(...)` and `Engine.load(...)`:

```bash
physicalai train gr00t --base-model-path nvidia/GR00T-N1.7-3B \
  --dataset-path /data/libero_demo --embodiment-tag LIBERO_PANDA \
  --output-dir /tmp/gr00t-run --max-steps 20 --global-batch-size 8
```

Reference end-to-end measurements across both environments with `nvidia/Cosmos-Reason2-2B` on an RTX A6000 host with 16 CPU cores:

| Check                                      | Fine-tuned (20 steps, batch 8)                   | Released `GR00T-N1.7-LIBERO`                       |
| ------------------------------------------ | ------------------------------------------------ | -------------------------------------------------- |
| Native package and Runtime (CUDA)          | 12.6 GB; loads in 11 s; 0.13 s per 16-step chunk | 6.9 GB; loads in 12 s; 0.15 s per chunk            |
| OpenVINO export (Suite patches)            | 105 s; 6.3 GB fp16 IR; cosine 1.0, MAE 2.0e-5    | 98 s; 6.3 GB fp16 IR; cosine 0.9999994, MAE 8.2e-5 |
| OpenVINO Runtime (CPU)                     | loads in 25 s; 1.2 s per chunk                   | loads in 25 s; 1.4 s per chunk                     |
| Native vs OpenVINO, same seeded noise      | mean 5.1e-4, max 4.2e-3                          | mean 9.8e-4, max 6.3e-3                            |
| Chunk MAE vs dataset actions (zero: 0.216) | 0.36 (20 steps is not a trained policy)          | 0.0133 native, 0.0134 OpenVINO                     |
| Reset and replay; package after inference  | identical; unchanged                             | identical; unchanged                               |

The released checkpoint's agreement with recorded actions checks the Runtime I/O mapping end to end: a swapped camera or a misaligned state or action slice would not reach 0.013.

Provisioning from an empty uv cache takes about 4 minutes for `native` (15 GB, including TensorRT and flash-attn) and under a minute for `openvino` (2 GB).

## Limitations

- Training requires CUDA (upstream flash-attn and DeepSpeed build). XPU training is not enabled.
- Multi-GPU training uses the GPUs of one machine.
- Studio's application does not train GR00T or run GR00T packages yet: it imports only its own policies and loads only `openvino` and `torch` exports. Use the engine API, the CLI, and Runtime directly.
- Datasets need GR00T's `meta/modality.json`, which Studio does not write yet.
- Observations must have a single frame per modality (`delta_indices == [0]`).
- Deployment needs the backbone repository in the Hugging Face cache: GR00T constructs the backbone before loading checkpoint weights.
