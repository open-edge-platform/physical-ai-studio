# Benchmark Design

Policy evaluation and benchmarking infrastructure.

The benchmark module provides standardized evaluation for trained policies. A `Benchmark` wraps one or more gym environments and runs a policy through them, collecting success rates, rewards, and optional video recordings. Results export to JSON/CSV for analysis and comparison across experiments.

## Documents

- **[VLA Evaluation Harness](vla-evaluation-harness.md)** - External benchmark model-server integration
- **[Pi0.5 SnapFlow on LIBERO](snapflow-libero.md)** - Distilled checkpoint success and inference latency

## Components

| Component          | Purpose                                   |
| ------------------ | ----------------------------------------- |
| `Benchmark`        | Abstract base class for evaluation suites |
| `LiberoBenchmark`  | LIBERO task suite implementation          |
| `BenchmarkResults` | Results aggregation and export            |
| `VideoRecorder`    | Episode video capture                     |

```text
src/physicalai/benchmark/
├── benchmark.py      # Benchmark, LiberoBenchmark
├── results.py        # TaskResult, BenchmarkResults
└── video.py          # VideoRecorder
```

## Architecture

```mermaid
graph TD
    CLI[CLI benchmark subcommand] --> B[Benchmark]
    B --> G[Gym environments]
    B --> P[Policy]
    B --> E[evaluate_policy]
    E --> R[BenchmarkResults]
    E --> V[VideoRecorder]
    R --> JSON[results.json]
    R --> CSV[results.csv]
    V --> MP4[episode videos]
```

## Core Classes

### Benchmark

The main class for the benchmarking. Subclasses implement `create_gyms()` to define which environments to evaluate. The `evaluate()` method runs a policy through each gym, collecting metrics and optionally recording videos.

```python test="skip" reason="interface definition, not executable"
class Benchmark:
    def create_gyms(self) -> list[Gym]: ...
    def evaluate(self, policy: Policy) -> BenchmarkResults: ...
```

### LiberoBenchmark

Concrete implementation for LIBERO task suites. Handles task suite loading, gym creation, and LIBERO-specific configuration. Supports running on a subset of tasks via `task_ids`.

```python test="skip" reason="requires physicalai install and libero"
benchmark = LiberoBenchmark(
    task_suite="libero_10",
    task_ids=[0, 1, 2],      # Optional subset
    num_episodes=20,
    video_dir="./videos",
    record_mode="failures",
)
```

### BenchmarkResults

Collects per-task metrics and provides aggregate statistics. Supports JSON/CSV export for persistence and analysis.

```python test="skip" reason="interface definition, not executable"
@dataclass
class TaskResult:
    task_id: str
    success_rate: float
    mean_reward: float
    std_reward: float
    n_episodes: int

@dataclass
class BenchmarkResults:
    results: list[TaskResult]
    metadata: dict

    def summary(self) -> str: ...
    def to_json(self, path: Path) -> None: ...
    def to_csv(self, path: Path) -> None: ...
```

### VideoRecorder

Captures episodes as MP4 files. The `record_mode` parameter filters which episodes to save—useful for debugging failures without filling disk on successful runs.

```python test="skip" reason="interface example, not executable"
recorder = VideoRecorder(
    output_dir="./videos",
    fps=30,
    record_mode="failures",  # Only save failed episodes
)
```

## CLI Integration

The benchmark subcommand is a standalone `jsonargparse` register module exposed
through `physicalai.cli.subcommands`. Unlike the Trainer-backed commands, it only
instantiates `benchmark`, then loads the policy and checkpoint explicitly.

Implementation notes:

- `build_parser()` adds `benchmark`, `policy`, `ckpt_path`, and `output_dir`
- `_load_policy()` preserves the checkpoint and export-directory loading logic
- `run()` instantiates the benchmark, evaluates the policy, and writes JSON/CSV results

## Execution Flow

1. Parse `--benchmark`, `--policy`, `--ckpt_path` arguments
2. Instantiate benchmark via jsonargparse class_path
3. Load policy from checkpoint
4. For each task: create gym → run episodes → collect metrics → optionally record video
5. Aggregate and export results

## Extension Points

Create custom benchmarks by subclassing `Benchmark` and implementing `create_gyms()`:

```python test="skip" reason="interface example, not executable"
class MyBenchmark(Benchmark):
    def __init__(self, env_name: str, num_episodes: int = 10):
        self.env_name = env_name
        super().__init__(num_episodes=num_episodes)

    def create_gyms(self) -> list[Gym]:
        return [MyGym(self.env_name)]
```

## Related

- [Gyms](../gyms/README.md) - Environment wrappers
- [Eval](../eval/README.md) - Rollout metrics
- [CLI](../cli/README.md) - Command-line interface
