# Single-robot training recipes

These candidates target one recorded robot and one or two manipulation tasks.
They replace simulation workloads as Studio default references, not as benchmarks.
They have **not** been validated with PhysicalAI physical rollouts. Upstream runs
provide starting points, not guarantees for another arm, calibration, or camera setup.

| Policy | Recipe                          | Dataset                             | Batch | Training limit |
| ------ | ------------------------------- | ----------------------------------- | ----: | -------------: |
| ACT    | [SO101](act/so101/default.yaml) | `Daankrol/pick-and-place-multi-obj` |     8 |      10 epochs |

ACT trains the task policy from scratch with a pretrained image backbone. The YAML
example pins the validation split seed to `42`. Studio uses the same holdout
fraction but does not pin the seed, so it may hold out different episodes.

## Reference evidence

- [Real SO101 ACT runs](https://ggando.com/blog/smolvla-so101): 75 demonstrations,
  dual cameras, and physical rollout results. The ACT batch-64 run resizes to
  224x224; our batch-8 baseline keeps native ACT preprocessing.
- [Real WidowX ACT experiment](https://github.com/Nagarakshith1/lerobot_widowX_250):
  the [saved config](https://huggingface.co/msnaga/widowx_250_pick_and_place_block_policy/blob/main/train_config.json)
  has batch 8, 4 workers, LR 1e-5, no AMP/augmentation, and a 100k-step limit.
  Its README reports 60k steps; the exact completed budget is not established.

## Choosing epochs or steps

Studio offers one active training limit: epochs (dataset passes) or steps
(optimizer updates, not samples). The recipe chooses the initial mode; users can
switch modes and edit the budget. Unit switching preserves separate drafts and
does not perform an automatic conversion. Auto batch size does not change a step
limit, but changes how many samples those updates consume.

Studio requests with neither limit keep the five-epoch fallback. If an older
payload contains both, epochs take precedence for compatibility. New step-only
requests are honored as steps, not silently replaced with five epochs. Job and
model summaries retain the selected unit. Remote trainers need an updated image
to accept step-budgeted jobs.

Library YAMLs can use either `trainer.max_epochs` or `trainer.max_steps` already.
Unlike Studio's compatibility rule, Lightning stops at the first of two supplied
limits. When switching a YAML's limit via CLI overrides, disable the other one:

```bash
# Switch the epoch-based ACT recipe to optimizer steps.
physicalai fit --config configs/physicalai/act/so101/default.yaml \
  --trainer.max_epochs=-1 --trainer.max_steps=100000
```

### SnapFlow

Teacher and distillation budgets use the same unit. Distillation is additional,
not part of the teacher limit: 20k teacher steps plus 5k distillation steps means
25k total updates. In Studio recipes, use `SnapflowDefaults(distill_steps=5000)`
with `max_steps`, or `SnapflowDefaults(distill_epochs=3)` with `max_epochs`.
Step-budgeted job payloads use `snapflow_distill_steps`; epoch jobs retain
`snapflow_distill_epochs`. The library's `SnapFlowPhaseCallback` supports the
corresponding `start_step` or `start_epoch` boundary.

Step-budgeted Studio runs validate every 1,000 training batches across epochs,
or sooner for short runs/teachers. Studio currently uses one update per batch.
If no validation checkpoint is saved, the existing final-weight fallback is used.

## Your robot and task

From `library/`, replace the dataset **and its pinned revision** and adjust the
budget. Set `DATASET_REVISION` to your dataset's commit SHA, for example:

```bash
physicalai fit --config configs/physicalai/act/so101/default.yaml \
  --data.init_args.repo_id=your-org/your-task \
  --data.init_args.revision="$DATASET_REVISION" --trainer.max_epochs=10
```

Fine-tuning another robot needs its own recorded actions and normalization
statistics, not another arm's calibration.

Before a full run, check config resolution and run a one-batch smoke test. Validate
with held-out physical rollouts, not just imitation loss. Record the dataset
revision, camera mapping, hardware/software versions, effective batch, update
count, duration, and complete-task successes out of a stated number of trials.
For two tasks, balance demonstrations and report results separately per task.
