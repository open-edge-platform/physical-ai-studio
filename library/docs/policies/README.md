---
sidebar_position: 4
sidebar_label: Policies
---

# Policies

`physicalai-train` provides first-party policy implementations under
`physicalai.policies` and thin wrappers for third-party policies from
[Hugging Face LeRobot](https://github.com/huggingface/lerobot).

Use `get_policy(policy_name, source="physicalai")` to create a first-party policy
by short name (the default), or `source="lerobot"` for a LeRobot wrapper.
`list_physicalai_policies()` returns the first-party short names discovered from
the package directories: `act`, `cosmos3`, `molmoact2`, `patch_policy`, `pi05`,
`rldx1`, `smolvla`, and `xr0`.

For sidebar ordering, first-party policies use sequential `sidebar_position`
values starting at `1`, while `lerobot.md` (`99`) stays at the end so new
first-party policies can be appended before it.

## First-Party Policies

| Policy                         | Classes                                                  | Package                            | Export backends                                    | Studio UI    |
| ------------------------------ | -------------------------------------------------------- | ---------------------------------- | -------------------------------------------------- | ------------ |
| [ACT](act.md)                  | `ACT` / `ACTConfig` / `ACTModel`                         | `physicalai.policies.act`          | Torch, OpenVINO, ONNX, ExecuTorch                  | Yes          |
| [SmolVLA](smolvla.md)          | `SmolVLA` / `SmolVLAConfig` / `SmolVLAModel`             | `physicalai.policies.smolvla`      | Torch, OpenVINO, ExecuTorch                        | Yes          |
| [Pi0.5](pi05.md)               | `Pi05` / `Pi05Config` / `Pi05Model`                      | `physicalai.policies.pi05`         | Torch, OpenVINO, ExecuTorch                        | Yes          |
| [MolmoAct2](molmoact2.md)      | `MolmoAct2` / `MolmoAct2Config` / `MolmoAct2Model`       | `physicalai.policies.molmoact2`    | Torch, OpenVINO                                    | Yes          |
| [RLDX-1](rldx1.md)             | `Rldx1` / `Rldx1Config` / `Rldx1Model`                   | `physicalai.policies.rldx1`        | Torch, ONNX, OpenVINO                              | Yes          |
| [XR0](xr0.md)                  | `XR0` / `XR0Config` / `XR0Model`                         | `physicalai.policies.xr0`          | Torch, OpenVINO                                    | Yes          |
| [Cosmos3](cosmos3.md)          | `Cosmos3` / `Cosmos3Config` / `Cosmos3Model`             | `physicalai.policies.cosmos3`      | Not supported by design (native PyTorch inference) | Library only |
| [PatchPolicy](patch-policy.md) | `PatchPolicy` / `PatchPolicyConfig` / `PatchPolicyModel` | `physicalai.policies.patch_policy` | Torch, OpenVINO                                    | Library only |

See [Studio model policies reference](https://github.com/open-edge-platform/physical-ai-studio/blob/main/application/docs/reference/policies.md) for how library policies are exposed in Studio's training wizard.

Model-specific dependencies are shipped as optional extras in
`library/pyproject.toml`: `patch_policy`, `pi05`, `smolvla`, `molmoact2`,
`rldx1`, `xr0`, and `cosmos3`. ACT needs no policy-specific extra beyond the
base installation and hardware (`cpu`/`cu132`/`xpu`) extras.

## Third-Party Policies (LeRobot)

The LeRobot wrapper package exposes one thin named alias per curated policy. Each
alias binds a fixed `POLICY_NAME` and delegates to the native LeRobot policy;
configuration flows through LeRobot's own `PreTrainedConfig` dataclasses. Install
support with `pip install physicalai-train[lerobot]`.

| Alias       | `POLICY_NAME` | Notes                                                                                                      |
| ----------- | ------------- | ---------------------------------------------------------------------------------------------------------- |
| `ACT`       | `act`         | LeRobot ACT (Action Chunking Transformer) policy.                                                          |
| `Diffusion` | `diffusion`   | LeRobot Diffusion Policy.                                                                                  |
| `SmolVLA`   | `smolvla`     | LeRobot SmolVLA policy.                                                                                    |
| `PI0`       | `pi0`         | LeRobot PI0 policy.                                                                                        |
| `PI05`      | `pi05`        | LeRobot PI0.5 policy.                                                                                      |
| `PI0Fast`   | `pi0_fast`    | LeRobot PI0Fast policy.                                                                                    |
| `Groot`     | `groot`       | NVIDIA GR00T-N1. Upstream hardcodes `flash_attention_2`, unavailable on CPU and GPUs without `flash-attn`. |
| `XVLA`      | `xvla`        | LeRobot X-VLA. Direct construction requires a user-supplied `vision_config`.                               |

Other LeRobot-registered policies (for example `vqbet`, `tdmpc`, and `sac`) are
reachable through the dynamic `LeRobotPolicy(policy_name=...)` wrapper as a
best-effort escape hatch; a one-time `UserWarning` is emitted for names outside
the named set.

LeRobot also ships as a native framework engine plugin. `LeRobotEngine` runs
LeRobot's own configuration and trainer inside a locked worker environment, and
`physicalai train lerobot ...` passes arguments through to LeRobot's native CLI.
See [Third-Party Policies (LeRobot)](lerobot.md) for details.

## See Also

- [Policy Design](../explanation/policy/README.md) - Base class, mixins, and common architecture
- [Export & Inference Guide](../how-to/export-inference.md) - Exporting and deploying policies
- [Benchmarking](../how-to/benchmark.md) - Evaluating policies on standardized environments
