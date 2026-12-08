/**
 * Training on several CUDA GPUs (DDP: `all_devices` or `indices`, local or
 * remote) is only offered for the policies verified end to end under it, and
 * never together with SnapFlow, LoRA or model compilation, which are not
 * verified under DDP yet.
 *
 * Mirrors `MULTI_DEVICE_POLICIES` in `application/backend/src/training/job.py`;
 * the backend rejects a mismatch, this only keeps the UI from offering one.
 */
const MULTI_GPU_POLICIES: ReadonlySet<string> = new Set(['act', 'smolvla']);

/** Whether a policy can train on several CUDA GPUs (local or remote). */
export const supportsMultiGpu = (policy: string): boolean => MULTI_GPU_POLICIES.has(policy.toLowerCase());
