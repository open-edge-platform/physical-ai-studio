/**
 * Auto batch sizing uses Lightning's BatchSizeFinder before the normal training lifecycle.
 * Policies may opt out when their preparation requires a fixed batch size or cannot be run
 * through the tuning callback. The backend enforces the same capability for API callers.
 */
const AUTO_SCALE_BATCH_UNSUPPORTED_POLICIES: ReadonlySet<string> = new Set(['patch_policy']);

/** Whether a policy supports automatic batch-size discovery. */
export const supportsAutoScaleBatch = (policy: string): boolean =>
    !AUTO_SCALE_BATCH_UNSUPPORTED_POLICIES.has(policy.toLowerCase());
