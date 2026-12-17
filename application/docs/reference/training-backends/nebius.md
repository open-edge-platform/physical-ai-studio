---
sidebar_position: 7
---

# Nebius

Nebius can provide compute for remote training, but a GPU host and a native Studio provider adapter are different integrations. No Nebius registration or setup contract is documented in this repository's Studio documentation.

## Self-managed host path

If you administer a compatible GPU host, prepare the policy's dependencies, driver and container environment, storage, and network access. It can use the documented [self-hosted remote trainer](remote.md) workflow when it satisfies that service's requirements. Registering an SSH host does not make Studio responsible for provisioning or deleting the provider's resources.

## Native provider status

Check the installed Studio target picker for a Nebius option. The picker in the current source lists **Self Managed Remote Trainer**, **SSH Remote Trainer**, **Modal**, and **AWS** as training target types. A native Nebius integration would need its own authentication, job submission, snapshot transfer, logs, artifact retrieval, cancellation, and cleanup instructions. Do not infer this support from the provider's general GPU availability.

## Operations and data

Remote jobs receive dataset snapshots and possibly scoped model-download credentials. Verify transport security, storage retention, regional constraints, and failure recovery. Terminate paid hosts and resources through the provider when no longer needed; removing Studio registration is not resource cleanup.

For a supported path, use [Self-hosted remote training](remote.md). For a new adapter, follow [Other providers](other-providers.md).

Next: [Training backends](README.md).
