---
sidebar_position: 4
---

# Storage and data privacy

Studio is **local-first**: the backend host stores project state, datasets, and model artifacts. The browser is a client, not the canonical data store. Container deployments need persistent storage mounts.

## Where data goes

| Operation                            | Data movement                                                                        |
| ------------------------------------ | ------------------------------------------------------------------------------------ |
| Local recording and dataset management | Stored on the Studio backend host                                                  |
| Local training                       | Uses local datasets; may download external pretrained assets                         |
| Self-hosted remote training          | Uploads a dataset snapshot and required job configuration; retrieves artifacts       |
| AWS Batch                            | Stages datasets in S3 and executes jobs in the selected AWS account                  |
| AWS EC2 over SSH                     | Uploads a dataset snapshot over the SSH tunnel; retrieves artifacts                  |
| Modal                                | Uploads a dataset snapshot to a Modal Volume; retrieves artifacts                    |
| Remote inference                     | Sends live observations to the inference host and receives model outputs             |
| Optional Hub import or publishing    | Downloads or uploads explicitly selected assets                                      |

Keeping the original dataset locally does not mean remote jobs never receive a copy. Confirm provider retention, logs, regional requirements, access control, and cleanup before using external infrastructure.

## Backups

Dataset export is portability, not a full backup of application state or model metadata. A recoverable installation also needs its environment configuration, calibration, model artifacts, and consistent application state. Follow [Backup](../how-to/backup.md) for the task checklist and the restoration-validation boundary.

## Credentials and network exposure

Use scoped tokens and keep configuration files out of version control. A remote job may receive model-download credentials. Restrict Studio and trainer access to trusted hosts and use encrypted remote connections. See [Remote training](../how-to/remote-training/README.md) and the [training backend reference](../reference/training-backends/README.md).

Deleting a local target or losing connectivity does not guarantee removal of remote datasets, artifacts, certificates, or paid resources. Verify cleanup through the provider or trainer administrator.
