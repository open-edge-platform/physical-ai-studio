---
sidebar_position: 99
sidebar_label: Security
---

# Security and known limitations

Remote training transfers dataset snapshots to a remote trainer and may forward model-download credentials outside the Studio host. Confirm provider retention, logs, regional requirements, access control, and cleanup before using external infrastructure; see [Storage and data privacy](../../explanation/storage.md).

## General guidance

- Use short-lived, narrowly scoped Hugging Face tokens limited to the access required for training. A remote job may receive model-download credentials.
- Restrict Studio and trainer access to trusted hosts and use encrypted remote connections.
- Removing a target in Studio does not always terminate cloud instances or delete retained storage. Verify cleanup through the provider or trainer administrator.

## Self-hosted SSH

Automatic setup requires passwordless sudo on the trainer host, granted as `NOPASSWD: ALL`. That rule grants unrestricted root access to the SSH user, and Docker group membership, which Studio may also add, is root-equivalent. Use only a trusted, dedicated account on a host you administer; if you cannot grant this access, have an administrator prepare Docker and GPU support manually instead of selecting automatic setup. See [Self-hosted SSH](ssh.md).

## Modal

Modal requires Studio to run on a single-user workstation with its backend bound to a loopback address, which is the default. Modal is disabled on network-exposed backends because the Studio API has no authorization for billable or destructive Modal operations; do not expose the loopback backend through a proxy. Studio forwards its configured Hugging Face token through a Modal runtime Secret, with deployed secrets as a fallback. Deleting a target attempts cloud cleanup, but cleanup is best-effort and not proof that all remote resources have stopped; check the Modal dashboard for remaining resources and charges. See [Modal](modal.md) and [Modal reference](../../reference/training-backends/modal.md).

## AWS EC2 over SSH

The Hugging Face token may be exposed in cloud logs depending on your cloud provider settings; use short-lived tokens scoped to the access required for training. Keep SSH keys and forwarded model-download credentials scoped and protected; the private key path you enter is resolved on the Studio backend host. Delete the CloudFormation stack after training to terminate the EC2 instance and avoid additional AWS charges—removing the trainer from Studio only deletes its registration. See [AWS EC2 over SSH](aws-ec2.md).

## AWS Batch

### Plaintext training credentials in AWS Batch job overrides

When a Hugging Face token or Weights & Biases API key is configured in Studio, AWS Batch jobs receive `HF_TOKEN` and `WANDB_API_KEY` in plaintext through `containerOverrides.environment`. Anyone with read-only access to the AWS Batch job record can read those values, and they may also be logged in CloudTrail.

### Local file permissions on the robot private key

`install-greengrass-snap.sh` sets permissions `0644` on `/var/snap/aws-iot-greengrass/common/greengrass/v2/private.pem.key` so non-root processes on the robot (such as the Studio backend) can use the certificate to request AWS credentials. Any local user or process on that host can read the file and obtain temporary `StudioRole` credentials while the certificate is active.

On hosts shared by multiple users, restrict `/var/snap/aws-iot-greengrass/common/greengrass/v2/private.pem.key` to the user or group that runs Studio (for example, `0640` or `0600`).

### Shared IoT topic scope across robots in the stack

`RobotIoTPolicy` in `aws-batch-trainer.yaml` allows `iot:Publish`, `iot:Receive`, and `iot:Subscribe` on `topic/*` and `topicfilter/*` in the stack's AWS account and region rather than scoping them per robot.

If you need per-robot topic isolation, deploy the stack in a dedicated AWS account or scope `RobotIoTPolicy` to per-robot topic prefixes.

### Certificate cleanup after an interrupted `provision-robot.sh` run

If `provision-robot.sh` fails after attaching the IoT policy (`aws iot attach-policy`) and before linking the certificate to the thing (`aws iot attach-thing-principal`), the newly created certificate remains active and attached to `pai-robot-<stack-uuid>` without being linked to the thing. `deprovision-robot.sh` only looks up certificates attached to the thing and will not remove it automatically.

If provisioning fails after printing `Created ACTIVE certificate <cert-id>`, deactivate, detach, and delete that certificate manually (`aws iot update-certificate --new-status INACTIVE`, `aws iot detach-policy`, and `aws iot delete-certificate`).

### Deprovisioning an offline robot with `--ssh`

When `deprovision-robot.sh` is run with `--ssh <user>@<host>`, it removes the `aws-iot-greengrass` snap over SSH before revoking the robot's certificates in AWS. If the robot cannot be reached over SSH, the script exits before revoking the AWS certificate.

If the robot is offline, run `deprovision-robot.sh` without `--ssh` to remove the AWS resources first, then uninstall the snap on the robot later.

### Certificate deletion during `deprovision-robot.sh`

`deprovision-robot.sh` checks `aws iot list-principal-things` right after detaching the certificate from the thing. If AWS IoT Core has not yet propagated the detachment, the check can still return the thing being removed and skip deleting the certificate.

If the script outputs `Certificate <cert-id> is still used by other things; detached from <thing-name> only` for a certificate that belongs only to that robot, deactivate, detach, and delete the certificate manually.

## Next

- Review [Remote training](README.md).
- Understand what leaves the host in [Storage and data privacy](../../explanation/storage.md).
- Review target boundaries in [Training backends](../../reference/training-backends/README.md).
