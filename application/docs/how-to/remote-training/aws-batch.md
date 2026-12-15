---
sidebar_position: 4
sidebar_label: AWS Batch
---

# AWS Batch

The **AWS Provider** training target runs one-off training jobs on AWS Batch.

For cloud-based remote training, the Hugging Face token may be exposed in logs depending on your cloud provider settings. We recommend using short-lived tokens scoped to the access required for training.

The supplied stack scales compute to zero when idle. Keep it deployed for future training jobs; storage charges still apply.

## Deploy the stack

1. In Studio, open **Settings**, then **Training Targets**, and select **AWS Provider**.
2. Select **Deploy AWS Batch stack** to open the CloudFormation template in the AWS Console, or use an existing deployment. Switch the AWS Console to a region supported by the template.
3. Select the IAM acknowledgement checkbox and create the stack.
4. Wait until the stack status is `CREATE_COMPLETE`, then copy `StackIdentifier` (`<account-id>-<region>-<stack-uuid>`) from the stack's **Outputs** tab.

## Provision robot identity

A robot identity gives the robot its own machine identity so Studio can authenticate with external services such as AWS.

:::note

Using host AWS credentials (`~/.aws` profiles) is intended for development only and is not recommended in production. To use a host profile during development, skip to [Register the training target](#register-the-training-target).

:::

Before provisioning, ensure:

- the administrator machine has AWS CLI v2 authenticated for the stack's account, `curl`, and `ssh`/`scp`;
- the Studio host has `snapd`, `sudo` access, and outbound HTTPS (443) connectivity to AWS IoT endpoints.

From the administrator machine, run [`provision-robot.sh`](https://github.com/open-edge-platform/physical-ai-studio/blob/main/application/cloudformation/provision-robot.sh) with the `StackIdentifier` output from the stack:

```bash
application/cloudformation/provision-robot.sh \
  --thing-name robot-01 \
  --stack-identifier 123456789012-us-east-1-6ba57d60 \
  --ssh <user>@<studio-host>
```

The script creates an AWS IoT thing and active X.509 certificate, delivers the bundle to the robot or Studio host over SSH, installs the `aws-iot-greengrass` snap, and writes `/var/snap/aws-iot-greengrass/common/greengrass/v2/config.yaml` (override with `GREENGRASS_CONFIG_PATH` if stored at a custom path). When this configuration file is present on the Studio backend host, Studio exchanges the device certificate for temporary AWS credentials automatically.

For Docker deployments, add a read-only bind mount of `/var/snap/aws-iot-greengrass/common/greengrass/v2` at the same path inside the Studio container, ensure the backend container user can read the configuration and certificate files, and recreate the container. `GREENGRASS_CONFIG_PATH` must point to a path inside the container; setting it alone does not expose host files.

Without SSH access from the administrator machine, omit `--ssh` to write the bundle to `./robot-bundles/<thing-name>`, copy that directory to the Studio host, and run `sudo ./install-greengrass-snap.sh <bundle-dir>` there.

:::warning

A copy of the private key (`private.pem.key`) remains in the local bundle directory on the administrator machine. Delete the local bundle directory once installation completes.

:::

To prevent a robot from obtaining new temporary AWS credentials without removing its installation, deactivate its certificate using the certificate ID printed during provisioning. Credentials already issued remain valid until they expire (up to `RobotCredentialDurationSeconds`, which can be 12 hours); certificate deactivation alone does not immediately revoke existing role sessions:

```bash
aws iot update-certificate --region <region> --certificate-id <certificate-id> --new-status INACTIVE
```

To remove a robot identity and uninstall the Greengrass snap completely, run [`deprovision-robot.sh`](https://github.com/open-edge-platform/physical-ai-studio/blob/main/application/cloudformation/deprovision-robot.sh) from the administrator machine. Deprovision all robots before deleting the CloudFormation stack so no certificates remain attached to the stack's IoT policy:

```bash
application/cloudformation/deprovision-robot.sh \
  --thing-name robot-01 \
  --stack-identifier 123456789012-us-east-1-6ba57d60 \
  --ssh <user>@<studio-host>
```

## Register the training target

Return to the **Deploy and configure AWS stack** dialog in Studio (**Settings > Training Targets > AWS Provider**):

1. Enter a **Name** for the training target.
2. Paste `StackIdentifier` into **AWS stack ID**.
3. Connect to the stack:
   - **With a provisioned robot identity**: Select **Connect**. Studio exchanges the device certificate for temporary credentials, verifies the stack's AWS Batch job queues, and saves the target.
   - **With a host AWS profile (development only)**: Select **Next**, choose an **AWS profile** that is configured and authenticated on the Studio backend host, and select **Connect**. If validation fails, an error toast explains recovery and the form preserves your inputs. **Back** returns to the stack ID step without discarding your profile selection.

Editing a target uses the same dialog prefilled with the saved stack ID (and profile, when used), without the deployment link. Select **Save changes** to validate and save it.

## Host AWS profiles (development only)

:::warning

Authenticating with a named AWS profile on the Studio backend host is for development only and is not recommended in production. For production deployments, [provision a robot identity](#provision-robot-identity) instead.

:::

When no robot certificate is configured on the host, Studio lists named profiles from `~/.aws` on the backend host. Configure and authenticate a profile with permission to assume the stack's Studio role (for example, using `aws login` or `aws configure --profile studio`), then verify it:

```bash
aws sts get-caller-identity --profile studio
```

In Docker deployments, mount `~/.aws` so it is readable by the backend container user.

Select the profile in Studio when connecting the target (reopen the dropdown to refresh after setup). If the profile's session expires later, renew it on the backend host and select **Check status** in Studio; running jobs continue on AWS and resume reporting in Studio once credentials are renewed.

## Train with AWS Batch

Select **AWS Provider** in the training dialog and choose a policy. Studio selects the instance type, queue, and job definition automatically:

| Policy       | Instance type  |
| ------------ | -------------- |
| ACT, SmolVLA | `g4dn.2xlarge` |
| Pi0.5        | `g6e.2xlarge`  |
| MolmoAct2    | `g7e.8xlarge`  |

Studio uploads the dataset snapshot to S3, submits the Batch job, streams logs and live metrics while it runs, and downloads the trained model when it finishes. Canceling a job in Studio terminates the AWS Batch job.

## Security model and known limitations

This backend's security model and known limitations are documented in [Security and known limitations](security.md#aws-batch).

## Next

- Create and start a job in [Training](../training.md).
- Review IAM, certificate, and deprovisioning details in [AWS Batch reference](../../reference/training-backends/aws-batch.md).
