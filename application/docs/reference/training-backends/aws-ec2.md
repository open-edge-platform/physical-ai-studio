---
sidebar_position: 4
---

# AWS EC2 over SSH

Use an EC2 GPU instance as a persistent SSH-connected training host. This uses Studio's self-hosted trainer workflow, not the one-off [AWS Batch provider](aws-batch.md).

## Provision the host

1. Verify AWS permissions, instance quota and capacity, and the selected policy's compute requirements.
2. Prepare an SSH key pair on the Studio backend host.
3. In **Settings > Training Targets**, select **SSH Remote Trainer**, then **Deploy AWS stack**.
4. Select the policy and supply the SSH public key.
5. Wait for `CREATE_COMPLETE` and retain the stack's connection outputs.

The reviewed template uses `us-east-1`. Use the matching source template rather than assuming every region or instance type is supported unchanged.

Stack creation can take up to 5-10 minutes.

## Register and train

Open the stack's **Outputs** tab and copy the values into the **Add training target** dialog:

| CloudFormation output | Studio field |
| --------------------- | ------------ |
| `SshHost`             | **Host**     |
| `SshPort`             | **Port**     |
| `SshUserName`         | **User**     |

Set **Key path** to the private key file that matches the public key you supplied. The path is resolved on the Studio backend environment; in Docker, that path must be available inside the backend container. Register the target and verify its status before creating a training job.

The [remote trainer](remote.md) receives a dataset snapshot, trains and exports remotely, and returns artifacts. An SSH tunnel protects service traffic; a lost connection does not necessarily stop the remote job.

## Terminate deliberately

The EC2 instance keeps running after training finishes. **Removing it from Studio does not terminate the instance or delete its CloudFormation stack.** Delete the appropriate stack or resources when finished and inspect retained storage and charges.

Keep SSH keys and forwarded model-download tokens scoped and protected. Review the remote provisioning, privilege, and cloud logging guidance in [Remote training](../../how-to/remote-training/aws-ec2.md) before automatic setup.

Next: [AWS Batch](aws-batch.md) for the alternative resource model, or [Training](../../how-to/training.md) to start a job.
