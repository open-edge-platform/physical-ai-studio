---
sidebar_position: 3
sidebar_label: AWS EC2 over SSH
---

# AWS EC2 over SSH

Studio can create a GPU-backed remote trainer in your AWS account and connect to it through an SSH tunnel.

For cloud-based remote training, the Hugging Face token may be exposed in logs depending on your cloud provider settings. We recommend using short-lived tokens scoped to the access required for training.

:::warning

Delete the CloudFormation stack when you finish training to terminate the EC2 instance and avoid additional AWS charges.

:::

## Prerequisites

Before deploying the stack, you need:

- an AWS account with permission to create the stack and its resources;
- an SSH key pair on the Studio host. The CloudFormation form includes instructions to create one;
- enough EC2 On-Demand quota and capacity for the selected GPU instance type.

## Restrictive networks

If the Studio backend must use a proxy for outbound connections, set the standard proxy environment variables before starting Studio:

```bash
HTTPS_PROXY=http://proxy.example.com:8080
HTTP_PROXY=http://proxy.example.com:8080
```

When running Studio with Docker Compose, set these variables in `application/docker/.env` before starting the containers.

## Deploy the stack

1. In Studio, open **Settings**, then **Training Targets**.
2. Under **Add a training target**, select **SSH Remote Trainer**.
3. Select **Deploy AWS stack**. The template requires **US East (N. Virginia)** (`us-east-1`).
4. Set **Policy to train** to the policy that will run on this trainer.
5. Paste the SSH public key corresponding to the private key on the Studio host.
6. Click apply and wait until the stack status is `CREATE_COMPLETE`.

Stack creation can take up to 5-10 minutes.

## Register the trainer

Open the completed stack's **Outputs** tab, then return to the **Add training target** dialog in Studio.

1. Enter a name for the trainer.
2. Select **Connection details**.
3. Copy the stack outputs into the form:

| CloudFormation output | Studio field |
| --------------------- | ------------ |
| `SshHost`             | **Host**     |
| `SshPort`             | **Port**     |
| `SshUserName`         | **User**     |

4. Set **Key path** to the private key file corresponding to the public key passed to CloudFormation. The path is resolved on the Studio backend host.
5. Select **Add training target**.

Studio automatically assigns an available local loopback port for each SSH trainer. After adding the trainer, return to [Training](../training.md) to create and start a model training job.

## Remove an EC2 trainer

The EC2 instance keeps running after training finishes. Delete its CloudFormation stack when you finish using the trainer to terminate the instance and stop its compute charges. Removing the trainer from Studio only deletes its registration; the AWS resources remain deployed.

## Next

- Create and start a job in [Training](../training.md).
- Review provisioning and security details in [AWS EC2 over SSH reference](../../reference/training-backends/aws-ec2.md).
