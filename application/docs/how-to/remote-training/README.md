---
sidebar_position: 4
sidebar_label: Remote training
---

# Remote training

Remote training executes a training job on a GPU-equipped trainer host. Studio uploads a dataset snapshot, monitors the job, and downloads the model artifacts when training finishes.

Use remote training when the Studio backend host does not meet the policy's GPU requirements or when training must run on dedicated infrastructure. Compare the [training backends](../../reference/training-backends/README.md) before choosing a target.

## Remote training backends

| Backend | Description |
| ------- | ----------- |
| [Self-hosted SSH](ssh.md) | Prepare and connect an Ubuntu GPU host over SSH |
| [Modal](modal.md) | Run on-demand GPU functions on Modal without SSH or AWS |
| [AWS EC2 over SSH](aws-ec2.md) | Deploy a persistent GPU EC2 trainer via CloudFormation and SSH tunnel |
| [AWS Batch](aws-batch.md) | Run one-off jobs on AWS Batch with scale-to-zero compute |

Review shared credential, access, and cleanup guidance plus backend-specific limitations in [Security and known limitations](security.md).

## Next

- Create and start a job in [Training](../training.md).
- Review target boundaries in [Training backends](../../reference/training-backends/README.md).
- Understand what leaves the host in [Storage and data privacy](../../explanation/storage.md).
- Review security guidance and limitations in [Security and known limitations](security.md).
