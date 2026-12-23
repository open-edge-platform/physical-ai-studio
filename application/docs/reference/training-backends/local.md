---
sidebar_position: 1
---

# Local training

Local training uses the compute resources of the **Studio backend host**. If the UI is opened on a different computer, training still runs on the backend host, not the browser machine.

## Prepare

Install Studio with the CPU, Intel GPU (`xpu`), or NVIDIA GPU (`cuda`) option appropriate to that host. Verify the driver, container device access, policy dependencies, and free memory before a long job.

CPU is a useful starting point for verifying the workflow. It can be impractical for large policies or full training runs. Select a target sized for the chosen model and batch configuration.

## Run

Create a model training job in **Models**, choose local training, select the available device where the UI offers that choice, and inspect startup logs. If the host cannot meet the policy requirements, configure a [remote target](remote.md) instead.

The advanced settings in the training dialog include batch size, training steps, data workers, precision, and an option to compile the model before training. Depending on the amount of VRAM available, you may need to tune them. See [Training](../../how-to/training.md).

Local training does not upload the demonstration dataset to a remote trainer. It may still download pretrained models from external services. Pre-provision model assets if network access is restricted.

## Recover

For memory errors, lower the batch size and check other workloads on the selected device. For download failures, verify Hugging Face permissions and proxy configuration. For missing devices, check drivers and the running container's permissions, not only the host shell.

Next: [Studio troubleshooting](../../how-to/troubleshooting.md#training-and-remote-jobs).
