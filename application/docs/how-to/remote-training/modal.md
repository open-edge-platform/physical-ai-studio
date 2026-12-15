---
sidebar_position: 2
sidebar_label: Modal
---

# Modal

Select **Modal Provider** in **Settings → Training Targets** to train on an on-demand GPU function without SSH or an AWS account. Configure Modal credentials on the Studio backend, then enter a target name and choose **Deploy and connect** to create a new app and storage Volume automatically. Existing saved targets remain editable. Studio forwards its configured Hugging Face token through a Modal runtime Secret, with deployment secrets as a fallback. See [Modal setup and operations](https://github.com/open-edge-platform/physical-ai-studio/blob/main/application/modal/README.md) for cloud costs, GPU selection, credential handling, advanced manual deployment, and storage cleanup.

Modal jobs support progress, live metrics, cancellation, and reattachment after a Studio restart. Each execution uses one GPU with a maximum duration of 24 hours; checkpoint continuation and remote base-model resume are not supported. GPU and persistent Volume storage incur Modal charges.

## Next

- Create and start a job in [Training](../training.md).
- Review credentials and storage details in [Modal reference](../../reference/training-backends/modal.md).
