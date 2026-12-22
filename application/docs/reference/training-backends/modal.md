---
sidebar_position: 6
---

# Modal

Modal is a provider integration for on-demand remote training. Studio deploys and connects a new NVIDIA trainer on Modal, uploads a dataset snapshot to a Modal Volume, starts one asynchronous GPU call, streams progress and metrics, and downloads the exported model into Studio. No public trainer HTTP endpoint, SSH host, or AWS resources are needed.

## Before you start

- Studio must run on a single-user workstation with its backend bound to a loopback address, which is the default. Modal is disabled on network-exposed backends because the Studio API has no authorization for billable or destructive Modal operations. Do not expose the loopback backend through a proxy.
- Configure Modal credentials for the Studio backend process, using `modal setup` as its OS user or `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`. A login in another environment does not authenticate the backend process. Never bake credentials into an image.

## Deploy from Studio

1. In **Settings > Training Targets**, select **Modal**, and enter a name.
2. Under **Advanced settings**, optionally choose an existing Modal environment and a named Hugging Face Secret as a fallback when Studio has no configured token. Credentials and secret contents are never entered into the form.
3. Review the cloud-cost notice and select **Deploy and connect**. This action confirms creation of a new app and storage Volume; there is no separate setup mode or confirmation checkbox.
4. Wait for deployment. The first image build can take several minutes. Studio saves the target first, then reports deployment progress and errors through its health status. You can close the dialog without stopping deployment.

Studio generates unique app and Volume names and refuses to deploy if either resource already exists. Existing apps are not updated by this flow. Editing a target only edits its connection; it does not redeploy the function. Existing saved targets remain editable.

Studio forwards its configured Hugging Face token through a Modal runtime Secret, with deployment secrets as a fallback.

## Choose a GPU for a training job

In **Train model**, select the Modal target under **Run on**, then use **GPU** to choose **A10G**, **L4**, **A100 (40 GB)**, **L40S**, **A100 (80 GB)**, **H100**, or **H200** for that job. By default, the job uses the GPU configured on the deployed function. Choosing a specific GPU overrides that default for this job only.

GPU changes affect billing and availability. Reattaching to a running job reconnects to its original call without starting another GPU.

## Job behavior

Modal jobs support progress, live metrics, cancellation, and reattachment after a Studio restart. Each execution uses one GPU with a maximum duration of 24 hours; checkpoint continuation and remote base-model resume are not supported. GPU and persistent Volume storage incur Modal charges.

Deployment can incur image-build and storage charges; later training incurs GPU charges. Deleting a target attempts to cancel its training calls, stop its app, and permanently delete its Volume, even if a deployment is still running. Each cleanup step is bounded and attempted independently; the local target is removed even if cloud cleanup fails. Check the Modal dashboard for remaining resources and charges after an error.

Deployment progress is process-local, like managed SSH setup. Restarting Studio interrupts the local deployment command, but cloud work already accepted by Modal can continue. After a restart or failure, inspect the saved target and the Modal dashboard before creating another deployment. A cloud build already accepted before deletion may still finish later; cleanup is best-effort, not proof that all remote resources have stopped.

## Requirements and advanced deployment

Studio requires Modal SDK 1.6.3 or newer for per-job function options. Its backend dependency includes `api-proxy-support`, which is required when the Modal API is reached through an HTTP or SOCKS proxy. Without it, `modal setup` can stall before opening a browser and eventually report that it could not connect.

The automatic flow uses `ghcr.io/open-edge-platform/physicalai-trainer-cuda:main`. Advanced manual deployments can use a custom image or other GPU types, but new connections to them must be registered through the remote-trainer API; the add dialog always creates a new deployment.

See the [Modal setup and operations guide](https://github.com/open-edge-platform/physical-ai-studio/blob/main/application/modal/README.md) for manual deployment commands, defaults, image tags, and storage cleanup.

Next: [Training](../../how-to/training.md) or [Self-hosted remote training](remote.md).
