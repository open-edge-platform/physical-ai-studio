---
sidebar_position: 9
---

# Troubleshooting

Diagnose the boundary that failed before restarting unrelated components. Record Studio, plugin, Training, and Runtime versions, the selected backend and device, job identity, configuration, and a minimal redacted log excerpt. Do not include tokens or sensitive dataset content.

## Hardware and recording

Verify persistent device identities, connectivity, plugin installation in the backend or container, process permissions, calibration, and exclusive ownership. A Runtime robot protocol implementation does not automatically appear in Studio's catalog.

Check camera previews before recording. Missing codecs must be checked in the backend's PyAV/FFmpeg installation, not only in the host shell. If Studio reports that no video encoder is available, check the backend's PyAV installation and codec support.

A device that a session already holds is refused with `device_in_use`, naming the session, rather than connected twice. Close the session that holds the device before opening the device in another view.

See [Environments](environments.md) and [Virtual USB ports](virtual-usb-ports.md) for device setup.

## Training and remote jobs

- **Out of memory or failed downloads:** inspect the actual trainer environment, batch size, device workloads, model access, and proxy configuration. See [Training](training.md).
- **Job disappears from the UI:** check remote job identity and connectivity before resubmitting; it may still be running.
- **Cannot cancel or clean up:** verify trainer and provider state. Local deletion does not guarantee remote teardown.
- **Cloud charges continue:** inspect EC2 instances, Batch resources, and retained storage. Removing a Studio target registration is not resource deletion.

### Training network errors

If training fails with a network error such as `urlopen error [Errno 99] Cannot assign requested address`, verify that the running container has the expected proxy configuration. Some training paths and model policies may contact external services such as Hugging Face Hub.

From `application/docker/`, check the host `.env`, the rendered Compose configuration, and the running container environment:

```bash
grep -i proxy .env
docker compose config | grep -i proxy
```

If proxy values are present in `.env` but missing from `docker compose ... config` or from the running container, upgrade to Docker Compose v2.24.0+ and recreate the container:

```bash
docker compose up -d --force-recreate
```

See [Remote training](remote-training/README.md) and the [training backend reference](../reference/training-backends/README.md). Remote jobs transfer dataset snapshots and may receive model-download credentials; use only approved deployment boundaries.

## Model execution

Studio execution support is narrower than all downloadable export formats. Check the installed UI, the selected adapter and device, the complete package, and the associated environment.

Stop on unexpected motion. Compare calibration, camera mappings, task inputs, and action semantics before tuning performance. OpenVINO device names are not PyTorch device names: OpenVINO expects `CPU`, `GPU`, or `AUTO`, not `cpu`.

See [Deployment](deployment.md), [Runtime session architecture](../explanation/runtime-session-architecture.md), and [OpenVINO PhysicalAI](https://github.com/openvinotoolkit/physicalai) for runtime behavior.

## Plugin failures

- **The plugin is installed but its robots are missing:** restart Studio. Entry points and the catalog are loaded at backend startup.
- **The plugin is missing from the Plugins page:** manual installation does not add a plugin to the curated UI. Add a reviewed entry to the manifest.
- **A robot cannot connect:** check the payload values, driver dependencies, serial permissions, and probe implementation.

See [Robot plugins](../development/robot-plugins.md#troubleshooting).

## Next

- [Backup](backup.md) before making invasive changes to an installation.
- [Reference](../reference/README.md) for commands and service contracts.
