---
sidebar_position: 1
sidebar_label: Self-hosted SSH
---

# Self-hosted SSH

## Prepare an SSH host

If you select **Set up Docker and GPU support** for an Ubuntu SSH trainer, Studio installs missing packages and configures Docker on that host. The SSH user needs passwordless sudo for these changes (and for a separately confirmed reboot); an already-ready host does not need it for the prerequisite check. A root SSH user does not need sudo.

CUDA trainers need NVIDIA driver branch 595 or newer. Automatic setup may install or upgrade the driver and require a host reboot.

On the **SSH host**, have an administrator grant the dedicated SSH user non-interactive sudo. For example, replace `trainer` with the SSH username you enter in Studio:

```bash
sudo visudo -f /etc/sudoers.d/physicalai-trainer
```

Add this line in the editor and save:

```text
trainer ALL=(ALL) NOPASSWD: ALL
```

Verify the file has permissions `0440` (`sudo chmod 0440 /etc/sudoers.d/physicalai-trainer` if needed), then log in as that SSH user and check `sudo -n true` succeeds without a prompt before selecting setup in Studio. If it fails, ask the host administrator to check the sudoers policy. Do not put the rule on the Studio backend host: installation runs on the trainer host.

:::warning

`NOPASSWD: ALL` grants unrestricted root access to that SSH user. Use only a trusted, dedicated account on a host you administer; consult your administrator before enabling it. Docker group membership, which Studio may also add, is root-equivalent. If you cannot grant this access, have an administrator prepare Docker and GPU support manually instead of selecting automatic setup.

:::

## Register an SSH trainer in Studio

SSH training targets require the Studio backend to bind to loopback (the default).

1. Open **Settings > Training Targets** and select **SSH Remote Trainer**.
2. Enter a target name.
3. Choose either an **SSH config alias** from `~/.ssh/config` on the Studio backend host or **Connection details** (**Host**, **Port**, **User**, and **Key path** resolved on the backend host).
4. Optionally enable **Set up Docker and GPU support** for an Ubuntu host with passwordless sudo configured above.
5. Save the target, confirm the SSH host key fingerprint when prompted, and verify its status. Studio assigns a local loopback tunnel port automatically.

## Register a Self Managed Remote Trainer (direct URL)

If you already run `physicalai-trainer` on a trusted host (or behind your own reverse proxy / tunnel):

1. Open **Settings > Training Targets** and select **Self Managed Remote Trainer**.
2. Enter a name and the trainer URL (default service port `8001`). Use HTTPS and network restrictions for any cross-host connection; the trainer service has no built-in authentication.
3. Save the target and verify its health status before starting a job.

## Next

- Create and start a job in [Training](../training.md).
- Review provisioning steps in [Self-hosted remote reference](../../reference/training-backends/remote.md).
