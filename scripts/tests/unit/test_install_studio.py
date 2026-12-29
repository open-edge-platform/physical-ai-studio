# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Installer regression tests. No root privileges, network, or hardware required.

Run with: python3 -m unittest discover -s scripts/tests/unit -v
"""

import os
import shlex
import subprocess
import tempfile
import tomllib
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "install-studio.sh"


class InstallerTests(unittest.TestCase):
    """Exercise the installer with fake hardware and blocked privilege escalation."""

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def run_bash(self, code: str, *, success: bool = True) -> subprocess.CompletedProcess[str]:
        # A sudo call in a test must fail, never prompt or change the host.
        prelude = (
            f"source {shlex.quote(str(SCRIPT))}\n"
            "sudo() { echo UNEXPECTED_SUDO >&2; exit 99; }\n"
            "apt-get() { echo UNEXPECTED_APT >&2; exit 99; }\n"
        )
        result = subprocess.run(
            ["bash", "-c", prelude + code],
            env={
                **os.environ,
                "HOME": str(self.root),
                "XDG_DATA_HOME": str(self.root / ".local/share"),
            },
            text=True,
            capture_output=True,
            check=False,
            timeout=30,
        )
        if success:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("UNEXPECTED_SUDO", result.stderr)
        self.assertNotIn("UNEXPECTED_APT", result.stderr)
        return result

    def test_help_requires_no_privileges(self) -> None:
        result = self.run_bash("main --help")
        self.assertIn("--check", result.stdout)

    def test_invalid_arguments_fail_before_host_changes(self) -> None:
        for args in ["--version", "--backend cuda", "--backend", "--skip-npu", "--install-dir relative", "--unknown"]:
            with self.subTest(args=args):
                self.run_bash(f"parse_args {args}", success=False)

    def test_rejects_root(self) -> None:
        result = self.run_bash("id() { echo 0; }; check_host", success=False)
        self.assertIn("not root", result.stderr)

    def test_cpu_and_xpu_project_configuration(self) -> None:
        for backend in ["cpu", "xpu"]:
            with self.subTest(backend=backend):
                project = self.root / "pyproject.toml"
                self.run_bash(f"BACKEND={backend}; write_project {shlex.quote(str(project))}")
                config = tomllib.loads(project.read_text())
                deps = config["project"]["dependencies"]
                self.assertIn(f"physicalai-studio[{backend}]", deps)
                self.assertFalse(any("==" in dependency for dependency in deps))
                # Sources apply only to direct dependencies, not transitives.
                for dep in ["torch", "torchvision", "torchcodec"]:
                    self.assertIn(dep, deps)
                uv = config["tool"]["uv"]
                self.assertEqual(uv["sources"]["torch"]["index"], "pytorch")
                self.assertEqual(uv["sources"]["torchcodec"]["index"], "pytorch-cpu")
                self.assertEqual(uv["no-binary-package"], ["av"])
                self.assertEqual(uv["prerelease"], "disallow")
                indexes = {index["name"]: index for index in uv["index"]}
                self.assertTrue(indexes["pytorch"]["explicit"])
                self.assertEqual(indexes["pytorch"]["url"], f"https://download.pytorch.org/whl/{backend}")
                if backend == "xpu":
                    self.assertIn("triton-xpu", deps)
                    self.assertEqual(uv["sources"]["triton-xpu"]["index"], "pytorch")

    def test_no_intel_hardware_uses_cpu(self) -> None:
        self.run_bash(f"detect_hardware {shlex.quote(str(self.root))}; [[ $BACKEND == cpu && $HAS_GPU == false ]]")

    def test_detects_intel_gpu(self) -> None:
        device = self.root / "gpu"
        device.mkdir()
        (device / "vendor").write_text("0x8086\n")
        (device / "class").write_text("0x030000\n")
        self.run_bash(f"detect_hardware {shlex.quote(str(self.root))}; [[ $BACKEND == xpu && $HAS_GPU == true ]]")

    def test_unmanaged_directory_is_not_overwritten(self) -> None:
        result = self.run_bash(f"INSTALL_DIR={shlex.quote(str(self.root))}; check_install_target", success=False)
        self.assertIn("unmanaged", result.stderr)

    def test_existing_launcher_is_not_overwritten(self) -> None:
        bindir = self.root / ".local/bin"
        bindir.mkdir(parents=True)
        (bindir / "physicalai-studio").write_text("user content")
        result = self.run_bash("check_install_target", success=False)
        self.assertIn("existing launcher", result.stderr)

    def test_managed_installation_can_be_reused(self) -> None:
        self.run_bash(
            'mkdir -p "$INSTALL_DIR" "$BIN_DIR"; touch "$INSTALL_DIR/.studio-installer" "$INSTALL_DIR/launch"; '
            'ln -s "$INSTALL_DIR/launch" "$BIN_DIR/physicalai-studio"; check_install_target'
        )

    def test_confirmation_defaults_to_cancel(self) -> None:
        result = self.run_bash("confirm_install </dev/null", success=False)
        self.assertIn("Confirmation required", result.stderr)

    def test_check_does_not_install_anything(self) -> None:
        result = self.run_bash(
            "check_host() { :; }; detect_hardware() { BACKEND=cpu; }; "
            "verify_installation() { echo VERIFIED; }; "
            "install_host_packages() { exit 99; }; main --check"
        )
        self.assertIn("VERIFIED", result.stdout)
        self.assertFalse((self.root / ".local").exists())

    def test_npu_installation_is_not_available(self) -> None:
        self.run_bash("! declare -F install_npu; [[ ! -v HAS_NPU ]]")

    def test_verification_does_not_hide_software_failure(self) -> None:
        # verify_installation is deliberately called in an OR list, as in main.
        self.run_bash(
            'mkdir -p "$INSTALL_DIR/.venv/bin"; '
            'ln -s /usr/bin/false "$INSTALL_DIR/.venv/bin/python"; '
            'ln -s /usr/bin/false "$INSTALL_DIR/.venv/bin/physicalai-studio"; '
            "result=0; verify_installation || result=$?; [[ $result == 1 ]]"
        )

    def test_python_verification_failure_is_not_reported_as_success(self) -> None:
        self.run_bash(
            'mkdir -p "$INSTALL_DIR/.venv/bin"; '
            'ln -s /usr/bin/true "$INSTALL_DIR/.venv/bin/python"; '
            'ln -s /usr/bin/true "$INSTALL_DIR/.venv/bin/physicalai-studio"; '
            "timeout() { cat >/dev/null; return 1; }; "
            "result=0; verify_installation || result=$?; [[ $result == 1 ]]"
        )

    def test_hardware_verification_failure_returns_two(self) -> None:
        self.run_bash(
            'mkdir -p "$INSTALL_DIR/.venv/bin"; BACKEND=xpu; '
            'ln -s /usr/bin/true "$INSTALL_DIR/.venv/bin/python"; '
            'ln -s /usr/bin/true "$INSTALL_DIR/.venv/bin/physicalai-studio"; '
            "timeout() { local probe; probe=$(cat); [[ $probe != *torch.xpu* ]]; }; "
            "result=0; verify_installation || result=$?; [[ $result == 2 ]]"
        )

    def test_components_are_enabled_before_multimedia_packages(self) -> None:
        result = self.run_bash(
            'sudo() { printf "%s\\n" "$*"; }; as_root() { printf "%s\\n" "$*"; }; install_host_packages'
        )
        lines = result.stdout.splitlines()
        universe = next(i for i, line in enumerate(lines) if line.endswith(" universe"))
        multimedia = next(i for i, line in enumerate(lines) if "libavcodec-dev" in line)
        self.assertLess(universe, multimedia)

    def test_launcher_quotes_paths_and_preserves_arguments_on_rerun(self) -> None:
        self.run_bash(
            """
INSTALL_DIR="$HOME/install with spaces"
BACKEND=cpu
UV=fake_uv
fake_uv() {
    mkdir -p "$INSTALL_DIR/.venv/bin"
    printf '#!/bin/bash\nprintf "<%%s>\\n" "$@"\n' > "$INSTALL_DIR/.venv/bin/physicalai-studio"
    chmod +x "$INSTALL_DIR/.venv/bin/physicalai-studio"
}
install_studio
check_install_target
install_studio
"$BIN_DIR/physicalai-studio" serve --host '127.0.0.1' > "$HOME/args"
"""
        )
        self.assertEqual((self.root / "args").read_text(), "<serve>\n<--host>\n<127.0.0.1>\n")

    def test_rerun_requests_latest_stable_studio(self) -> None:
        self.run_bash('BACKEND=cpu; UV=fake_uv; fake_uv() { printf "%s\\n" "$@" > "$HOME/uv-args"; }; install_studio')
        args = (self.root / "uv-args").read_text().splitlines()
        self.assertIn("--managed-python", args)
        self.assertEqual(args[-2:], ["--upgrade-package", "physicalai-studio"])

    def test_uv_download_uses_current_official_installer(self) -> None:
        self.run_bash(
            """
WORK_DIR="$HOME"
command() { return 1; }
download() { printf '%s' "$1" > "$HOME/uv-url"; }
sh() {
    mkdir -p "$BIN_DIR"
    printf '#!/bin/sh\nexit 0\n' > "$BIN_DIR/uv"
    chmod +x "$BIN_DIR/uv"
}
install_uv
"""
        )
        self.assertEqual((self.root / "uv-url").read_text(), "https://astral.sh/uv/install.sh")

    def test_sourcing_does_not_run_native_installation(self) -> None:
        result = self.run_bash(":")
        self.assertEqual(result.stdout, "")
        self.assertEqual(list(self.root.iterdir()), [])

    def test_package_platform_mappings(self) -> None:
        for platform, glib, media in [
            ("ubuntu-26.04", "libglib2.0-0t64", "libmfx-gen1.2"),
            ("debian-13", "libglib2.0-0", "libmfx-gen1"),
        ]:
            with self.subTest(platform=platform):
                packages = self.run_bash(f"system_package_list {platform} python-build").stdout.splitlines()
                self.assertIn(glib, packages)
                self.assertIn("build-essential", packages)
                intel = self.run_bash(f"system_package_list {platform} intel-runtime").stdout.splitlines()
                self.assertIn(media, intel)
                self.assertIn("libze1", intel)
                self.assertIn("intel-media-va-driver-non-free", intel)
                self.assertNotIn("linux-firmware", intel)
                self.assertNotIn("intel-fw-npu", intel)

    def test_docker_runtime_preserves_lgpl_ffmpeg_library_dependencies(self) -> None:
        packages = self.run_bash("system_package_list debian-13 runtime").stdout.splitlines()
        self.assertIn("libvpx9", packages)
        self.assertIn("libdav1d7", packages)
        self.assertIn("libva-drm2", packages)
        self.assertIn("libegl-mesa0", packages)
        self.assertNotIn("ffmpeg", packages)
        self.assertNotIn("libavcodec-dev", packages)

    def test_docker_cannot_select_native_distro_ffmpeg(self) -> None:
        result = self.run_bash("install_system_packages debian-13 distro-video", success=False)
        self.assertIn("native-only", result.stderr)

    def test_invalid_package_selection_fails_before_apt(self) -> None:
        for selection in ["ubuntu-24.04 runtime", "debian-13 auto", "debian-13 npu"]:
            with self.subTest(selection=selection):
                self.run_bash(f"install_system_packages {selection}", success=False)

    def test_package_installation_uses_root_wrapper(self) -> None:
        result = self.run_bash('as_root() { printf "<%s>\\n" "$@"; }; install_system_packages debian-13 python-build')
        args = result.stdout.splitlines()
        self.assertEqual(args[:4], ["<apt-get>", "<install>", "<-y>", "<--no-install-recommends>"])
        self.assertIn("<libclang-dev>", args)
        self.assertIn("<build-essential>", args)

    def test_as_root_invokes_requested_command(self) -> None:
        # Both routes only execute printf; neither can change the host.
        result = self.run_bash('sudo() { "$@"; }; as_root printf "%s" safe')
        self.assertEqual(result.stdout, "safe")

    def test_shared_video_probe_does_not_access_hardware(self) -> None:
        self.run_bash(
            'fake_python() { cat > "$HOME/probe.py"; }; timeout() { shift; "$@"; }; verify_video_runtime fake_python'
        )
        probe = (self.root / "probe.py").read_text()
        self.assertIn('av.Codec("h264_qsv", "w")', probe)
        self.assertNotIn("torch", probe)
        self.assertNotIn("/dev/", probe)
        self.assertNotIn("available_devices", probe)


if __name__ == "__main__":
    unittest.main()
