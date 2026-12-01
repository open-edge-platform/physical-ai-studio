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
        prelude = f"source {shlex.quote(str(SCRIPT))}\nsudo() {{ echo UNEXPECTED_SUDO >&2; exit 99; }}\n"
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
        return result

    def test_help_requires_no_privileges(self) -> None:
        result = self.run_bash("main --help")
        self.assertIn("--check", result.stdout)

    def test_invalid_arguments_fail_before_host_changes(self) -> None:
        for args in ["--version", "--backend cuda", "--version '1.0;bad'", "--install-dir relative", "--unknown"]:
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
                self.assertIn(f"physicalai-studio[{backend}]==0.3.0", deps)
                # Sources apply only to direct dependencies, not transitives.
                for dep in ["torch", "torchvision", "torchcodec"]:
                    self.assertIn(dep, deps)
                uv = config["tool"]["uv"]
                self.assertEqual(uv["sources"]["torch"]["index"], "pytorch")
                self.assertEqual(uv["sources"]["torchcodec"]["index"], "pytorch-cpu")
                self.assertEqual(uv["no-binary-package"], ["av"])
                indexes = {index["name"]: index for index in uv["index"]}
                self.assertTrue(indexes["pytorch"]["explicit"])
                self.assertEqual(indexes["pytorch"]["url"], f"https://download.pytorch.org/whl/{backend}")
                if backend == "xpu":
                    self.assertIn("triton-xpu", deps)
                    self.assertEqual(uv["sources"]["triton-xpu"]["index"], "pytorch")

    def test_no_intel_hardware_uses_cpu(self) -> None:
        self.run_bash(f"detect_hardware {shlex.quote(str(self.root))}; [[ $BACKEND == cpu && $HAS_NPU == false ]]")

    def test_detects_gpu_and_unbound_npu_from_kernel_alias(self) -> None:
        for name, pci_class in [("gpu", "0x030000"), ("npu", "0x118000")]:
            device = self.root / name
            device.mkdir()
            (device / "vendor").write_text("0x8086\n")
            (device / "class").write_text(pci_class + "\n")
            (device / "modalias").write_text(name + "\n")
        self.run_bash(
            "modprobe() { if [[ $2 == npu ]]; then echo intel_vpu; else echo xe; fi; }; "
            f"detect_hardware {shlex.quote(str(self.root))}; "
            "[[ $BACKEND == xpu && $HAS_GPU == true && $HAS_NPU == true ]]"
        )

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

    def test_corrupt_npu_archive_is_rejected_before_extraction(self) -> None:
        result = self.run_bash(
            f"WORK_DIR={shlex.quote(str(self.root))}; HAS_NPU=true; "
            'download() { printf corrupt > "$2"; }; '
            "tar() { echo UNEXPECTED_EXTRACTION >&2; exit 98; }; install_npu",
            success=False,
        )
        self.assertIn("FAILED", result.stdout)
        self.assertNotIn("UNEXPECTED_EXTRACTION", result.stderr)

    def test_npu_can_be_skipped(self) -> None:
        self.run_bash("HAS_NPU=true; SKIP_NPU=true; download() { exit 99; }; install_npu")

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
            'timeout() { cat >/dev/null; return 1; }; '
            'result=0; verify_installation || result=$?; [[ $result == 1 ]]'
        )

    def test_hardware_verification_failure_returns_two(self) -> None:
        self.run_bash(
            'mkdir -p "$INSTALL_DIR/.venv/bin"; BACKEND=xpu; '
            'ln -s /usr/bin/true "$INSTALL_DIR/.venv/bin/python"; '
            'ln -s /usr/bin/true "$INSTALL_DIR/.venv/bin/physicalai-studio"; '
            'calls=0; timeout() { cat >/dev/null; calls=$((calls + 1)); [[ $calls != 2 ]]; }; '
            'result=0; verify_installation || result=$?; [[ $result == 2 ]]'
        )

    def test_components_are_enabled_before_multimedia_packages(self) -> None:
        result = self.run_bash('sudo() { printf "%s\\n" "$*"; }; install_host_packages')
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


if __name__ == "__main__":
    unittest.main()
