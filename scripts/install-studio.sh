#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# Native Ubuntu installer and sourceable system-package helpers for Docker.

set -euo pipefail

INSTALL_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/physicalai-studio"
BIN_DIR="$HOME/.local/bin"
BACKEND=auto
ASSUME_YES=false
CHECK_ONLY=false
HAS_GPU=false
SESSION_CHANGED=false
WORK_DIR=""

# Native workflow. Docker only sources the helpers; it never calls main.
main() {
    parse_args "$@"
    check_host
    detect_hardware

    if [[ "$CHECK_ONLY" == true ]]; then
        verify_installation
        return
    fi

    check_install_target
    confirm_install
    WORK_DIR=$(mktemp -d "${TMPDIR:-/tmp}/physicalai-studio.XXXXXXXX")
    trap cleanup EXIT

    install_host_packages
    configure_groups
    install_uv
    install_studio

    local result=0
    verify_installation || result=$?
    if [[ "$SESSION_CHANGED" == true || -f /var/run/reboot-required ]]; then
        warn "Log out and back in for device group membership; reboot if firmware updates require it."
    fi
    info "Start Studio: $BIN_DIR/physicalai-studio serve --host 127.0.0.1"
    info "Then open http://localhost:7860 (no authentication; keep it on loopback)."
    return "$result"
}

info() { printf '[studio] %s\n' "$*"; }
warn() { printf '[warning] %s\n' "$*" >&2; }
die() { printf '[error] %s\n' "$*" >&2; exit 1; }

usage() {
    cat <<'EOF'
Usage: bash install-studio.sh [OPTIONS]

Install the latest compatible stable Studio locally on Ubuntu 26.04 amd64,
including Intel video and GPU compute drivers. Run as your normal user, NOT sudo.
Docker, Node.js and npm are not required. Studio is not started automatically.

Options:
  --yes                  Accept the installation summary (sudo may still prompt)
  --backend auto|xpu|cpu  Training backend (default: detect Intel GPU)
  --install-dir PATH     Dedicated absolute installation directory
  --check                Verify an existing installation; no installation/sudo
  -h, --help             Show this help

Rerunning updates Studio while reusing the environment. Stop Studio first.
NPU/NVIDIA drivers and RealSense-specific udev rules are not installed.
EOF
}

parse_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
        --yes) ASSUME_YES=true ;;
        --check) CHECK_ONLY=true ;;
        --backend)
            [[ $# -ge 2 && -n "$2" ]] || die "Missing value for $1"
            BACKEND="$2"
            shift
            ;;
        --install-dir)
            [[ $# -ge 2 && -n "$2" ]] || die "Missing value for $1"
            INSTALL_DIR="$2"
            shift
            ;;
        -h|--help) usage; exit 0 ;;
        *) die "Unknown option: $1 (see --help)" ;;
        esac
        shift
    done
    case "$BACKEND" in auto|xpu|cpu) ;; *) die "Backend must be auto, xpu or cpu" ;; esac
    [[ "$INSTALL_DIR" == /* && "$INSTALL_DIR" != / && "$INSTALL_DIR" != *$'\n'* ]] || die "Use an absolute installation directory"
}

check_host() {
    [[ "$(id -u)" != 0 ]] || die "Run as your normal user, not root or sudo; sudo is used only for host setup."
    [[ -r /etc/os-release ]] || die "Cannot identify this operating system"
    # shellcheck source=/dev/null
    source /etc/os-release
    [[ "$ID" == ubuntu && "$VERSION_ID" == 26.04 ]] || die "Only Ubuntu 26.04 is supported"
    [[ "$(dpkg --print-architecture)" == amd64 ]] || die "Only amd64 is supported"
}

detect_hardware() {
    local device vendor class
    for device in "${1:-/sys/bus/pci/devices}"/*; do
        [[ -r "$device/vendor" && -r "$device/class" ]] || continue
        read -r vendor < "$device/vendor"
        read -r class < "$device/class"
        if [[ "$vendor" == 0x8086 && "$class" == 0x03* ]]; then
            HAS_GPU=true
            break
        fi
    done
    if [[ "$BACKEND" == auto ]]; then
        if [[ "$HAS_GPU" == true ]]; then
            BACKEND=xpu
        else
            BACKEND=cpu
        fi
    fi
}

download() {
    curl --fail --silent --show-error --location --retry 3 \
        --connect-timeout 20 --max-time 600 --proto '=https' --proto-redir '=https' "$1" -o "$2"
}

confirm_install() {
    info "Install latest stable Studio with backend '$BACKEND' into $INSTALL_DIR."
    info "Install uv if missing, managed Python 3.13, and Ubuntu multimedia/build/USB packages."
    info "Enable universe/multiverse, build PyAV for QSV, and configure camera/robot device groups."
    if [[ "$HAS_GPU" == true ]]; then
        info "Add the signed Kobuk Intel graphics PPA and install GPU compute/media runtimes."
    fi
    [[ "$BACKEND" != xpu || "$HAS_GPU" == true ]] || warn "XPU was requested, but no Intel GPU was detected."
    info "No Docker, npm, NPU drivers, automatic reboot, or changes to stored Studio data."
    if [[ "$ASSUME_YES" == false ]]; then
        local answer
        read -r -p 'Continue? [y/N] ' answer || die "Confirmation required; use --yes for unattended installation"
        [[ "$answer" == y || "$answer" == Y ]] || die "Cancelled"
    fi
}

check_install_target() {
    local launcher="$BIN_DIR/physicalai-studio"
    if [[ -e "$INSTALL_DIR" && ! -f "$INSTALL_DIR/.studio-installer" ]]; then
        die "Refusing to overwrite an unmanaged directory: $INSTALL_DIR"
    fi
    if [[ -e "$launcher" || -L "$launcher" ]]; then
        [[ -f "$INSTALL_DIR/.studio-installer" && -L "$launcher" && "$(readlink "$launcher")" == "$INSTALL_DIR/launch" ]] || \
            die "Refusing to overwrite an existing launcher: $launcher"
    fi
}

install_graphics_repository() {
    # Reuse repositories created by older installers rather than adding a
    # duplicate with a conflicting Signed-By setting. Ubuntu manages new keys.
    if [[ ! -f /etc/apt/sources.list.d/physicalai-intel-graphics.sources ]]; then
        sudo add-apt-repository --yes --no-update ppa:kobuk-team/intel-graphics
    fi
    sudo apt-get update
}

# These helpers do not detect hardware, configure repositories, install firmware,
# or change users. Docker selects its platform and package role explicitly.
# Callers own apt index refresh and cleanup so Docker can keep one image layer.
system_package_list() {
    local platform="$1" role="$2" glib media_runtime
    case "$platform" in
    ubuntu-26.04) glib=libglib2.0-0t64; media_runtime=libmfx-gen1.2 ;;
    debian-13) glib=libglib2.0-0; media_runtime=libmfx-gen1 ;;
    *) die "Unsupported package platform: $platform" ;;
    esac
    local packages=()
    case "$role" in
    python-build)
        packages=(build-essential pkg-config git libclang-dev libusb-1.0-0-dev libgl1 "$glib")
        ;;
    runtime)
        # The toolchain is also needed at runtime by torch.compile/Inductor.
        packages=(build-essential git libegl1 libegl-mesa0 libgl1-mesa-dri libgl1 "$glib"
            libusb-1.0-0 libvpl2 libva2 libva-drm2 libnuma1)
        if [[ "$platform" == debian-13 ]]; then
            # Counterparts of the custom LGPL FFmpeg builder's -dev libraries.
            # Ubuntu's distro FFmpeg pulls its matching codec libraries itself.
            packages+=(libvpx9 libdav1d7)
        fi
        ;;
    distro-video)
        [[ "$platform" == ubuntu-26.04 ]] || die "Distro FFmpeg is native-only; Docker uses its LGPL FFmpeg builder"
        packages=(ffmpeg pkg-config libvpl-dev libavcodec-dev libavformat-dev libavutil-dev
            libswscale-dev libswresample-dev libavdevice-dev libavfilter-dev v4l-utils)
        ;;
    intel-runtime)
        packages=(libze-intel-gpu1 libze1 intel-opencl-icd intel-media-va-driver-non-free
            "$media_runtime" libvpl2 clinfo vainfo)
        if [[ "$platform" == debian-13 ]]; then
            # Preserve the image's existing diagnostics and GPU compiler tools.
            packages+=(libze-dev intel-metrics-discovery intel-gsc intel-ocloc libvpl-tools libva-glx2 va-driver-all)
        fi
        ;;
    *) die "Unknown system package role: $role" ;;
    esac
    printf '%s\n' "${packages[@]}"
}

as_root() {
    if [[ "$EUID" == 0 ]]; then
        "$@"
    else
        sudo "$@"
    fi
}

install_system_packages() {
    local package_output
    # Capture errors before invoking apt; process substitution hides their status.
    package_output=$(system_package_list "$@") || return 1
    local packages=()
    mapfile -t packages <<< "$package_output"
    as_root apt-get install -y --no-install-recommends "${packages[@]}"
}

install_host_packages() {
    sudo -v
    sudo apt-get update
    sudo apt-get install -y --no-install-recommends \
        ca-certificates curl software-properties-common
    # Some minimal Ubuntu images do not enable these components.
    sudo add-apt-repository --yes --no-update universe
    sudo add-apt-repository --yes --no-update multiverse
    sudo apt-get update
    install_system_packages ubuntu-26.04 python-build
    install_system_packages ubuntu-26.04 runtime
    install_system_packages ubuntu-26.04 distro-video
    if [[ "$HAS_GPU" == true ]]; then
        install_graphics_repository
        sudo apt-get install -y --no-install-recommends linux-firmware
        install_system_packages ubuntu-26.04 intel-runtime
    fi
}

configure_groups() {
    local group username
    username=$(id -un)
    for group in video render dialout plugdev; do
        getent group "$group" >/dev/null || sudo groupadd --system "$group"
        if ! id -nG | tr ' ' '\n' | grep -qx "$group"; then
            sudo usermod -aG "$group" "$username"
            SESSION_CHANGED=true
        fi
    done
}

install_uv() {
    if command -v uv >/dev/null 2>&1; then
        UV=$(command -v uv)
    elif [[ -x "$BIN_DIR/uv" ]]; then
        UV="$BIN_DIR/uv"
    else
        download "https://astral.sh/uv/install.sh" "$WORK_DIR/install-uv.sh"
        UV_INSTALL_DIR="$BIN_DIR" UV_NO_MODIFY_PATH=1 sh "$WORK_DIR/install-uv.sh"
        UV="$BIN_DIR/uv"
    fi
    "$UV" --version
}

write_project() {
    # Package-index configuration is not inherited from a wheel's source project.
    # Use explicit per-package routing, never an unrestricted extra index.
    local triton_dependency="" triton_source=""
    if [[ "$BACKEND" == xpu ]]; then
        triton_dependency='"triton-xpu",'
        triton_source='triton-xpu = { index = "pytorch" }'
    fi
    cat > "$1" <<EOF
[project]
name = "physicalai-studio-local"
# Required environment metadata, not a Studio release pin.
version = "0.0.0"
requires-python = ">=3.13,<3.14"
dependencies = [
    "physicalai-studio[$BACKEND]",
    "torch", "torchvision", "torchcodec",
    $triton_dependency
]

[[tool.uv.index]]
name = "pypi"
url = "https://pypi.org/simple"
default = true

[[tool.uv.index]]
name = "pytorch"
url = "https://download.pytorch.org/whl/$BACKEND"
explicit = true

[[tool.uv.index]]
name = "pytorch-cpu"
url = "https://download.pytorch.org/whl/cpu"
explicit = true

[tool.uv.sources]
torch = { index = "pytorch" }
torchvision = { index = "pytorch" }
# CPU decoding avoids CUDA dependencies and works with either training backend.
torchcodec = { index = "pytorch-cpu" }
$triton_source

[tool.uv]
package = false
prerelease = "disallow"
# Build against Ubuntu's FFmpeg instead of PyAV's software-only bundled wheel.
no-binary-package = ["av"]
environments = ["sys_platform == 'linux' and platform_machine == 'x86_64'"]
EOF
}

install_studio() {
    mkdir -p "$INSTALL_DIR" "$BIN_DIR"
    touch "$INSTALL_DIR/.studio-installer"
    write_project "$INSTALL_DIR/pyproject.toml"
    UV_PROJECT_ENVIRONMENT="$INSTALL_DIR/.venv" "$UV" sync --project "$INSTALL_DIR" \
        --python 3.13 --managed-python --no-dev --upgrade-package physicalai-studio
    # Do not require uv or shell PATH changes to launch the installed application.
    {
        printf '#!/usr/bin/env bash\nset -euo pipefail\n'
        # Expand PATH at launch time, not during installation.
        # shellcheck disable=SC2016
        printf 'export PATH=%q:%q:"$PATH"\n' "$INSTALL_DIR/.venv/bin" "$BIN_DIR"
        printf 'export VIRTUAL_ENV=%q\n' "$INSTALL_DIR/.venv"
        printf 'exec %q "$@"\n' "$INSTALL_DIR/.venv/bin/physicalai-studio"
    } > "$INSTALL_DIR/launch"
    chmod 0755 "$INSTALL_DIR/launch"
    ln -sfn "$INSTALL_DIR/launch" "$BIN_DIR/physicalai-studio"
}

# Safe during image builds: checks compiled codecs without opening any hardware.
verify_video_runtime() {
    timeout 90 "$1" - <<'PY'
import av

av.Codec("h264_qsv", "w")
print(f"PyAV {av.__version__}: h264_qsv encoder available; libraries: {av.library_versions}")
PY
}

# Native-only check: confirm GPU discovery and run a small XPU computation.
verify_gpu() {
    timeout 90 "$1" - "$BACKEND" <<'PY'
import sys

import openvino as ov

devices = ov.Core().available_devices
print(f"OpenVINO devices: {devices}")
assert any(device.split(".")[0] == "GPU" for device in devices), "OpenVINO GPU unavailable"

if sys.argv[1] == "xpu":
    import torch
    assert torch.xpu.is_available(), f"XPU unavailable with torch {torch.__version__}"
    assert (torch.ones(4, device="xpu") * 2).sum().item() == 8
    print(f"XPU: {torch.xpu.get_device_name(0)}")
PY
}

verify_installation() {
    local python="$INSTALL_DIR/.venv/bin/python"
    [[ -x "$python" ]] || die "No Studio installation at $INSTALL_DIR"
    if ! "$INSTALL_DIR/.venv/bin/physicalai-studio" --help >/dev/null; then
        warn "Studio CLI failed"
        return 1
    fi
    if ! timeout 90 "$python" - <<'PY'
from importlib.metadata import distribution

dist = distribution("physicalai-studio")
assert dist.locate_file("webui/index.html").is_file(), "Bundled UI missing"
print(f"Studio {dist.version}: CLI and bundled UI installed")
import torchcodec
print(f"TorchCodec {torchcodec.__version__}: video runtime loaded")
PY
    then
        warn "Studio's bundled UI or Python video runtime checks failed"
        return 1
    fi
    if ! verify_video_runtime "$python"; then
        warn "PyAV QSV support is missing"
        return 1
    fi
    if [[ "$HAS_GPU" == true || "$BACKEND" == xpu ]]; then
        if ! verify_gpu "$python"; then
            warn "GPU checks failed. After driver/group changes, reboot and rerun with --check."
            return 2
        fi
    fi
    info "Installation checks passed."
}

cleanup() {
    if [[ -n "$WORK_DIR" ]]; then
        rm -rf -- "$WORK_DIR"
    fi
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    main "$@"
fi
