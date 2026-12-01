#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# Native Ubuntu installer and sourceable system-package helpers for Docker.

set -Eeuo pipefail

STUDIO_VERSION=0.3.0
UV_VERSION=0.13.10
NPU_VERSION=1.38.0
NPU_ARCHIVE="linux-npu-driver-v${NPU_VERSION}.20260910-34487311128-ubuntu2604.tar.gz"
# Digest published on the Intel GitHub release. Update with NPU_ARCHIVE.
NPU_SHA256=83685e6d92f4db1ca65e442846d487c7feb1335634b33994292ceb38f933bcc7
GRAPHICS_KEY=0C0E6AF955CE463C03FC51574D098D70AFBE5E1F
INSTALL_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/physicalai-studio"
BIN_DIR="$HOME/.local/bin"
BACKEND=auto
ASSUME_YES=false
CHECK_ONLY=false
SKIP_NPU=false
HAS_GPU=false
HAS_NPU=false
SESSION_CHANGED=false
WORK_DIR=""

info() { printf '[studio] %s\n' "$*"; }
warn() { printf '[warning] %s\n' "$*" >&2; }
die() { printf '[error] %s\n' "$*" >&2; exit 1; }

usage() {
    cat <<'EOF'
Usage: bash install-studio.sh [OPTIONS]

Install Physical AI Studio locally on Ubuntu 26.04 amd64, including Intel
video, GPU compute and NPU dependencies. Run as your normal user, NOT sudo.
Docker, Node.js and npm are not required. Studio is not started automatically.

Options:
  --yes                  Accept the installation summary (sudo may still prompt)
  --version VERSION      PyPI Studio release (default: 0.3.0)
  --backend auto|xpu|cpu  Training backend (default: detect Intel GPU)
  --install-dir PATH     Dedicated absolute installation directory
  --skip-npu             Do not install NPU firmware/userspace drivers
  --check                Verify an existing installation; no installation/sudo
  -h, --help             Show this help

Rerunning reuses the environment and lockfile. Stop Studio before rerunning.
The installer does not install NVIDIA drivers or configure RealSense-specific
udev rules. Standard USB cameras and serial robot connections are supported.
EOF
}

parse_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
        --yes) ASSUME_YES=true ;;
        --check) CHECK_ONLY=true ;;
        --skip-npu) SKIP_NPU=true ;;
        --version|--backend|--install-dir)
            [[ $# -ge 2 && -n "$2" ]] || die "Missing value for $1"
            case "$1" in
            --version) STUDIO_VERSION="$2" ;;
            --backend) BACKEND="$2" ;;
            --install-dir) INSTALL_DIR="$2" ;;
            esac
            shift
            ;;
        -h|--help) usage; exit 0 ;;
        *) die "Unknown option: $1 (see --help)" ;;
        esac
        shift
    done
    [[ "$STUDIO_VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+([ab]|rc|\.post|\.dev)?[0-9]*$ ]] || die "Invalid release version"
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
    local device vendor class alias
    for device in "${1:-/sys/bus/pci/devices}"/*; do
        [[ -r "$device/vendor" && -r "$device/class" ]] || continue
        read -r vendor < "$device/vendor"
        read -r class < "$device/class"
        [[ "$vendor" == 0x8086 ]] || continue
        [[ "$class" != 0x03* ]] || HAS_GPU=true
        # Match the kernel's PCI ID table, including hardware with no loaded driver.
        if [[ -r "$device/modalias" ]]; then
            read -r alias < "$device/modalias"
            if modprobe --resolve-alias "$alias" 2>/dev/null | grep -qx intel_vpu; then
                HAS_NPU=true
            fi
        fi
    done
    if [[ "$BACKEND" == auto ]]; then
        BACKEND=cpu
        [[ "$HAS_GPU" == false ]] || BACKEND=xpu
    fi
}

download() {
    curl --fail --silent --show-error --location --retry 3 \
        --connect-timeout 20 --max-time 600 --proto '=https' --proto-redir '=https' "$1" -o "$2"
}

confirm_install() {
    info "Studio $STUDIO_VERSION; backend: $BACKEND; Intel GPU: $HAS_GPU; Intel NPU: $HAS_NPU"
    info "Install directory: $INSTALL_DIR; launcher: $BIN_DIR/physicalai-studio"
    info "Will install Ubuntu multimedia/build/USB packages, uv (if missing), and Python 3.13."
    info "Ubuntu universe and multiverse repositories will be enabled. PyAV will be built locally for QSV."
    if [[ "$HAS_GPU" == true || ( "$HAS_NPU" == true && "$SKIP_NPU" == false ) ]]; then
        info "Will add the signed Kobuk Intel graphics PPA for Ubuntu 26.04 GPU/Level Zero packages."
    fi
    [[ "$BACKEND" != xpu || "$HAS_GPU" == true ]] || warn "XPU was requested, but no Intel GPU was detected."
    [[ "$HAS_NPU" == true ]] || info "No supported Intel NPU detected; skipping NPU-specific packages."
    if [[ "$HAS_NPU" == true && "$SKIP_NPU" == false ]]; then
        info "Will install Intel NPU $NPU_VERSION firmware/compiler/runtime (checksum verified)."
    fi
    info "Will add this user to video, render, dialout and plugdev; a logout/reboot can be required."
    info "No Docker, npm, boot service, kernel replacement, automatic reboot, or Studio data deletion."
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
    local keyring=/etc/apt/keyrings/physicalai-intel-graphics.gpg
    download "https://keyserver.ubuntu.com/pks/lookup?op=get&search=0x$GRAPHICS_KEY" "$WORK_DIR/graphics.asc"
    local fingerprint
    fingerprint=$(gpg --batch --homedir "$WORK_DIR/gnupg" --show-keys --with-colons "$WORK_DIR/graphics.asc" | awk -F: '$1 == "fpr" {print $10; exit}')
    [[ "$fingerprint" == "$GRAPHICS_KEY" ]] || die "Intel graphics PPA signing key fingerprint mismatch"
    gpg --batch --yes --homedir "$WORK_DIR/gnupg" --dearmor --output "$WORK_DIR/graphics.gpg" "$WORK_DIR/graphics.asc"
    sudo install -d -m 0755 /etc/apt/keyrings
    sudo install -m 0644 "$WORK_DIR/graphics.gpg" "$keyring"
    cat > "$WORK_DIR/graphics.sources" <<EOF
Types: deb
URIs: https://ppa.launchpadcontent.net/kobuk-team/intel-graphics/ubuntu
Suites: resolute
Components: main
Architectures: amd64
Signed-By: $keyring
EOF
    sudo install -m 0644 "$WORK_DIR/graphics.sources" /etc/apt/sources.list.d/physicalai-intel-graphics.sources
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
        ca-certificates curl gnupg software-properties-common kmod
    # Some minimal Ubuntu images do not enable these components.
    sudo add-apt-repository --yes --no-update universe
    sudo add-apt-repository --yes --no-update multiverse
    sudo apt-get update
    install_system_packages ubuntu-26.04 python-build
    install_system_packages ubuntu-26.04 runtime
    install_system_packages ubuntu-26.04 distro-video
    if [[ "$HAS_GPU" == true || ( "$HAS_NPU" == true && "$SKIP_NPU" == false ) ]]; then
        install_graphics_repository
        sudo apt-get install -y --no-install-recommends libze1 linux-firmware
    fi
    if [[ "$HAS_GPU" == true ]]; then
        install_system_packages ubuntu-26.04 intel-runtime
    fi
}

install_npu() {
    [[ "$HAS_NPU" == true && "$SKIP_NPU" == false ]] || return 0
    local archive="$WORK_DIR/$NPU_ARCHIVE" package name version installed
    download "https://github.com/intel/linux-npu-driver/releases/download/v$NPU_VERSION/$NPU_ARCHIVE" "$archive"
    printf '%s  %s\n' "$NPU_SHA256" "$archive" | sha256sum --check -
    mkdir "$WORK_DIR/npu"
    tar --extract --gzip --file "$archive" --directory "$WORK_DIR/npu" --no-same-owner --no-same-permissions
    local packages=()
    for name in intel-driver-compiler-npu intel-fw-npu intel-level-zero-npu; do
        local matches=("$WORK_DIR/npu/${name}_"*.deb)
        [[ ${#matches[@]} == 1 && -f "${matches[0]}" ]] || die "Missing or ambiguous NPU package: $name"
        package="${matches[0]}"
        [[ "$(dpkg-deb -f "$package" Package)" == "$name" ]] || die "Unexpected NPU package name"
        version=$(dpkg-deb -f "$package" Version)
        installed=$(dpkg-query -W -f='${Version}' "$name" 2>/dev/null || true)
        if [[ -n "$installed" ]] && dpkg --compare-versions "$installed" gt "$version"; then
            die "Newer $name already installed; use --skip-npu rather than downgrading it"
        fi
        packages+=("$package")
    done
    # apt's sandbox user must be able to read these verified, local packages.
    chmod 0755 "$WORK_DIR" "$WORK_DIR/npu"
    chmod 0644 "${packages[@]}"
    sudo apt-get install -y --no-install-recommends libtbb12 "${packages[@]}"
}

configure_groups() {
    local group username
    username=$(id -un)
    for group in video render dialout plugdev; do
        getent group "$group" >/dev/null || sudo groupadd --system "$group"
        if ! id -nG "$username" | tr ' ' '\n' | grep -qx "$group"; then
            sudo usermod -aG "$group" "$username"
        fi
        if ! id -nG | tr ' ' '\n' | grep -qx "$group"; then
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
        download "https://astral.sh/uv/$UV_VERSION/install.sh" "$WORK_DIR/install-uv.sh"
        UV_INSTALL_DIR="$BIN_DIR" UV_NO_MODIFY_PATH=1 sh "$WORK_DIR/install-uv.sh"
        UV="$BIN_DIR/uv"
    fi
    "$UV" --version
}

write_project() {
    # Package-index configuration is not inherited from a wheel's source project.
    # Use explicit per-package routing, never an unrestricted extra index.
    cat > "$1" <<EOF
[project]
name = "physicalai-studio-local"
version = "0.0.0"
requires-python = ">=3.13,<3.14"
dependencies = [
    "physicalai-studio[$BACKEND]==$STUDIO_VERSION",
    "torch", "torchvision", "torchcodec",
EOF
    if [[ "$BACKEND" == xpu ]]; then
        printf '    "triton-xpu",\n' >> "$1"
    fi
    cat >> "$1" <<EOF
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
# Studio 0.3.0 pins 0.11.1, which has no XPU-index wheel. Decoding uses CPU.
torchcodec = { index = "pytorch-cpu" }
EOF
    if [[ "$BACKEND" == xpu ]]; then
        cat >> "$1" <<'EOF'
triton-xpu = { index = "pytorch" }
EOF
    fi
    # Rebuild the resolved PyAV release against Ubuntu's FFmpeg, not its bundled
    # software-only wheel. uv retains this choice on subsequent syncs.
    cat >> "$1" <<'EOF'

[tool.uv]
package = false
no-binary-package = ["av"]
environments = ["sys_platform == 'linux' and platform_machine == 'x86_64'"]
EOF
}

install_studio() {
    mkdir -p "$INSTALL_DIR" "$BIN_DIR"
    touch "$INSTALL_DIR/.studio-installer"
    write_project "$INSTALL_DIR/pyproject.toml"
    UV_PROJECT_ENVIRONMENT="$INSTALL_DIR/.venv" "$UV" sync --project "$INSTALL_DIR" --python 3.13 --managed-python --no-dev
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

verify_installation() {
    local python="$INSTALL_DIR/.venv/bin/python"
    [[ -x "$python" ]] || die "No Studio installation at $INSTALL_DIR"
    "$INSTALL_DIR/.venv/bin/physicalai-studio" --help >/dev/null || { warn "Studio CLI failed"; return 1; }
    if ! timeout 90 "$python" - <<'PY'
from importlib.metadata import distribution

dist = distribution("physicalai-studio")
assert any(str(p) == "webui/index.html" and dist.locate_file(p).is_file() for p in dist.files or []), "Bundled UI missing"
print(f"Studio {dist.version}: CLI and bundled UI installed")
import torchcodec
print(f"TorchCodec {torchcodec.__version__}: video runtime loaded")
PY
    then
        warn "Studio's bundled UI or Python video runtime checks failed"
        return 1
    fi
    verify_video_runtime "$python" || { warn "PyAV QSV support is missing"; return 1; }
    local failed=false node="" vendor_path vendor
    if [[ "$BACKEND" == xpu ]]; then
        if ! timeout 90 "$python" - <<'PY'
import torch
assert torch.xpu.is_available(), f"XPU unavailable with torch {torch.__version__}"
x = torch.ones(4, device="xpu")
assert (x + x).sum().item() == 8
print(f"XPU tensor computation: {torch.xpu.get_device_name(0)}")
PY
        then
            failed=true
        fi
    fi
    if ! timeout 90 "$python" - "$HAS_GPU" "$HAS_NPU" "$SKIP_NPU" <<'PY'
import sys
import openvino as ov

devices = ov.Core().available_devices
print(f"OpenVINO devices: {devices}")
for needed, prefix in [(sys.argv[1] == "true", "GPU"), (sys.argv[2] == "true" and sys.argv[3] == "false", "NPU")]:
    if needed and not any(d.split(".")[0] == prefix for d in devices):
        raise SystemExit(f"OpenVINO {prefix} unavailable")
PY
    then
        failed=true
    fi
    if [[ "$HAS_GPU" == true ]]; then
        if ! timeout 90 "$python" - <<'PY'
import io
import av
import numpy as np

buffer = io.BytesIO()
with av.open(buffer, mode="w", format="matroska") as output:
    stream = output.add_stream("h264_qsv", rate=1)
    stream.width = stream.height = 128
    stream.pix_fmt = "nv12"
    frame = av.VideoFrame.from_ndarray(np.zeros((128, 128, 3), dtype=np.uint8), format="rgb24")
    for packet in stream.encode(frame):
        output.mux(packet)
    for packet in stream.encode():
        output.mux(packet)
assert buffer.tell() > 0, "QSV produced no output"
print("PyAV QSV: encoded a test frame")
PY
        then
            warn "QSV encoding in Studio's Python environment failed"
            failed=true
        fi
        for vendor_path in /sys/class/drm/renderD*/device/vendor; do
            [[ -r "$vendor_path" ]] || continue
            read -r vendor < "$vendor_path"
            [[ "$vendor" == 0x8086 ]] || continue
            node=${vendor_path%/device/vendor}
            node="/dev/dri/${node##*/}"
            break
        done
        if [[ -z "$node" ]] || ! timeout 90 ffmpeg -hide_banner -loglevel error \
            -init_hw_device "qsv=hw,child_device=$node" -f lavfi -i color=size=128x128:rate=1 \
            -frames:v 1 -c:v h264_qsv -f null -; then
            warn "QSV hardware encoding failed"
            failed=true
        fi
    fi
    if [[ "$failed" == true ]]; then
        warn "Software is installed, but hardware checks failed."
        warn "If drivers/groups just changed, reboot and rerun this script with --check."
        return 2
    fi
    info "Installation checks passed."
}

cleanup() {
    if [[ -n "$WORK_DIR" ]]; then
        rm -rf -- "$WORK_DIR"
    fi
}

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
    trap 'warn "Installation stopped at line $LINENO. Fix the error and rerun; existing Studio data is preserved."' ERR
    mkdir -m 0700 "$WORK_DIR/gnupg"
    install_host_packages
    install_npu
    configure_groups
    install_uv
    install_studio
    local result=0
    verify_installation || result=$?
    if [[ "$SESSION_CHANGED" == true || -f /var/run/reboot-required ]]; then
        warn "Log out and back in for device group membership; reboot if firmware/kernel updates require it."
    fi
    info "Start Studio: $BIN_DIR/physicalai-studio serve --host 127.0.0.1"
    info "Then open http://localhost:7860 (no authentication; keep it on loopback)."
    case ":$PATH:" in *":$BIN_DIR:"*) ;; *) info "For the short command, add $BIN_DIR to PATH." ;; esac
    # Verification failures already explain the problem and their exit status.
    trap - ERR
    return "$result"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    main "$@"
fi
