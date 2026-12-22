#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

echo "[EyeBin] Updating package lists..."
sudo apt-get update

echo "[EyeBin] Please keep any connected RealSense camera unplugged until installation is completed. Installation will continue in 10 seconds..."
sleep 10

echo "[EyeBin] Installing system dependencies..."
# v4l-utils is undocumented by librealsense but required on Ubuntu
sudo apt-get install -y \
    ca-certificates \
    curl \
    gnupg \
    python3 \
    python3-dev \
    python3-venv \
    libusb-1.0-0-dev \
    libudev-dev \
    libssl-dev \
    pkg-config \
    libgtk-3-dev \
    git \
    wget \
    cmake \
    build-essential \
    libglfw3-dev \
    libgl1-mesa-dev \
    libglu1-mesa-dev \
    v4l-utils

echo "[EyeBin] Installing Node.js (version: 24)..."
curl -fsSL https://deb.nodesource.com/setup_24.x | sudo -E bash -
sudo apt-get install -y nodejs

echo "[EyeBin] Ensuring required git submodules are initialized..."
if [ ! -f "$ROOT_DIR/third_party/librealsense/CMakeLists.txt" ] || [ ! -f "$ROOT_DIR/third_party/sam2/setup.py" ]; then
    git -C "$ROOT_DIR" submodule update --init --recursive third_party/librealsense third_party/sam2
fi

echo "[EyeBin] Detecting CUDA toolchain..."
if [ -z "${CUDA_HOME:-}" ]; then
    if command -v nvcc >/dev/null 2>&1; then
        CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
    elif [ -x "/usr/local/cuda/bin/nvcc" ]; then
        CUDA_HOME="/usr/local/cuda"
    fi
fi

if [ -n "${CUDA_HOME:-}" ] && [ -x "$CUDA_HOME/bin/nvcc" ]; then
    export CUDA_HOME
    case ":$PATH:" in
        *":$CUDA_HOME/bin:"*) ;;
        *) export PATH="$CUDA_HOME/bin:$PATH" ;;
    esac
    if [ -d "$CUDA_HOME/lib64" ]; then
        case ":${LD_LIBRARY_PATH:-}:" in
            *":$CUDA_HOME/lib64:"*) ;;
            *) export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
        esac
    fi
    HAS_CUDA=1
    echo "[EyeBin] CUDA detected at $CUDA_HOME ($("$CUDA_HOME/bin/nvcc" --version | tail -n 1))."
else
    HAS_CUDA=0
    echo "[EyeBin] CUDA toolkit (nvcc) not found; continuing with CPU-only native builds."
fi

echo "[EyeBin] Creating virtual environment for Python..."
[ -d "$ROOT_DIR/.venv" ] || python3 -m venv "$ROOT_DIR/.venv"
set +u
# shellcheck disable=SC1091
source "$ROOT_DIR/.venv/bin/activate"
set -u

VENV_PYTHON="$(python3 -c 'import sys; print(sys.executable)')"
VENV_SITE_PACKAGES="$(python3 -c 'import sysconfig; print(sysconfig.get_path("platlib"))')"

echo "[EyeBin] Installing backend Python dependencies..."
python3 -m pip install --upgrade pip setuptools wheel
if [ -n "${EYEBIN_TORCH_INDEX_URL:-}" ]; then
    python3 -m pip install torch torchvision --index-url "$EYEBIN_TORCH_INDEX_URL"
fi
python3 -m pip install -r "$ROOT_DIR/backend/requirements.txt"

echo "[EyeBin] Installing librealsense..."
echo "[EyeBin] Setting up permissions for librealsense..."
cd "$ROOT_DIR/third_party/librealsense"
bash ./scripts/setup_udev_rules.sh

echo "[EyeBin] Trying to apply patched kernel modules for librealsense..."
if bash ./scripts/patch-realsense-ubuntu-lts-hwe.sh; then
    echo "[EyeBin] Patched kernel modules are applied."
else
    echo "[EyeBin] Patched kernel modules couldn't be applied. This generally doesn't cause issues and can be ignored for this project."
fi

if [ -z "${REALSENSE_BUILD_CUDA:-}" ]; then
    if [ "$HAS_CUDA" -eq 1 ]; then
        REALSENSE_BUILD_CUDA=ON
    else
        REALSENSE_BUILD_CUDA=OFF
    fi
fi

echo "[EyeBin] Building librealsense (BUILD_WITH_CUDA=$REALSENSE_BUILD_CUDA)..."
mkdir -p "$ROOT_DIR/third_party/librealsense/build"
cd "$ROOT_DIR/third_party/librealsense/build"
# Clear stale CMake cache so switching BUILD_WITH_CUDA OFF <-> ON probes CUDA cleanly.
rm -f CMakeCache.txt

CMAKE_CUDA_ARGS=("-DBUILD_WITH_CUDA=$REALSENSE_BUILD_CUDA")
if [ "$REALSENSE_BUILD_CUDA" = "ON" ]; then
    if ! command -v nvcc >/dev/null 2>&1; then
        echo "[EyeBin] ERROR: REALSENSE_BUILD_CUDA=ON requested, but nvcc was not found." >&2
        exit 1
    fi
    CMAKE_CUDA_ARGS+=(
        "-DCMAKE_CUDA_COMPILER=$(command -v nvcc)"
        "-DCUDA_TOOLKIT_ROOT_DIR=$CUDA_HOME"
    )
fi

cmake .. \
    -DBUILD_EXAMPLES=ON \
    -DBUILD_PYTHON_BINDINGS=ON \
    -DPYTHON_EXECUTABLE="$VENV_PYTHON" \
    -DPython3_EXECUTABLE="$VENV_PYTHON" \
    -DPYTHON_INSTALL_DIR="$VENV_SITE_PACKAGES" \
    "${CMAKE_CUDA_ARGS[@]}"

NPROC="$(nproc)"
JOBS=$(( NPROC > 1 ? NPROC - 1 : 1 ))

sudo make uninstall || true
make clean
make -j"$JOBS"
sudo make install
sudo ldconfig
sudo chown -R "$(id -u):$(id -g)" "$VENV_SITE_PACKAGES"

cd "$ROOT_DIR"

echo "[EyeBin] Building SAM2..."
if [ -z "${SAM2_BUILD_CUDA:-}" ]; then
    if [ "$HAS_CUDA" -eq 1 ] && python3 -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
        SAM2_BUILD_CUDA=1
    else
        SAM2_BUILD_CUDA=0
    fi
fi
echo "[EyeBin] Building SAM2 with SAM2_BUILD_CUDA=$SAM2_BUILD_CUDA..."
SAM2_BUILD_CUDA="$SAM2_BUILD_CUDA" python3 -m pip install --no-build-isolation -e "$ROOT_DIR/third_party/sam2"

echo "[EyeBin] Downloading SAM2 checkpoints..."
mkdir -p "$ROOT_DIR/checkpoints"
(
    cd "$ROOT_DIR/checkpoints"
    bash "$ROOT_DIR/third_party/sam2/checkpoints/download_ckpts.sh"
)

echo "[EyeBin] Installing frontend dependencies..."
if [ -f "$ROOT_DIR/frontend/package-lock.json" ]; then
    (cd "$ROOT_DIR/frontend" && npm ci)
else
    (cd "$ROOT_DIR/frontend" && npm install)
fi

echo "[EyeBin] Verifying Python CUDA / SAM2 status..."
python3 - <<'EOF'
import torch
print(f"[EyeBin] PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
try:
    import sam2._C  # noqa: F401
    print("[EyeBin] SAM2 CUDA extension (sam2._C): enabled")
except Exception as exc:
    print(f"[EyeBin] SAM2 CUDA extension (sam2._C): not enabled ({exc})")
EOF

echo "[EyeBin] Installation is completed successfully."
