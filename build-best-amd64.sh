#!/bin/bash
# build-best-amd64.sh: Cross-compile momonga-llama.cpp on an amd64 host (no GPU needed)
# for NVIDIA Jetson AGX Xavier (aarch64, sm_72 Volta, CUDA 11.4).
#
# Prerequisites on amd64:
#   1. Sync target sysroot from Xavier (once):
#      rsync -aR xavier:/lib xavier:/usr/lib xavier:/usr/include xavier:/usr/local/cuda-11.4/include xavier:/usr/local/cuda-11.4/lib64 /opt/xavier-sysroot
#   2. Install CUDA 11.4 toolkit (x86_64 nvcc) + GCC 10 aarch64 cross compiler
#      (e.g. gcc-10-aarch64-linux-gnu g++-10-aarch64-linux-gnu).
#
# Usage:
#   ./build-best-amd64.sh [build_dir]
#   SYSROOT=/path/to/sysroot ./build-best-amd64.sh
set -euo pipefail

REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BUILD_DIR=${1:-"$REPO_DIR/build-volta-amd64"}
SYSROOT=${SYSROOT:-"/opt/xavier-sysroot"}
JOBS=${JOBS:-$(nproc)}
TARGETS=${TARGETS:-"llama-server llama-cli llama-bench llama-mtmd-cli llama-completion llama-perplexity llama-quantize llama-tokengate"}

NVCC=${NVCC:-"/usr/local/cuda-11.4/bin/nvcc"}
if [ ! -x "$NVCC" ]; then
    NVCC=$(command -v nvcc || true)
fi

if [ -z "${HOST_CC:-}" ]; then
    for c in aarch64-linux-gnu-gcc-10 aarch64-poky-linux-gcc aarch64-linux-gnu-gcc; do
        if command -v "$c" >/dev/null 2>&1; then HOST_CC=$(command -v "$c"); break; fi
    done
fi
if [ -z "${HOST_CXX:-}" ]; then
    for c in aarch64-linux-gnu-g++-10 aarch64-poky-linux-g++ aarch64-linux-gnu-g++; do
        if command -v "$c" >/dev/null 2>&1; then HOST_CXX=$(command -v "$c"); break; fi
    done
fi

echo "======================================================================"
echo "momonga-llama.cpp: amd64 Cross-Build for Jetson Xavier (sm_72)"
echo "======================================================================"
echo "Source dir:   $REPO_DIR"
echo "Build dir:    $BUILD_DIR"
echo "Sysroot:      $SYSROOT"
echo "Build jobs:   $JOBS"
echo "NVCC:         ${NVCC:-NOT FOUND}"
echo "Host CC:      ${HOST_CC:-NOT FOUND}"
echo "Host CXX:     ${HOST_CXX:-NOT FOUND}"
echo "======================================================================"

if [ ! -d "$SYSROOT/usr/include" ]; then
    echo "Error: Xavier sysroot not found at: $SYSROOT" >&2
    echo "Sync it from the Xavier first:" >&2
    echo "  rsync -aR xavier:/lib xavier:/usr/lib xavier:/usr/include xavier:/usr/local/cuda-11.4/include xavier:/usr/local/cuda-11.4/lib64 $SYSROOT" >&2
    exit 1
fi

for bin in "${NVCC:-}" "${HOST_CC:-}" "${HOST_CXX:-}"; do
    if [ -z "$bin" ] || [ ! -x "$bin" ]; then
        echo "Error: Required compiler not found or not executable: ${bin:-<unset>}" >&2
        exit 1
    fi
done

mkdir -p "$BUILD_DIR"
TOOLCHAIN_FILE="$BUILD_DIR/xavier-cross.cmake"

CUDA_TARGET_ROOT="$SYSROOT/usr/local/cuda-11.4"
if [ ! -d "$CUDA_TARGET_ROOT/include" ]; then
    CUDA_TARGET_ROOT="/usr/local/cuda-11.4/targets/aarch64-linux"
fi

cat > "$TOOLCHAIN_FILE" <<EOF
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)
set(CMAKE_SYSROOT "$SYSROOT")

set(CMAKE_C_COMPILER "$HOST_CC")
set(CMAKE_CXX_COMPILER "$HOST_CXX")
set(CMAKE_CUDA_HOST_COMPILER "$HOST_CXX")

# Match Xavier Carmel ARMv8.2 baseline (no dotprod, i8mm, or sve)
set(XAVIER_ARM_FLAGS "-march=armv8.2-a+crc+crypto+fp16+rcpc+rdma+lse")
set(CMAKE_C_FLAGS_INIT "\${XAVIER_ARM_FLAGS}")
set(CMAKE_CXX_FLAGS_INIT "\${XAVIER_ARM_FLAGS}")
set(CMAKE_EXE_LINKER_FLAGS_INIT "-Wl,-rpath-link,$CUDA_TARGET_ROOT/lib -Wl,-rpath-link,$CUDA_TARGET_ROOT/lib/stubs")
set(CMAKE_SHARED_LINKER_FLAGS_INIT "-Wl,-rpath-link,$CUDA_TARGET_ROOT/lib -Wl,-rpath-link,$CUDA_TARGET_ROOT/lib/stubs")

set(CMAKE_FIND_ROOT_PATH "$SYSROOT" "$CUDA_TARGET_ROOT")
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
EOF

CUDA_XCOMP="-I$CUDA_TARGET_ROOT/include -L$CUDA_TARGET_ROOT/lib -L$CUDA_TARGET_ROOT/lib/stubs -Xcompiler=--sysroot=$SYSROOT,-mcpu=generic+crc+lse+fp16+rdma+crypto+nodotprod+noi8mm+nosve"
for inc_dir in \
    "$SYSROOT/usr/include/c++/10.3.0" \
    "$SYSROOT/usr/include/c++/10.3.0/aarch64-momonga-linux" \
    "$SYSROOT/usr/include/c++/10.3.0/aarch64-poky-linux" \
    "$SYSROOT/usr/include/cuda-compat-workarounds"; do
    if [ -d "$inc_dir" ]; then
        CUDA_XCOMP="$CUDA_XCOMP,-isystem,$inc_dir"
    fi
done

echo "[1/2] Configuring CMake (cross-compiling for aarch64 sm_72)..."
cmake -S "$REPO_DIR" -B "$BUILD_DIR" \
  -DCMAKE_TOOLCHAIN_FILE="$TOOLCHAIN_FILE" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=72 \
  -DCMAKE_CUDA_COMPILER="$NVCC" \
  -DCMAKE_CUDA_HOST_COMPILER="$HOST_CXX" \
  -DCMAKE_CUDA_FLAGS="$CUDA_XCOMP" \
  -DCUDAToolkit_ROOT="$CUDA_TARGET_ROOT" \
  -DGGML_CUDA_NO_VMM=ON \
  -DGGML_CUDA_NO_PEER_COPY=ON \
  -DGGML_CUDA_FA=ON \
  -DGGML_CUDA_GRAPHS=ON \
  -DGGML_NATIVE=OFF \
  -DGGML_LTO=OFF \
  -DLLAMA_BUILD_TESTS=OFF

echo "[2/2] Building targets ($TARGETS)..."
# shellcheck disable=SC2086
cmake --build "$BUILD_DIR" -j"$JOBS" --target $TARGETS

echo "======================================================================"
echo "Build SUCCESSFUL. Ship $BUILD_DIR/bin/ to the Xavier:"
echo "  rsync -av $BUILD_DIR/bin/ xavier:/home/triph/juicer/momonga-llama.cpp/build-volta/bin/"
echo "======================================================================"
