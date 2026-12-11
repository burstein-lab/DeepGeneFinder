#!/usr/bin/env bash
# ============================================================================
# DeepGeneFinder C++ dependency installer
#
# Usage:
#   ./setup_deps.sh --check            # Check what's available
#   ./setup_deps.sh --install-ubuntu   # Install TensorRT + Arrow on Ubuntu (no sudo)
#   ./setup_deps.sh                    # Install GTest to ./deps/gtest (pybind11 via pip)
#   ./setup_deps.sh /path/to/prefix    # Install GTest to /path/to/prefix/gtest (pybind11 via pip)
#
# --install-ubuntu mode installs to $HOME:
#   TensorRT 10.8 -> $HOME/tensorrt       (from NVIDIA's public CUDA apt repo)
#   Arrow 24.0.0  -> $HOME/arrow/root/usr (from Apache JFrog + Ubuntu debs)
# After install, source setup_env.sh to export their paths (TENSORRT_ROOT,
# CMAKE_PREFIX_PATH, LD_LIBRARY_PATH).
# ============================================================================

set -euo pipefail

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

ok()   { printf "${GREEN}[OK]${NC}    %s\n" "$1"; }
warn() { printf "${YELLOW}[WARN]${NC}  %s\n" "$1"; }
fail() { printf "${RED}[MISS]${NC}  %s\n" "$1"; }

# ============================================================================
# --check mode
# ============================================================================

check_deps() {
    echo "============================================="
    echo "  DeepGeneFinder C++ Dependency Check"
    echo "============================================="
    echo ""

    if command -v nvcc &>/dev/null; then
        ok "CUDA: $(nvcc --version 2>&1 | grep 'release' | sed 's/.*release //' | sed 's/,.*//')"
    else
        fail "CUDA: nvcc not found in PATH"
    fi

    if command -v cmake &>/dev/null; then
        ok "CMake: $(cmake --version | head -1 | sed 's/cmake version //')"
    else
        fail "CMake: not found (need >= 3.25)"
    fi

    if command -v g++ &>/dev/null; then
        ok "g++: $(g++ --version | head -1)"
    elif command -v clang++ &>/dev/null; then
        ok "clang++: $(clang++ --version | head -1)"
    else
        fail "C++ compiler: not found"
    fi

    # TensorRT - version is in NvInferVersion.h (not NvInfer.h)
    if [ -n "${TENSORRT_ROOT:-}" ] && [ -f "${TENSORRT_ROOT}/include/NvInferVersion.h" ]; then
        local vfile="${TENSORRT_ROOT}/include/NvInferVersion.h"
        local maj min pat
        maj=$(awk '/NV_TENSORRT_MAJOR/ {print $3; exit}' "$vfile")
        min=$(awk '/NV_TENSORRT_MINOR/ {print $3; exit}' "$vfile")
        pat=$(awk '/NV_TENSORRT_PATCH/ {print $3; exit}' "$vfile")
        ok "TensorRT: ${maj:-?}.${min:-?}.${pat:-?} at ${TENSORRT_ROOT}"
    else
        warn "TensorRT: not found (run with --install-ubuntu or set TENSORRT_ROOT)"
    fi

    if python3 -c "import pybind11" &>/dev/null; then
        ok "pybind11: $(python3 -c 'import pybind11; print(pybind11.__version__)')"
    else
        warn "pybind11: not installed (pip install pybind11)"
    fi

    if echo '#include <omp.h>' | cpp -x c++ - &>/dev/null 2>&1; then
        ok "OpenMP: available"
    else
        warn "OpenMP: not available (install libomp-dev or use a compiler that ships it)"
    fi

    # Arrow/Parquet - accept ARROW_PREFIX, CMAKE_PREFIX_PATH entry, or pkg-config
    local arrow_found=""
    if pkg-config --exists arrow parquet 2>/dev/null; then
        arrow_found="$(pkg-config --modversion arrow 2>/dev/null)"
    elif [ -n "${ARROW_PREFIX:-}" ] && \
         { [ -d "${ARROW_PREFIX}/lib/cmake/Arrow" ] || [ -d "${ARROW_PREFIX}/lib/x86_64-linux-gnu/cmake/Arrow" ]; }; then
        arrow_found="at ${ARROW_PREFIX}"
    else
        # Scan CMAKE_PREFIX_PATH entries
        IFS=':' read -ra paths <<< "${CMAKE_PREFIX_PATH:-}"
        for p in "${paths[@]}"; do
            if [ -d "$p/lib/cmake/Arrow" ] || [ -d "$p/lib/x86_64-linux-gnu/cmake/Arrow" ]; then
                arrow_found="at $p"
                break
            fi
        done
    fi
    if [ -n "$arrow_found" ]; then
        ok "Arrow/Parquet: $arrow_found"
    else
        warn "Arrow/Parquet: not found (optional, for --format parquet)"
    fi

    if pkg-config --exists gtest 2>/dev/null; then
        ok "GTest: $(pkg-config --modversion gtest 2>/dev/null)"
    else
        ok "GTest: will be auto-fetched by CMake (FetchContent)"
    fi

    ok "nlohmann/json: auto-fetched by CMake (FetchContent)"

    echo ""
    echo "============================================="
    echo ""
    echo "Quick build (minimal, no TensorRT/Parquet):"
    echo "  cd gene_finder_cpp && cmake -B build && cmake --build build -j\$(nproc)"
    echo ""
    echo "Full build:"
    echo "  cd gene_finder_cpp && cmake -B build -DCMAKE_BUILD_TYPE=Release \\"
    echo "    -DTENSORRT_ROOT=\$TENSORRT_ROOT -DDGF_WITH_PARQUET=ON \\"
    echo "    -DDGF_BUILD_PYTHON=ON -DDGF_BUILD_TESTS=ON"
    echo "  cmake --build build -j\$(nproc)"
}

# ============================================================================
# --install-ubuntu mode: no-sudo install of TensorRT + Arrow on Ubuntu 24.04
# Replicates the deb-extraction install flow verified against Ubuntu noble.
# ============================================================================

install_ubuntu() {
    local TRT_PREFIX="${TENSORRT_PREFIX:-$HOME/tensorrt}"
    local ARROW_PREFIX_LOCAL="${ARROW_PREFIX_LOCAL:-$HOME/arrow}"
    local UBUNTU_CODENAME
    UBUNTU_CODENAME=$(. /etc/os-release 2>/dev/null && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}")
    if [ "$UBUNTU_CODENAME" != "noble" ]; then
        warn "Tested on Ubuntu noble (24.04). Current: $UBUNTU_CODENAME. Proceeding anyway."
    fi

    command -v curl >/dev/null || { fail "curl not found"; exit 1; }
    command -v dpkg-deb >/dev/null || { fail "dpkg-deb not found"; exit 1; }

    # --- TensorRT 10.8 from NVIDIA public CUDA apt repo ---
    if [ -f "$TRT_PREFIX/include/NvInfer.h" ]; then
        ok "TensorRT already at $TRT_PREFIX"
    else
        echo ">>> Installing TensorRT 10.8.0.43 to $TRT_PREFIX ..."
        local tmp="$TRT_PREFIX/_debs"
        mkdir -p "$tmp" "$TRT_PREFIX/root" "$TRT_PREFIX/include" "$TRT_PREFIX/lib"
        local BASE=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64
        for p in libnvinfer-headers-dev_10.8.0.43-1+cuda12.8_amd64.deb \
                 libnvinfer-headers-plugin-dev_10.8.0.43-1+cuda12.8_amd64.deb \
                 libnvinfer10_10.8.0.43-1+cuda12.8_amd64.deb \
                 libnvinfer-dev_10.8.0.43-1+cuda12.8_amd64.deb \
                 libnvinfer-plugin10_10.8.0.43-1+cuda12.8_amd64.deb \
                 libnvinfer-plugin-dev_10.8.0.43-1+cuda12.8_amd64.deb \
                 libnvonnxparsers10_10.8.0.43-1+cuda12.8_amd64.deb \
                 libnvonnxparsers-dev_10.8.0.43-1+cuda12.8_amd64.deb; do
            echo "    -> $p"
            curl -sfL -o "$tmp/$p" "$BASE/$p"
        done
        for d in "$tmp"/*.deb; do dpkg-deb -x "$d" "$TRT_PREFIX/root/"; done
        rm -rf "$tmp"
        ln -sfn "$TRT_PREFIX/root/usr/include/x86_64-linux-gnu/"*.h "$TRT_PREFIX/include/"
        for f in "$TRT_PREFIX/root/usr/lib/x86_64-linux-gnu/"*; do
            ln -sfn "$f" "$TRT_PREFIX/lib/$(basename "$f")"
        done
        ok "TensorRT installed to $TRT_PREFIX"
    fi

    # --- Arrow 24.0.0 + Parquet (shared libs; patches ArrowOptions to skip static deps) ---
    if [ -f "$ARROW_PREFIX_LOCAL/root/usr/lib/x86_64-linux-gnu/cmake/Arrow/ArrowConfig.cmake" ]; then
        ok "Arrow already at $ARROW_PREFIX_LOCAL"
    else
        echo ">>> Installing Arrow 24.0.0 to $ARROW_PREFIX_LOCAL ..."
        local tmp="$ARROW_PREFIX_LOCAL/_debs"
        mkdir -p "$tmp" "$ARROW_PREFIX_LOCAL/root"
        local ARROW_BASE=https://apache.jfrog.io/artifactory/arrow/ubuntu/pool/noble/main/a/apache-arrow
        for p in libarrow2400_24.0.0-1_amd64.deb \
                 libarrow-dev_24.0.0-1_amd64.deb \
                 libparquet2400_24.0.0-1_amd64.deb \
                 libparquet-dev_24.0.0-1_amd64.deb; do
            echo "    -> $p"
            curl -sfL -o "$tmp/$p" "$ARROW_BASE/$p"
        done
        # Snappy + Thrift (runtime + dev) from Ubuntu - required by libparquet.so
        echo "    -> apt-get download libsnappy-dev libsnappy1v5 libthrift-0.19.0t64 libthrift-dev"
        (cd "$tmp" && apt-get download libsnappy-dev libsnappy1v5 libthrift-0.19.0t64 libthrift-dev >/dev/null)
        for d in "$tmp"/*.deb; do dpkg-deb -x "$d" "$ARROW_PREFIX_LOCAL/root/"; done
        rm -rf "$tmp"

        # Arrow's CMake config assumes a static build and calls find_package on
        # ~12 bundled deps (Brotli, Protobuf, zstd, re2, utf8proc, absl, ...). For
        # shared-lib use those deps are baked into libarrow.so already - disable
        # the static search so CMake doesn't fail on missing SnappyAlt/BrotliAlt/etc.
        local ARROW_OPTS="$ARROW_PREFIX_LOCAL/root/usr/lib/x86_64-linux-gnu/cmake/Arrow/ArrowOptions.cmake"
        [ -f "$ARROW_OPTS" ] && \
            sed -i 's|set(ARROW_BUILD_STATIC "ON")|set(ARROW_BUILD_STATIC "OFF")|' "$ARROW_OPTS"

        # Snappy CMake targets reference absolute system paths; rewrite to our prefix
        local SNAPPY_CMAKE="$ARROW_PREFIX_LOCAL/root/usr/lib/x86_64-linux-gnu/cmake/Snappy"
        if [ -d "$SNAPPY_CMAKE" ]; then
            find "$SNAPPY_CMAKE" -name '*.cmake' -exec sed -i \
                "s|/usr/lib/x86_64-linux-gnu|$ARROW_PREFIX_LOCAL/root/usr/lib/x86_64-linux-gnu|g" {} +
        fi
        ok "Arrow installed to $ARROW_PREFIX_LOCAL"
    fi

    # --- pybind11 via pip ---
    if ! python3 -c "import pybind11" &>/dev/null; then
        echo ">>> pip install pybind11"
        pip install pybind11
    fi
    ok "pybind11 ready"

    echo ""
    echo "============================================="
    echo "  Done. Add to your shell (or .bashrc):"
    echo "============================================="
    cat <<EOF

    export TENSORRT_ROOT=$TRT_PREFIX
    export ARROW_PREFIX=$ARROW_PREFIX_LOCAL/root/usr
    export CMAKE_PREFIX_PATH="\$ARROW_PREFIX:\${CMAKE_PREFIX_PATH:-}"
    export LD_LIBRARY_PATH="\$TENSORRT_ROOT/lib:\$ARROW_PREFIX/lib/x86_64-linux-gnu:\${LD_LIBRARY_PATH:-}"
    export LDFLAGS="-Wl,-rpath-link=\$ARROW_PREFIX/lib/x86_64-linux-gnu -Wl,-rpath=\$ARROW_PREFIX/lib/x86_64-linux-gnu \${LDFLAGS:-}"

Then build:

    cd gene_finder_cpp
    bash build.sh
EOF
}

# ============================================================================
# Install mode: GTest to a local prefix, pybind11 via pip
# ============================================================================

install_deps() {
    local PREFIX="${1:-$(pwd)/deps}"
    mkdir -p "${PREFIX}"
    PREFIX="$(cd "${PREFIX}" && pwd)"

    echo "============================================="
    echo "  Installing GTest to: ${PREFIX}/gtest (pybind11 via pip)"
    echo "  (For TensorRT + Arrow, use: $0 --install-ubuntu)"
    echo "============================================="
    echo ""

    if ! python3 -c "import pybind11" &>/dev/null 2>&1; then
        echo ">>> Installing pybind11..."
        pip install pybind11
        ok "pybind11 installed"
    else
        ok "pybind11 already installed"
    fi

    if [ ! -d "${PREFIX}/gtest/lib/cmake/GTest" ]; then
        echo ">>> Building GTest..."
        local GTEST_SRC="${PREFIX}/src/googletest"
        if [ ! -d "${GTEST_SRC}" ]; then
            git clone --depth 1 --branch v1.14.0 https://github.com/google/googletest.git "${GTEST_SRC}"
        fi
        cmake -S "${GTEST_SRC}" -B "${GTEST_SRC}/build" \
            -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_INSTALL_PREFIX="${PREFIX}/gtest" \
            -Dgtest_force_shared_crt=ON
        cmake --build "${GTEST_SRC}/build" -j"$(nproc 2>/dev/null || echo 4)"
        cmake --install "${GTEST_SRC}/build"
        ok "GTest installed to ${PREFIX}/gtest"
    else
        ok "GTest already installed at ${PREFIX}/gtest"
    fi

    echo ""
    echo "============================================="
    echo "  Done! Add this to your shell (or .bashrc):"
    echo "============================================="
    echo ""
    echo "export GTEST_PREFIX=\"${PREFIX}/gtest\""
    echo "export CMAKE_PREFIX_PATH=\"${PREFIX}/gtest:\${CMAKE_PREFIX_PATH:-}\""
    echo ""
    echo "Then build:"
    echo "  cd gene_finder_cpp && bash build.sh"
}

# ============================================================================
# Entry point
# ============================================================================

case "${1:-}" in
    --check|-c)
        check_deps
        ;;
    --install-ubuntu)
        install_ubuntu
        ;;
    --help|-h)
        cat <<EOF
Usage: $0 [--check | --install-ubuntu | PREFIX_DIR]

  --check             Check which dependencies are available
  --install-ubuntu    Install TensorRT + Arrow to \$HOME (no sudo, Ubuntu 24.04)
  PREFIX_DIR          Install GTest to PREFIX_DIR (default: ./deps); pybind11 via pip

Environment variables:
  TENSORRT_ROOT       Path to TensorRT installation
  ARROW_PREFIX        Path to Arrow (directory containing lib/cmake/Arrow)
  TENSORRT_PREFIX     (--install-ubuntu) install target for TensorRT [\$HOME/tensorrt]
  ARROW_PREFIX_LOCAL  (--install-ubuntu) install target for Arrow    [\$HOME/arrow]
EOF
        ;;
    *)
        install_deps "${1:-}"
        ;;
esac
