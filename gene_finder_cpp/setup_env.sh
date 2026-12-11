#!/bin/bash
# Source this file to set up the C++ build environment.
# Usage: source setup_env.sh
#
# Resolution order for each dependency:
#   1. Pre-set env var (TENSORRT_ROOT, ARROW_PREFIX, GTEST_PREFIX,
#      CMAKE_CUDA_COMPILER)
#   2. Common user-local locations ($HOME/tensorrt, $HOME/arrow/root/usr, ...)
#   3. Site prefixes from DGF_SITE_PREFIXES (space-separated directories that
#      may hold tensorrt/, arrow/, gtest/, e.g. a cluster software tree) and
#      environment modules from DGF_ENV_MODULES (space-separated `module load`
#      names) -- both empty by default
#   4. System (not exported; CMake finds them in default search paths)
#
# This script is safe to source in any environment - it prints what it found
# and quietly skips what it didn't.

echo "Setting up DeepGeneFinder C++ environment..."

# --- Optional environment modules (cluster) ---
# e.g. DGF_ENV_MODULES="cmake cuda" (the module names of your site)
if [ -n "${DGF_ENV_MODULES:-}" ] && command -v module >/dev/null 2>&1; then
    for m in $DGF_ENV_MODULES; do
        module load "$m" 2>/dev/null || echo "  (module $m not loaded)"
    done
fi
# Extra install prefixes searched after $HOME (e.g. a shared cluster tree).
read -r -a _dgf_site <<< "${DGF_SITE_PREFIXES:-}"

# --- TensorRT ---
if [ -z "${TENSORRT_ROOT:-}" ]; then
    _cands=("$HOME/tensorrt")
    for p in "${_dgf_site[@]}"; do _cands+=("$p/tensorrt" "$p"/tensorrt/TensorRT-*); done
    for candidate in "${_cands[@]}"; do
        if [ -f "$candidate/include/NvInfer.h" ]; then
            export TENSORRT_ROOT="$candidate"
            break
        fi
    done
fi
if [ -n "${TENSORRT_ROOT:-}" ] && [ -d "$TENSORRT_ROOT/lib" ]; then
    export LD_LIBRARY_PATH="$TENSORRT_ROOT/lib:${LD_LIBRARY_PATH:-}"
fi

# --- Arrow / Parquet ---
# ARROW_PREFIX should be the directory containing lib/cmake/Arrow/ArrowConfig.cmake
if [ -z "${ARROW_PREFIX:-}" ]; then
    _cands=("$HOME/arrow/root/usr" "$HOME/arrow")
    for p in "${_dgf_site[@]}"; do _cands+=("$p/arrow/root/usr" "$p/arrow"); done
    for candidate in "${_cands[@]}"; do
        if [ -d "$candidate/lib/cmake/Arrow" ] || [ -d "$candidate/lib/x86_64-linux-gnu/cmake/Arrow" ]; then
            export ARROW_PREFIX="$candidate"
            break
        fi
    done
fi
if [ -n "${ARROW_PREFIX:-}" ]; then
    export CMAKE_PREFIX_PATH="$ARROW_PREFIX:${CMAKE_PREFIX_PATH:-}"
    export PKG_CONFIG_PATH="$ARROW_PREFIX/lib/pkgconfig:$ARROW_PREFIX/lib/x86_64-linux-gnu/pkgconfig:${PKG_CONFIG_PATH:-}"
    for libdir in "$ARROW_PREFIX/lib/x86_64-linux-gnu" "$ARROW_PREFIX/lib"; do
        if [ -d "$libdir" ]; then
            export LD_LIBRARY_PATH="$libdir:${LD_LIBRARY_PATH:-}"
            # rpath-link for transitive libs (libthrift etc) bundled under the same prefix
            export LDFLAGS="-Wl,-rpath-link=$libdir -Wl,-rpath=$libdir ${LDFLAGS:-}"
        fi
    done
fi

# --- GTest ---
if [ -z "${GTEST_PREFIX:-}" ]; then
    _cands=("$HOME/gtest")
    for p in "${_dgf_site[@]}"; do _cands+=("$p/gtest"); done
    for candidate in "${_cands[@]}"; do
        if [ -d "$candidate/lib/cmake/GTest" ]; then
            export GTEST_PREFIX="$candidate"
            break
        fi
    done
fi
# If GTEST_PREFIX isn't set, CMake's FetchContent fallback in CMakeLists.txt
# will download googletest automatically - that's fine.

# --- CUDA compiler ---
# Respect CMAKE_CUDA_COMPILER if the user set it (e.g. a cluster CUDA's
# bin/nvcc). Otherwise CMake finds nvcc on PATH / CUDA_HOME.
unset _cands _dgf_site

# --- Python module path (if built) ---
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -d "$SCRIPT_DIR/build" ]; then
    export PYTHONPATH="$SCRIPT_DIR/build:${PYTHONPATH:-}"
fi

echo "Environment ready!"
echo "  TENSORRT_ROOT: ${TENSORRT_ROOT:-<not set>}"
echo "  ARROW_PREFIX:  ${ARROW_PREFIX:-<not set>}"
echo "  GTEST_PREFIX:  ${GTEST_PREFIX:-<not set, FetchContent fallback>}"
echo "  CUDA Compiler: ${CMAKE_CUDA_COMPILER:-<from PATH>}"
