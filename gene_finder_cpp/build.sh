#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=========================================="
echo "DeepGeneFinder C++ Build Script"
echo "=========================================="

echo "Loading environment..."
# shellcheck disable=SC1091
source "$SCRIPT_DIR/setup_env.sh"

# The interpreter the bindings are built for: $PYTHON, else the active
# virtualenv's, else python3 on PATH.
PYTHON="${PYTHON:-${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}}"
PYTHON="${PYTHON:-$(command -v python3)}"
PYBIND11_DIR=$("$PYTHON" -c 'import pybind11; print(pybind11.get_cmake_dir())' 2>/dev/null || echo "")
if [ -z "$PYBIND11_DIR" ]; then
    echo "ERROR: pybind11 not installed for $PYTHON. Run: $PYTHON -m pip install pybind11"
    exit 1
fi

# Build CMake args list dynamically - only pass hints that resolved
CMAKE_ARGS=(
    -S "$SCRIPT_DIR"
    -B "$SCRIPT_DIR/build"
    -DCMAKE_BUILD_TYPE=Release
    -Dpybind11_DIR="$PYBIND11_DIR"
    -DPython_EXECUTABLE="$PYTHON"
    -DDGF_BUILD_PYTHON=ON
    -DDGF_BUILD_CLI=ON
    -DDGF_BUILD_TESTS=ON
    -DDGF_WITH_OPENMP=ON
    -DDGF_MARCH_NATIVE=ON
)

[ -n "${CMAKE_CUDA_COMPILER:-}" ] && CMAKE_ARGS+=(-DCMAKE_CUDA_COMPILER="$CMAKE_CUDA_COMPILER")
[ -n "${TENSORRT_ROOT:-}" ]       && CMAKE_ARGS+=(-DTENSORRT_ROOT="$TENSORRT_ROOT")

# GTest: use local prefix if present, otherwise let CMake FetchContent the fallback
if [ -n "${GTEST_PREFIX:-}" ] && [ -d "$GTEST_PREFIX/lib/cmake/GTest" ]; then
    CMAKE_ARGS+=(-DGTest_DIR="$GTEST_PREFIX/lib/cmake/GTest")
fi

# Arrow/Parquet: enable only if ARROW_PREFIX or pkg-config visibility exists
ARROW_OK=""
if [ -n "${ARROW_PREFIX:-}" ] && \
   { [ -d "$ARROW_PREFIX/lib/cmake/Arrow" ] || [ -d "$ARROW_PREFIX/lib/x86_64-linux-gnu/cmake/Arrow" ]; }; then
    ARROW_OK=1
elif pkg-config --exists arrow parquet 2>/dev/null; then
    ARROW_OK=1
fi
if [ -n "$ARROW_OK" ]; then
    CMAKE_ARGS+=(-DDGF_WITH_PARQUET=ON)
    [ -n "${ARROW_PREFIX:-}" ] && CMAKE_ARGS+=(-DCMAKE_PREFIX_PATH="$ARROW_PREFIX")
else
    echo "  Arrow not found - building without Parquet support"
    CMAKE_ARGS+=(-DDGF_WITH_PARQUET=OFF)
fi

echo ""
echo "  Python:        $PYTHON"
echo "  pybind11:      $PYBIND11_DIR"
echo "  TensorRT:      ${TENSORRT_ROOT:-<auto>}"
if [ -n "$ARROW_OK" ]; then
    echo "  Arrow/Parquet: on (${ARROW_PREFIX:-pkg-config})"
else
    echo "  Arrow/Parquet: off"
fi
echo ""

echo "Configuring CMake..."
cmake "${CMAKE_ARGS[@]}"

echo ""
echo "Building (using all available cores)..."
cmake --build "$SCRIPT_DIR/build" -j"$(nproc)"

echo ""
echo "Running tests..."
(cd "$SCRIPT_DIR/build" && ctest --output-on-failure)

# dgf_infer is built only when CMake found the TensorRT SDK (headers + library);
# a binary left over from an earlier build does not count.
TRT_CACHE_OK=""
if grep -q '^TENSORRT_INCLUDE_DIR:PATH=.' "$SCRIPT_DIR/build/CMakeCache.txt" 2>/dev/null && \
   ! grep -q '^TENSORRT_INCLUDE_DIR:PATH=.*NOTFOUND' "$SCRIPT_DIR/build/CMakeCache.txt" && \
   ! grep -q '^TENSORRT_LIBRARY:FILEPATH=.*NOTFOUND' "$SCRIPT_DIR/build/CMakeCache.txt"; then
    TRT_CACHE_OK=1
fi

echo ""
echo "=========================================="
if [ -n "$TRT_CACHE_OK" ] && [ -x "$SCRIPT_DIR/build/dgf_infer" ]; then
    echo "Build completed successfully!"
    echo "=========================================="
    echo "Binaries:"
    echo "  CLI tool:      $SCRIPT_DIR/build/dgf_infer"
else
    echo "Build completed WITHOUT the dgf_infer CLI"
    echo "=========================================="
    echo "WARNING: the TensorRT SDK (NvInfer.h + libnvinfer) was not found, so dgf_infer"
    echo "  and GPU inference were not built. The pip 'tensorrt' wheel alone is not enough:"
    echo "  it has no C++ headers. Install the SDK with"
    echo "    $SCRIPT_DIR/setup_deps.sh --install-ubuntu"
    echo "  (or set TENSORRT_ROOT to an existing TensorRT installation), then rerun this script."
    echo "  Check what is found with: $SCRIPT_DIR/setup_deps.sh --check"
    echo "Binaries:"
fi
echo "  Python module: $SCRIPT_DIR/build/dgf_cpp*.so"
echo ""
echo "To use the Python module:"
echo "  export PYTHONPATH=$SCRIPT_DIR/build:\$PYTHONPATH"
echo "  python -c 'import dgf_cpp; print(dgf_cpp.__version__)'"
echo ""
