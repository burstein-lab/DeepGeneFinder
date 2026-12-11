#!/bin/bash
# Clean build artifacts: build/ and every build_*/ directory next to this script
# (whatever the current directory), plus stray in-source CMake files.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "Cleaning build artifacts in $SCRIPT_DIR ..."

shopt -s nullglob
for d in build build_*/; do
    d="${d%/}"
    if [ -d "$d" ]; then
        rm -rf -- "$d"
        echo "Removed $d/"
    fi
done

# Clean CMake cache files that might be outside build/
find . -maxdepth 1 -name "CMakeCache.txt" -delete
find . -maxdepth 1 -name "CMakeFiles" -type d -exec rm -rf {} + 2>/dev/null || true

echo "Clean complete!"
