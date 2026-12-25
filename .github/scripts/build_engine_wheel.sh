#!/usr/bin/env bash
# Builds and checks the deepgenefinder-cpp-cu12 / -cu13 wheel (the dgf_infer command) in the manylinux_2_28 image,
# so it installs on glibc 2.28 and newer (RHEL 8, Ubuntu 20.04, ...). The release workflow runs it; to run it here:
#
#   docker run --rm -v "$PWD":/src -w /src quay.io/pypa/manylinux_2_28_x86_64:2026.12.19-1 \
#     bash .github/scripts/build_engine_wheel.sh 13 dist
#
# The toolchain is pinned by sha256: the CUDA parts of one CUDA release (NVIDIA's redist archives, checked against
# the release manifest) and the TensorRT headers of NVIDIA's open-source repository at pip's TensorRT minor version.
# Headers only: the engine loads pip's libnvinfer at run time. auditwheel adds libgomp to the wheel and moves
# dgf_infer to <site-packages>/deepgenefinder_cpp_cuXX.scripts/ (bin/dgf_infer starts it).
set -euo pipefail

cuda=${1:?usage: build_engine_wheel.sh 12|13 OUT_DIR}
out=${2:?usage: build_engine_wheel.sh 12|13 OUT_DIR}
case $cuda in
  13)
    manifest=redistrib_13.0.3.json
    manifest_sha256=d73344990be5d826cf6eedc5495c858eb5923e5ffe7ede7fd6ebdd7be928ffc9
    parts="cuda_nvcc cuda_crt cuda_cudart cuda_cccl cuda_nvtx libnvvm cuda_culibos"
    ;;
  12)
    manifest=redistrib_12.8.1.json
    manifest_sha256=249e28a83008d711d5f72880541c8be6253f6d61608461de4fcb715554a6cf17
    parts="cuda_nvcc cuda_cudart cuda_cccl cuda_nvtx"
    ;;
  *)
    echo "CUDA major version must be 12 or 13, not '$cuda'" >&2
    exit 1
    ;;
esac
trt_tag=v10.16
trt_sha256=239bee69b7e8257b6add47f631c95a9e91cc07e0861365e9aa3f66a08bb166ae

py=/opt/python/cp312-cp312/bin/python
repo=$(pwd)
work=$(mktemp -d)
mkdir -p "$out" "$work/cuda" "$work/tensorrt"
fetch() { curl -fsSL --retry 3 "$1" -o "$2" && echo "$3  $2" | sha256sum -c --quiet; }

# zlib: gzip input (OpenMP comes with the image's GCC)
dnf install -y -q zlib-devel

echo "CUDA ($manifest): $parts"
redist=https://developer.download.nvidia.com/compute/cuda/redist
fetch "$redist/$manifest" "$work/manifest.json" "$manifest_sha256"
for part in $parts; do
  read -r rel sha < <("$py" -c 'import json, sys
p = json.load(open(sys.argv[1]))[sys.argv[2]]["linux-x86_64"]
print(p["relative_path"], p["sha256"])' "$work/manifest.json" "$part")
  fetch "$redist/$rel" "$work/part.tar.xz" "$sha"
  tar -xJf "$work/part.tar.xz" -C "$work/cuda" --strip-components=1
done
ln -s lib "$work/cuda/lib64"  # nvcc links from lib64; the redist archives have lib

echo "TensorRT headers ($trt_tag)"
fetch "https://github.com/NVIDIA/TensorRT/archive/refs/tags/$trt_tag.tar.gz" "$work/trt.tar.gz" "$trt_sha256"
tar -xzf "$work/trt.tar.gz" -C "$work/tensorrt" --strip-components=1 --wildcards '*/include/*'

# The package source: gene_finder_cpp/ is deepgenefinder-cpp-cu13; cu12 renames it.
cp -r "$repo/gene_finder_cpp" "$work/src"
rm -rf "$work/src/build"
cp "$repo/LICENSE" "$repo/NOTICE" "$work/src/"
if [ "$cuda" = 12 ]; then
  sed -i 's/cu13/cu12/g; s/cuda13/cuda12/g; s/CUDA 13/CUDA 12/g' "$work/src/pyproject.toml"
fi

echo "Building"
if ! CUDACXX="$work/cuda/bin/nvcc" CMAKE_BUILD_PARALLEL_LEVEL="$(nproc)" \
  CMAKE_ARGS="-DCUDAToolkit_ROOT=$work/cuda -DCMAKE_CUDA_COMPILER=$work/cuda/bin/nvcc -DTENSORRT_ROOT=$work/tensorrt" \
  "$py" -m pip wheel "$work/src" --no-deps -w "$work/raw" -v > "$work/build.log" 2>&1; then
  tail -80 "$work/build.log"
  exit 1
fi
for found in "OpenMP Found" "Found ZLIB" "TensorRT Include: .* (headers only"; do
  grep -q "$found" "$work/build.log" || { echo "build log lacks '$found'" >&2; exit 1; }
done

auditwheel repair --plat manylinux_2_28_x86_64 --only-plat -w "$out" "$work/raw/"*.whl  # only the 2_28 tag in the name

echo "Checking"
"$py" - "$out" "$cuda" "$repo/gene_finder_cpp/pyproject.toml" "$work" "$repo" << 'EOF'
import email.parser
import os
import re
import subprocess
import sys
import tomllib
import zipfile

out, cuda, pyproject, work, repo = sys.argv[1:]
check = os.path.join(work, "check")
other = "12" if cuda == "13" else "13"
version = tomllib.load(open(pyproject, "rb"))["project"]["version"]
name = f"deepgenefinder_cpp_cu{cuda}"
wheel = os.path.join(out, f"{name}-{version}-py3-none-manylinux_2_28_x86_64.whl")
assert os.path.isfile(wheel), f"{wheel} missing: {os.listdir(out)}"

z = zipfile.ZipFile(wheel)
files = sorted(f for f in z.namelist() if not f.endswith("/"))  # (auditwheel also writes the folders)
dist, data = f"{name}-{version}.dist-info", f"{name}-{version}.data"
allowed = re.compile(
    rf"({re.escape(dist)}/(METADATA|WHEEL|RECORD|licenses/(LICENSE|NOTICE)|sboms/auditwheel\.cdx\.json)"
    rf"|{re.escape(data)}/scripts/dgf_infer|{name}\.scripts/dgf_infer|{name}\.libs/libgomp-[0-9a-f]+\.so[.0-9]*)"
)
assert all(allowed.fullmatch(f) for f in files), f"unexpected files: {[f for f in files if not allowed.fullmatch(f)]}"
assert f"{name}.scripts/dgf_infer" in files, files
for f in files:
    content = z.read(f)
    for build_path in (work, repo):
        assert build_path.encode() not in content, f"{f} holds the build path {build_path}"

meta = email.parser.Parser().parsestr(z.read(f"{dist}/METADATA").decode())
assert meta["Name"] == f"deepgenefinder-cpp-cu{cuda}" and meta["Version"] == version, (meta["Name"], meta["Version"])
assert meta.get_all("Requires-Dist") == [f"tensorrt-cu{cuda}~=10.16.1"], meta.get_all("Requires-Dist")
assert f"CUDA {cuda}" in meta["Summary"] and f"[cuda{cuda}]" in meta["Summary"], meta["Summary"]
assert other not in meta["Summary"], meta["Summary"]

z.extractall(check)
binary = os.path.join(check, f"{name}.scripts", "dgf_infer")
os.chmod(binary, 0o755)
dynamic = subprocess.run(["readelf", "-d", binary], capture_output=True, text=True, check=True).stdout
needed = set(re.findall(r"\(NEEDED\)\s+Shared library: \[(.+?)\]", dynamic))
system = {"libz.so.1", "libstdc++.so.6", "libm.so.6", "libgcc_s.so.1", "libc.so.6", "ld-linux-x86-64.so.2",
          "libdl.so.2", "libpthread.so.0", "librt.so.1"}  # fmt: skip
bundled = {n for n in needed if re.fullmatch(r"libgomp-[0-9a-f]+\.so[.0-9]*", n)}
assert needed - system == bundled and bundled, f"NEEDED: {sorted(needed)}"  # no libcuda, no libnvinfer
runpath = re.findall(r"\((?:RUNPATH|RPATH)\)\s+Library r(?:un)?path: \[(.+?)\]", dynamic)
assert runpath == [f"$ORIGIN/../{name}.libs"], runpath
got = subprocess.run([binary, "--version"], capture_output=True, text=True, check=True).stdout
assert got.startswith(f"dgf_infer {version} (CUDA runtime {cuda}."), got
print(f"{os.path.basename(wheel)}: {len(files)} files, NEEDED {sorted(needed)}; {got.strip()}")
EOF
