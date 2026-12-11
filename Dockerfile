# DeepGeneFinder container: the Python package + the C++/CUDA/TensorRT engine (dgf_cpp, dgf_infer) in one image,
# for command-line runs (`gene-finder predict`, `dgf_infer`, `gene-finder deploy`, ...).
#
# Base is NVIDIA's TensorRT image (CUDA 12.8 + TensorRT 10.8 + nvcc + Python 3.12) so the C++ engine can
# be BUILT here and RUN in the container. The pinned torch build is cu128, matching this base.
#
# The model is NOT baked in (TensorRT engines are GPU-arch + TRT-version specific): mount the models at /models
# (the repo's models/ directory, so the default model is /models/genemodel/lean_cl1_edge.pt; where to get the model
# files: wiki/Installation.md#getting-the-models). `deploy-engine` builds, tunes and verifies the engine for the
# running GPU (`gene-finder deploy`) into /engines (a volume), so /models can be mounted read-only. Build + run REQUIRE
# an NVIDIA GPU host with the NVIDIA Container Toolkit.
#
#   docker build -t deepgenefinder .
#   docker run --rm --gpus 1 -v "$PWD/models:/models:ro" -v dgf-engines:/engines deepgenefinder deploy-engine
#   docker run --rm --gpus 1 -v "$PWD/models:/models:ro" -v "$PWD/data:/data" deepgenefinder \
#       predict /data/genome.fasta --ckpt /models/genemodel/lean_cl1_edge.pt -o /data/out

FROM nvcr.io/nvidia/tensorrt:25.01-py3

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Build tools for the C++ engine (the TRT base already has CUDA/nvcc, TensorRT, cuDNN and python3). The base's own
# CMake (3.24, first on PATH in /usr/local/bin) is older than the 3.25 gene_finder_cpp requires, so Ubuntu's CMake
# (3.28) is installed and called as /usr/bin/cmake below.
RUN apt-get update && \
    apt-get install -y --no-install-recommends git build-essential ninja-build cmake && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . .

# Python package with the gpu extra, at the lockfile's versions (requirements.txt: the versions the release was
# tested with, incl. torch 2.7.1+cu128 from the PyTorch index it names; cu128 matches the base's CUDA 12.8). onnx is
# the engine export's dependency from the `trt` extra; tensorrt itself comes with the base image (not reinstalled).
RUN python3 -m pip install --upgrade pip && \
    python3 -m pip install -r requirements.txt -e ".[gpu]" "onnx>=1.16" pybind11

# Build the C++/CUDA/TensorRT engine (pybind11 module dgf_cpp + the dgf_infer CLI). Tests are not built (no GPU
# during `docker build` to run them); `gene-finder deploy` verifies the engine against PyTorch at deploy time. The CUDA
# arch list is broad so the CUDA kernels run on common datacenter/workstation GPUs; the TensorRT engine
# itself is built per GPU by `deploy-engine`. DGF_MARCH_NATIVE=OFF: no -march=native, so the host code
# runs on any x86-64 CPU, not only on CPUs with the build machine's instruction set (e.g. AVX-512).
# DGF_BUILD_JOBS: parallel compile jobs (default: all CPU threads). Each CUDA compile job can take 1-2 GB of RAM, so
# on a machine with little memory pass e.g. --build-arg DGF_BUILD_JOBS=8.
ARG DGF_BUILD_JOBS=
RUN PYBIND11_DIR="$(python3 -c 'import pybind11; print(pybind11.get_cmake_dir())')" && \
    /usr/bin/cmake -S gene_finder_cpp -B gene_finder_cpp/build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -Dpybind11_DIR="$PYBIND11_DIR" \
        -DDGF_BUILD_PYTHON=ON -DDGF_BUILD_CLI=ON -DDGF_BUILD_TESTS=OFF \
        -DDGF_WITH_OPENMP=ON -DDGF_MARCH_NATIVE=OFF -DDGF_CUDA_ARCH="70;75;80;86;89;90" && \
    /usr/bin/cmake --build gene_finder_cpp/build -j"${DGF_BUILD_JOBS:-$(nproc)}"

# Make the built dgf_cpp module + dgf_infer CLI importable/runnable.
ENV PYTHONPATH=/app/gene_finder_cpp/build:/app \
    PATH=/app/gene_finder_cpp/build:$PATH

RUN chmod +x docker/entrypoint.sh

# Run as an unprivileged user `dgf`, not root: uid 1000 and gid 1000 by default (the usual first user on a Linux host),
# so files written to a bind mount (outputs) belong to that user and group; pass --build-arg DGF_UID=<uid> (and
# DGF_GID=<gid>, default: the uid) to match another owner. The base image's own user `ubuntu` (uid 1000) is removed
# first so that `dgf` gets the uid and its own group. Deployed engines go to $DGF_ENGINE_ROOT (/engines, a volume;
# ./models is mounted read-only).
ARG DGF_UID=1000
ARG DGF_GID=
RUN (userdel --remove ubuntu 2>/dev/null || true) && \
    groupadd --non-unique --gid "${DGF_GID:-$DGF_UID}" dgf && \
    useradd --create-home --non-unique --uid "${DGF_UID}" --gid dgf --shell /usr/sbin/nologin dgf && \
    mkdir -p /engines && chown -R dgf:dgf /home/dgf /engines
ENV HOME=/home/dgf \
    DGF_ENGINE_ROOT=/engines
USER dgf

VOLUME ["/models", "/engines"]

# Arguments choose what the container runs (docker/entrypoint.sh): `deploy-engine`, `dgf_infer ...`, `bash`, or a
# gene-finder command (`predict ...`); no arguments print the usage.
ENTRYPOINT ["/app/docker/entrypoint.sh"]
