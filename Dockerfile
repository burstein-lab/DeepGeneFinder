# DeepGeneFinder container: `pip install "deepgenefinder[cuda12]"` (or `[cuda13]`, with --build-arg CUDA=13), the
# Python package with its bundled models and the C++/TensorRT engine, for command-line runs (`predict`,
# `deploy-engine`, `dgf_infer`, ...). Runs on an NVIDIA GPU (NVIDIA Container Toolkit) and on the CPU:
#   CUDA=12 (the default; tags :<version> and :latest): NVIDIA driver 525 or newer. Its PyTorch (CUDA 12.6) has no
#     Blackwell code, so `deploy-engine` fails on RTX 50 / B200.
#   CUDA=13 (tags :<version>-cuda13 and :latest-cuda13): driver 580 or newer, every GPU from Turing to Blackwell.
#
# The release workflow builds both from the release's wheels in dist/. To build one yourself, put them there first:
#   pip download --no-deps --python-version 3.12 --platform manylinux_2_28_x86_64 -d dist \
#     "deepgenefinder==0.2.4" "deepgenefinder-cpp-cu12==0.2.4"
#   docker build -t deepgenefinder .
# (CUDA 13: "deepgenefinder-cpp-cu13==0.2.4" and `docker build --build-arg CUDA=13 ...`)
#
# TensorRT engines are specific to a GPU model and TensorRT version, so the image holds none: `deploy-engine` builds,
# tunes and verifies them once into the /engines volume, and `predict` then runs on them (without them it runs on
# PyTorch and says why). The two images use the same TensorRT version and can share the volume:
#   docker run --rm --gpus 1 -v dgf-engines:/engines ghcr.io/burstein-lab/deepgenefinder deploy-engine
#   docker run --rm --gpus 1 -v dgf-engines:/engines -v "$PWD/data:/data" ghcr.io/burstein-lab/deepgenefinder \
#       predict /data/genome.fasta -o /data/out

# CUDA and TensorRT come from pip (the engine has the CUDA runtime built in), so the base needs no CUDA: the NVIDIA
# Container Toolkit adds the driver and nvidia-smi. (An nvidia/cuda:12.8 base would refuse drivers older than 570.)
FROM python:3.12-slim-bookworm
LABEL org.opencontainers.image.source="https://github.com/burstein-lab/DeepGeneFinder"

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

# PyTorch: with CUDA 12 its CUDA 12.6 build (the same driver range, 525+, as the engine), installed first so that pip
# keeps it (PyPI's PyTorch is built for CUDA 13, which CUDA=13 uses)
ARG CUDA=12
COPY dist/ /tmp/dist/
RUN case "$CUDA" in \
      12) pip install torch --index-url https://download.pytorch.org/whl/cu126 ;; \
      13) ;; \
      *) echo "CUDA must be 12 or 13, not '$CUDA'" >&2; exit 1 ;; \
    esac && \
    pip install "$(ls /tmp/dist/deepgenefinder-*.whl)[cuda$CUDA]" /tmp/dist/deepgenefinder_cpp_cu$CUDA-*.whl && \
    rm -rf /tmp/dist

COPY docker/entrypoint.sh /usr/local/bin/dgf-entrypoint

# Run as an unprivileged user `dgf`, not root: uid 1000 and gid 1000 by default (the usual first user on a Linux host),
# so files written to a bind mount (outputs) belong to that user and group; pass --build-arg DGF_UID=<uid> (and
# DGF_GID=<gid>, default: the uid) to match another owner. Deployed engines go to $DGF_ENGINE_ROOT (/engines, a
# volume).
ARG DGF_UID=1000
ARG DGF_GID=
RUN groupadd --non-unique --gid "${DGF_GID:-$DGF_UID}" dgf && \
    useradd --create-home --non-unique --uid "${DGF_UID}" --gid dgf --shell /usr/sbin/nologin dgf && \
    mkdir -p /engines && chown -R dgf:dgf /home/dgf /engines
ENV HOME=/home/dgf \
    DGF_ENGINE_ROOT=/engines
USER dgf
WORKDIR /home/dgf

VOLUME ["/engines"]

# Arguments choose what the container runs (docker/entrypoint.sh): `deploy-engine`, `dgf_infer ...`, `bash`, or a
# gene-finder command (`predict ...`); no arguments print the usage.
ENTRYPOINT ["/usr/local/bin/dgf-entrypoint"]
