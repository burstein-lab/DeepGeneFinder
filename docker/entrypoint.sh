#!/usr/bin/env bash
# Container entrypoint: run a DeepGeneFinder command.
#
# TensorRT engines are specific to a GPU model and TensorRT version, so the image holds none: `deploy-engine` builds,
# tunes (tile / batch / pipelines) and verifies (C++ vs PyTorch) them once into $DGF_ENGINE_ROOT/<gpu-key>/<model>/ on
# the /engines volume, where `predict` finds them.
#
# Arguments choose what the container does:
#   (none)                          print this usage and the gene-finder command list
#   deploy-engine [deploy flags]    deploy the engine of $DGF_MODEL (a shipped model, default lean_cl1_edge) or of
#                                   $DGF_CKPT (a mounted checkpoint) for GPU $DGF_DEVICE (default: the first GPU
#                                   CUDA_VISIBLE_DEVICES lists, else 0), unless one deployed from the same checkpoint,
#                                   precision and flags is there (DGF_REDEPLOY=1 forces it); print its sidecar
#   dgf_infer ... | bash | sh ...    run that program
#   anything else                   a gene-finder command: `predict /data/x.fasta -o /data/out`
set -euo pipefail

usage() {
  sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
  echo
  gene-finder --help
}

if [ "$#" -eq 0 ]; then
  usage
  exit 0
fi

case "$1" in
  deploy-engine) shift ;;
  dgf_infer | bash | sh) exec "$@" ;;
  *) exec gene-finder "$@" ;;
esac

if [ -n "${DGF_CKPT:-}" ]; then
  CKPT="$DGF_CKPT"
else
  CKPT="$(python3 -c '
import sys
from gene_finder.utils.default_paths import model_ckpt
try:
    print(model_ckpt(sys.argv[1]))
except (ValueError, FileNotFoundError) as e:
    sys.exit(f"[entrypoint] ERROR: DGF_MODEL: {e}")' "${DGF_MODEL:-lean_cl1_edge}")"
fi
STEM="$(basename "$CKPT" .pt)"
ENGINE_ROOT="${DGF_ENGINE_ROOT:-/engines}"

if [ ! -f "$CKPT" ]; then
  echo "[entrypoint] ERROR: checkpoint not found at $CKPT (mount it so that it exists, or unset DGF_CKPT)." >&2
  exit 1
fi

if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null 2>&1; then
  echo "[entrypoint] ERROR: no NVIDIA GPU visible in the container: run it with --gpus 1 (NVIDIA Container Toolkit)." >&2
  exit 1
fi

for arg in "$@"; do
  case "$arg" in
    -o | -o* | --output-dir* | --out-root* | --device* | --ckpt* | --model*)
      echo "[entrypoint] ERROR: set DGF_ENGINE_ROOT / DGF_DEVICE / DGF_CKPT / DGF_MODEL instead of passing $arg to deploy-engine." >&2
      exit 1
      ;;
  esac
done

if [ -n "${DGF_DEVICE:-}" ]; then
  export CUDA_VISIBLE_DEVICES="$DGF_DEVICE"
fi
KEY="$(python3 -c 'from gene_finder.inference.deploy import gpu_info; print(gpu_info(0)["key"])')"
DEPLOY_DIR="$ENGINE_ROOT/$KEY/$STEM"
SIDECAR="$DEPLOY_DIR/$STEM.singlepass.json"
# What the engine was deployed from and with: the checkpoint's sha256 (a retrained model keeps its name), the precision
# and the extra deploy arguments. A run that asks for anything else deploys again.
STAMP="$DEPLOY_DIR/.deploy.stamp"
WANT="$(sha256sum "$CKPT" | cut -d' ' -f1) precision=${DGF_PRECISION:-fp16} args=$*"
if [ -f "$SIDECAR" ] && [ "$(cat "$STAMP" 2>/dev/null)" = "$WANT" ] && [ -z "${DGF_REDEPLOY:-}" ]; then
  echo "[entrypoint] Engine already deployed: $SIDECAR"
else
  echo "[entrypoint] Deploying the TensorRT engine for this GPU -> $SIDECAR"
  gene-finder deploy --ckpt "$CKPT" -o "$ENGINE_ROOT" --precision "${DGF_PRECISION:-fp16}" "$@"
  echo "$WANT" > "$STAMP"
fi
echo "$SIDECAR"
