#!/usr/bin/env bash
# Container entrypoint: run a DeepGeneFinder command.
#
# TensorRT engines are GPU-architecture + TRT-version specific, so they are NOT baked into the image. Mount the models
# at /models (the repo's models/ directory: /models/genemodel/<model>.pt with its re-ranker / threshold sidecars and
# <stem>.partial/ assets) and run `deploy-engine` once: `gene-finder deploy` builds, tunes (tile / batch / pipelines)
# and verifies (C++ vs PyTorch) the engine into $DGF_ENGINE_ROOT/<gpu-key>/<model>/ on the /engines volume, where
# later runs reuse it.
#
# Arguments choose what the container does:
#   (none)                          print this usage and the gene-finder command list
#   deploy-engine [deploy flags]    deploy the engine of $DGF_CKPT for this GPU unless one deployed from the same
#                                   checkpoint, precision and flags is there (DGF_REDEPLOY=1 forces it); print its sidecar
#   dgf_infer ... | bash | sh ...    run that program
#   anything else                   a gene-finder command: `predict /data/x.fasta --ckpt /models/genemodel/... -o /data/out`
set -euo pipefail

usage() {
  sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
  echo
  python3 -m gene_finder --help
}

if [ "$#" -eq 0 ]; then
  usage
  exit 0
fi

case "$1" in
  deploy-engine) shift ;;
  dgf_infer | bash | sh) exec "$@" ;;
  *) exec python3 -m gene_finder "$@" ;;
esac

MODEL_DIR="${DGF_MODEL_DIR:-/models/genemodel}"   # the repo's models/genemodel/ under the /models mount
CKPT="${DGF_CKPT:-$MODEL_DIR/lean_cl1_edge.pt}"
STEM="$(basename "$CKPT" .pt)"
ENGINE_ROOT="${DGF_ENGINE_ROOT:-$(dirname "$MODEL_DIR")/rt_engines}"   # deploy's --out-root (the image sets /engines)

if [ ! -f "$CKPT" ]; then
  echo "[entrypoint] ERROR: checkpoint not found at $CKPT (mount your models so that it exists, or set DGF_CKPT)." >&2
  exit 1
fi

if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null 2>&1; then
  echo "[entrypoint] ERROR: no NVIDIA GPU visible in the container: run it with --gpus 1 (NVIDIA Container Toolkit)." >&2
  exit 1
fi

for arg in "$@"; do
  case "$arg" in
    --out-root* | --device*)
      echo "[entrypoint] ERROR: set DGF_ENGINE_ROOT / DGF_DEVICE instead of passing $arg to deploy-engine." >&2
      exit 1
      ;;
  esac
done

DEVICE="${DGF_DEVICE:-0}"
KEY="$(python3 -c 'import sys; from gene_finder.inference.deploy import gpu_info; print(gpu_info(int(sys.argv[1]))["key"])' "$DEVICE")"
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
  python3 -m gene_finder deploy --ckpt "$CKPT" --out-root "$ENGINE_ROOT" --device "$DEVICE" \
    --precision "${DGF_PRECISION:-fp16}" "$@"
  echo "$WANT" > "$STAMP"
fi
echo "$SIDECAR"
