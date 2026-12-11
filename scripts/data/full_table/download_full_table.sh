#!/usr/bin/env bash
# Download the full-table (NCBI table 4 / 25) genomes listed in full_table_genomes.tsv (FASTA + GFF3, NCBI Datasets
# v2 API) into <outdir>/<split>/t<table>/<accession>.{fna,gff} - the layout build-halo-cache reads with
# `--train-dir <outdir>/train/t4,<outdir>/train/t25 --fasta-ext .fna`.
#
# usage: download_full_table.sh <outdir> [train|test|all]   (default: all)
#
# Each genome is checked to carry only its listed transl_table (otherwise it is removed) and its md5s are compared
# with the manifest (a mismatch - e.g. a later NCBI re-annotation - is reported, the file is kept). Already
# downloaded genomes with matching md5s are skipped. A genome that fails (download, archive without a FASTA/GFF,
# wrong transl_table) is reported and skipped; the run continues, lists the failures at the end and exits 1 if
# there were any. Needs curl + unzip. FULL_TABLE_MANIFEST / FULL_TABLE_RETRY_SLEEP override the manifest path and
# the pause between the 4 download attempts (default 3 s; used by the tests).
set -euo pipefail
usage() { sed -n '2,13s/^# \{0,1\}//p' "${BASH_SOURCE[0]}"; }
case "${1:-}" in
  -h|--help) usage; exit 0 ;;
  -*) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
esac
OUT="${1:?usage: download_full_table.sh <outdir> [train|test|all]}"
WANT="${2:-all}"
case "$WANT" in
  train|test|all) ;;
  *) echo "unknown split: $WANT (train, test or all)" >&2; exit 2 ;;
esac
MANIFEST="${FULL_TABLE_MANIFEST:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/full_table_genomes.tsv}"
RETRY_SLEEP="${FULL_TABLE_RETRY_SLEEP:-3}"
API="https://api.ncbi.nlm.nih.gov/datasets/v2"

# fetch <accession> <dir>: 0 with <dir>/<acc>.{fna,gff} in place (non-empty), else 1 with neither left behind.
# Every step is checked explicitly: it runs as `if ! fetch`, where `set -e` is suspended.
fetch() {
  local acc="$1" dir="$2" tmp url ok=0 fna="" gff=""
  tmp="$(mktemp -d)"
  url="$API/genome/accession/$acc/download?include_annotation_type=GENOME_FASTA&include_annotation_type=GENOME_GFF&filename=$acc.zip"
  for _ in 1 2 3 4; do
    if curl -sS -L --fail "$url" -o "$tmp/$acc.zip" && unzip -tq "$tmp/$acc.zip" >/dev/null 2>&1; then
      ok=1
      break
    fi
    sleep "$RETRY_SLEEP"
  done
  if [[ $ok -eq 1 ]] && unzip -o -q "$tmp/$acc.zip" -d "$tmp/x"; then
    fna="$(find "$tmp/x" -name '*.fna' -size +0 | sort | head -1 || true)"
    gff="$(find "$tmp/x" -name '*.gff' -size +0 | sort | head -1 || true)"
  fi
  if [[ -n "$fna" && -n "$gff" ]] && cp "$fna" "$dir/$acc.fna" && cp "$gff" "$dir/$acc.gff" \
      && [[ -s "$dir/$acc.fna" && -s "$dir/$acc.gff" ]]; then
    rm -rf "$tmp"
    return 0
  fi
  rm -rf "$tmp"
  rm -f "$dir/$acc.fna" "$dir/$acc.gff"
  return 1
}

md5() { md5sum < "$1" | cut -c1-32; }

n_ok=0; n_fail=0; n_mismatch=0; failed=()
# `|| [ -n "$acc" ]` also reads a last line without a trailing newline
while IFS=$'\t' read -r acc table split _src _ncds _tt fna_md5 gff_md5 || [ -n "${acc:-}" ]; do
  [[ -z "$acc" || "$acc" == \#* ]] && continue
  [[ "$WANT" != all && "$WANT" != "$split" ]] && continue
  dir="$OUT/$split/t$table"; mkdir -p "$dir"
  if [[ -s "$dir/$acc.fna" && -s "$dir/$acc.gff" && "$(md5 "$dir/$acc.fna")" == "$fna_md5" \
        && "$(md5 "$dir/$acc.gff")" == "$gff_md5" ]]; then
    n_ok=$((n_ok + 1)); continue
  fi
  if ! fetch "$acc" "$dir" 2>/dev/null; then
    echo "$acc FAIL (download)"; n_fail=$((n_fail + 1)); failed+=("$acc"); continue
  fi
  tabs="$( { grep -o 'transl_table=[0-9]*' "$dir/$acc.gff" || true; } | sort -u | tr '\n' ',')"
  if [[ "$tabs" != "transl_table=$table," ]]; then
    echo "$acc FAIL (transl_table $tabs, expected $table) -> removed"; rm -f "$dir/$acc.fna" "$dir/$acc.gff"
    n_fail=$((n_fail + 1)); failed+=("$acc"); continue
  fi
  if [[ "$(md5 "$dir/$acc.fna")" != "$fna_md5" || "$(md5 "$dir/$acc.gff")" != "$gff_md5" ]]; then
    echo "$acc WARN md5 differs from the manifest (NCBI update?)"; n_mismatch=$((n_mismatch + 1))
  fi
  n_ok=$((n_ok + 1))
done < "$MANIFEST"
echo "done: $n_ok genomes in $OUT ($n_mismatch md5 mismatches, $n_fail failures)"
if [[ $n_fail -gt 0 ]]; then
  echo "failed: ${failed[*]}"
  exit 1
fi
