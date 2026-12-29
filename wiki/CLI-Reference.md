# CLI reference

```bash
python -m gene_finder <command> [args...]
# or
gene-finder <command> [args...]
gene-finder --version
```

Flags are hyphenated (`--n-genomes`). Progress and warnings go to stderr, result tables to stdout.

What a command learns on one page carries to the next:

- **`-o` is where the output goes.** Its long name says what it takes: `--output-dir` for a directory
  (`predict`, `deploy`, `tune-partial`), `--output` for one file or a base path (`regression`,
  `benchmark-altcode`, `train-two-phase`, `taxonomy`, `export-tensorrt`). The commands that write beside their
  input, or print, have neither.
- **A model is `--model NAME` or `--ckpt PATH`**, never both: a shipped model by name, or any checkpoint.
- **A default that is on is turned off by `--no-...`** (`--partial-genes` / `--no-partial-genes`), and `--help`
  says which way it starts.
- **`--help` is what a run usually sets; `--help-all` is everything.** `predict` keeps its ablation options out of
  the first and lists them in the second. They work the same either way.
- **The spellings 0.3.0 replaced are gone, and say so.** `--out`, `--out-root`, `--out-dir`, `--output-path`, `--no-gbm`,
  `--no-auto-gbm`, `--gbm-model`, `--auto-gbm-min-len`, `--n-gbm`, `--calib-n`, `--batch` and `train-two-phase
  --report` fail with the option that replaced them, rather than "unrecognized arguments".

## Command index

| command | purpose |
|---|---|
| [`predict`](#predict) | genes from a FASTA file or directory (on the C++ engine when deployed, else PyTorch) |
| [`identify-table`](#identify-table) | NCBI translation table (4 / 11 / 15 / 25) of a genome; no model needed |
| [`check-gpu`](#check-gpu) | GPU, CUDA, CuPy and TensorRT status |
| [`deploy`](#deploy) | build, tune and verify the TensorRT engines for this GPU |
| [`export-tensorrt`](#export-tensorrt) | export one engine without tuning (the step deploy runs) |
| [`dgf_infer`](#c-cli) | the C++ engine CLI |
| [`benchmark-genome`](#benchmark-genome) | table-11 exact-match F1 on the development genomes |
| [`benchmark-altcode`](#benchmark-altcode) | table-4 / 25 exact-match F1 |
| [`regression`](#regression) | accuracy / identity / runtime checks against committed baselines |
| [`build-halo-cache` / `merge-halo-cache` / `train-two-phase`](#build-halo-cache--merge-halo-cache--train-two-phase) | training caches and the trainer |
| [`tune-reranker`](#tune-reranker) | re-ranker + length thresholds for a checkpoint |
| [`tune-partial`](#tune-partial) | partial-gene assets for a checkpoint |
| [`taxonomy`](#data-utilities) | NCBI taxonomy cache from FASTA headers |

## Annotate genomes

### predict

Run inference on a FASTA file or a directory of FASTA files: on the C++ engine when one is deployed for the GPU and
model, else on the Python/PyTorch backend (`--backend`; the run's first line names it and, on Python, why not the
engine: [C++ engine](Cpp-Engine.md#from-gene-finder-predict)). The same options write the same files either way.

```bash
gene-finder predict <fasta> [--model NAME] [options]
```

| Flag | Default | Description |
|------|---------|-------------|
| `--model NAME` (`ckpt_path`) | `lean_cl1_edge` | A shipped model by name: the default or a speed preset (`c048`, `c032`, `c016w24`, `c008w24`, `c008w12`, `c004w16`, fastest last; also as `lean_cl1_edge_fast_<preset>`). See the [model card](Model-Card.md#choosing-a-model) |
| `--ckpt` (`ckpt_path`) | the default model | Any PyTorch checkpoint (`.pt`; or `ckpt_path` in the `-c` JSON) instead of `--model`. Untrusted files: [FAQ](FAQ.md#is-it-safe-to-load-a-model-from-someone-else) |
| `-o, --output-dir` | `predictions` | Output directory |
| `--run-summary` | off | Also write `run_summary.json` / `run_summary.tsv`: one row per input file (contigs, bp, genes, partial genes, genetic code, seconds) and the run's totals ([Output formats](Output-Formats.md#run-summary---run-summary)) |
| `--per-genome` | off (one set of files for all inputs) | Each input FASTA's results in `<output-dir>/<file name without extension>/`: the files a run on that file alone writes (predictions, `inference_config.json`, `report.html` with `--report`); the model loads once |
| `-c, --config` | - | JSON of `InferenceConfig` overrides (keys = dataclass fields). The `inference_config.json` a run writes can be passed back as is (`"threshold": null` = unset); a `--threshold` on the command line over it selects the scalar regime |
| `--device` (`device`) | auto (`cuda` when available, else `cpu`) | e.g. `cuda:0` or `cpu`; GPUs are numbered as `nvidia-smi` does (`CUDA_DEVICE_ORDER=PCI_BUS_ID` unless set) |
| `--backend` | `auto` | `auto`: the C++ engine when it is installed (`[cuda13]` / `[cuda12]` extra) and deployed for this GPU, TensorRT and model (`gene-finder deploy`), else Python on the GPU, else the CPU. `cpp` / `python` force one (`cpp` exits with the reason when the engine cannot run). The PyTorch-only options (`--precision`, `--batch-size`, `--no-tensor-cores`) and `--reranker-model`, `--reranker all`, `--reranker-min-len` select Python when set to other than their defaults |
| `--out-format` | `gff3` | `gff3`, `parquet` (needs the `[parquet]` extra: pyarrow), `csv`, `tsv`, `bed`, `faa` (proteins), `ffn` (CDS nucleotides), a comma-separated list, or `all` (one scoring pass for every file; includes Parquet) |
| `--faa` | off | Also write `predictions.faa` (protein FASTA) next to the chosen format; record ids: [Output formats](Output-Formats.md#protein-and-cds-fasta-faa-ffn) |
| `--ffn` | off | Also write `predictions.ffn` (nucleotide CDS FASTA) |
| `--coords` | `closed` | CSV/TSV/Parquet coordinates: `closed` (1-based inclusive) or `half-open` (0-based). GFF3 is always 1-based, BED always 0-based |
| `--threshold F` (`threshold`) | length-bin thresholds (0.5 when the length bins are off) | One scalar score threshold instead of the per-length-bin thresholds (`<ckpt>.thresholds.json`); switches the length gate off, so it changes the call set. Error together with `--length-threshold` |
| `--report` | off | Also write `report.html`, summary plots of the run |
| `--export-graphs` | off | Also write `report.html` and save each of its figures as a PNG under `figures/` (needs the `[export]` extra) |
| `--precision` (`precision`) | `fp16` | Autocast precision: `fp32` / `fp16` / `bf16` |
| `--batch-size` (`batch_size`) | 2048 | ORFs per scoring sub-batch |
| `--orf-min` / `--orf-max` (`orf_valid_length`) | 90 / 100000 | ORF length window (bp). Giving one keeps the other's default |
| `--genetic-code` (`genetic_code`) | `contig` | `contig` runs the codon-table classifier on the file (long-ORF tree + TGA read-through test, see [identify-table](#identify-table)) and gives [a contig its own table](Genetic-Codes.md#one-table-per-contig) (4, 15 or 11) where its evidence is strong; `file` keeps the file's table for every contig (`auto`, its name before 0.3.0, still works); `11` / `4` / `15` / `25` pins the table |
| `--two-table-scoring` (`two_table_scoring`) | off | Score the contigs whose table is unclear under tables 11 and 4 and keep the better one ([Genetic codes](Genetic-Codes.md#short-recoded-contigs---two-table-scoring)) |
| `--partial-genes` / `--no-partial-genes` (`partial_genes`) | on | Also call genes cut by a contig end (5'-open, 3'-open, both open) with the model's `<ckpt stem>.partial/` assets; adds a `partial` column and GFF3 `partial=XY`. Without the option they are off, with a warning, for a model without assets or settings the assets do not support; with `--partial-genes` that is an error. `InferenceConfig` in Python: off by default. See [Metagenomes and partial genes](Partial-Genes.md) |
| `--partial-genes-bundle` (`partial_genes_bundle`) | `<ckpt stem>.partial/` | Assets for `--partial-genes`: a `v3_bundle.json` or its directory |
| `--progress {fudge,normal,blank}` | `fudge` | Progress display: `fudge` = Fudge, the DeepGeneFinder dog, walks along the bar; `normal` = the bar alone; `blank` = no bar (the start and end lines only). Not on a terminal (a log file, a pipe, a cluster job) it is `blank` |
| `-q` / `--quiet` | off | Print only warnings and errors: no progress, no summary |
| `-v` / `--verbose` | off | Also print the detailed log (each file, each stage, each output) |
| **Re-ranker** | | |
| `--reranker {auto,all,off}` (`gbm_reranker_enabled` / `auto_gbm`) | `auto` | Where the coding-potential re-ranker runs: `auto` on contigs at least `--reranker-min-len` bp, `all` on every contig, `off` nowhere (= `dgf_infer --no-gbm`; for small-protein discovery or the no-re-ranker numbers - not a metagenome mode, see [Partial genes](Partial-Genes.md)). It needs a `<ckpt>.reranker.bin` sidecar |
| `--reranker-model PATH` (`gbm_reranker_path`) | `<ckpt>.reranker.bin` | Explicit re-ranker file, a `.reranker.bin` |
| `--reranker-min-len BP` (`auto_gbm_min_len`) | 100000 | Contig length from which `--reranker auto` re-ranks; it should match the value the GBM bins were tuned with (`gbm_tuning` in the thresholds file; a mismatch is warned about) |

Accepted inputs: [Quick start](Quick-Start.md#input-requirements).

**The expert options** (`gene-finder predict --help-all`) change how candidates compete, so a run that moves them is an
ablation rather than the published pipeline. Each is an option and a key of the `-c` config:

| option (key) | default | what it does |
|---|---|---|
| `--wis` / `--no-wis` (`wis_enabled`) | on | Genome-wide weighted interval scheduling of overlapping calls |
| `--overlap-budget BP` (`wis_overlap_budget`) | 60 | bp of overlap allowed between two kept calls |
| `--wis-weight FN` (`wis_weight_fn`) | `score_x_length` | WIS weight function (`score_x_length`, `score`, `length`) |
| `--wis-per-strand` (`wis_cross_strand: false`) | cross-strand | Compete within each strand (lower F1) |
| `--keep-argmax-with-wis` / `--no-keep-argmax-with-wis` (`keep_argmax_with_wis`) | on | Per-stop argmax before WIS (argmax -> [re-rank] -> WIS -> length threshold); off lets WIS see every start of a stop, and is ignored when a re-ranker is loaded (it needs one row per stop) |
| `--length-threshold` / `--no-length-threshold` (`length_threshold_enabled`) | on | Per-length-bin score thresholds, bins from `<ckpt>.thresholds.json` |
| `--length-bins JSON` (`length_threshold_bins`) | the tuned bins | Override the bins, e.g. `'[[150, 0.80], [300, 0.60], [null, 0.20]]'` (last `max_length` = `null`). Bins that do not increase, or a `null` that is not last, are a one-line error before any scoring |
| `--top-k-per-stop-frame K` (`top_k_per_stop_frame`) | 0 (off) | Keep only the K longest ORFs per (seq, strand, frame, biological stop) before scoring |
| `--no-tensor-cores` (`use_tensor_cores: false`) | on | Turn TF32 tensor-core matmuls off on the GPU |

`dgf_infer` takes the same flags for these except `--no-tensor-cores`, and `--no-gbm` for `--reranker off`; its scalar threshold, `-t F`, implies `--no-length-threshold` and is an error together with `--length-threshold`.

#### Settings file (`-c`) and `InferenceConfig`

`gene_finder/inference/inference_config.py`. `gene-finder predict` builds one from three layers: dataclass
defaults < `--config file.json` (keys = field names, flat or under `"inference_config"`) < explicit CLI flags. The
length bins then come from `<ckpt>.thresholds.json` unless `--length-bins`, a JSON that sets
`length_threshold_bins`, or `--threshold` is given.

Example `--config` JSON:

```json
{
  "precision": "fp16",
  "genetic_code": "contig",
  "orf_valid_length": [90, 100000],
  "wis_overlap_budget": 60,
  "partial_genes": true
}
```

Columns, ids and coordinate conventions of every output format: [Output formats](Output-Formats.md).

### identify-table

Predict the NCBI translation table of a FASTA file: 11 (standard bacterial), 4 (Mycoplasma / Spiroplasma;
TGA = Trp) or 25 (Candidate SR1 / Gracilibacteria; TGA = Gly). No model needed. `predict` and
`dgf_infer` run the same classifier; by default they then give a contig with strong evidence
[its own table](Genetic-Codes.md#one-table-per-contig), which is also how a phage gets table 15 (TAG = Gln).

```bash
gene-finder identify-table <fasta> [--long-threshold 300] [--json]
```

| Flag | Default | Description |
|------|---------|-------------|
| `--long-threshold` | 300 | Codon-length cutoff for "long" ORFs used by the decision rule (>= 1; an unreadable FASTA is a usage error) |
| `--json` | off | Emit machine-readable JSON instead of human-readable text |

Two stages: a long-ORF decision tree, then, when it picks 4 / 25, a TGA read-through test. Accuracy and when to pin
a table: [Genetic codes](Genetic-Codes.md).

### check-gpu

Checks the Python backend's GPU: PyTorch, CUDA, CuPy (the `[gpu]` extra) and TensorRT. Exits 0 when PyTorch sees a GPU
and CuPy works, else 1. The C++ engine's status is the `Backend:` line `predict` prints.

```bash
gene-finder check-gpu
```

## Run at scale (C++ engine)

### deploy

Build, tune and verify the TensorRT engines of a checkpoint **for this GPU** (once per GPU model, TensorRT version
and checkpoint); needs the `[cuda13]` or `[cuda12]` extra (a source build: `trt`) and `<ckpt>.thresholds.json`.
What it does, step by step: [C++ engine](Cpp-Engine.md#deploying-a-model-on-a-gpu-gene-finder-deploy).

```bash
gene-finder deploy --genomes my_genomes/          # the default model; --model c032 for a preset
gene-finder predict my_genomes/ -o annotations/   # now on the engine
```

| Flag | Default | Description |
|------|---------|-------------|
| `--model NAME` | `lean_cl1_edge` | a shipped model by name, as for `predict` |
| `--ckpt` | the default model | any single-pass GeneModel checkpoint instead of `--model` |
| `-o`, `--output-dir` | `$DGF_ENGINE_ROOT`, else `outputs/rt_engines` in a clone, else `~/.local/share/deepgenefinder/engines` | install root |
| `--genomes` | `$DGF_EVAL_DIR` when it holds genomes, else a synthetic random-sequence set | directory of genome FASTAs (`.fasta`, `.fa`, `.fna`, `.fas`, `.fsa`, optionally `.gz`) used for timing; `--validate` needs real genomes with a `{name}.gff` each and refuses the synthetic set |
| `--n-calib` | 12 | genomes (size-stratified) used for timing |
| `--tiles` | `32768,65536,131072,262144` | encoder tile sweep |
| `--batches` | `2048,4096,8192` | fusion batch sweep |
| `--max-pipelines` / `--min-gain` | 8 / 0.02 | pipeline sweep cap; stop adding pipelines below this gain |
| `--reps` | 3 | timing repetitions |
| `--precision` | `fp16` | `fp16` / `bf16` / `fp32` |
| `--timing-iterations` | 1 | how many times TensorRT times each candidate kernel while building; 8 gives steadier, often faster engines at a longer deploy (outputs unchanged) |
| `--device` | the first GPU `CUDA_VISIBLE_DEVICES` lists, else 0 | which GPU to build for: `cuda:0` or a bare index, numbered as `nvidia-smi` numbers them |
| `--dgf-infer` | `$DGF_INFER`, the installed `dgf_infer`, else a source build's | binary used for timing |
| `--validate` | off | genome F1 benchmark through the deployed engine (`benchmark-genome --cpp-sidecar`) |
| `--keep-candidates` | off | keep every built engine (default: the winner) |
| `--partial-assets DIR` | `<ckpt stem>.partial/` when present | partial-gene assets to deploy; `none` skips them |
| `--no-partial-overhead` | off | skip timing the tuned config with `--partial-genes` (sidecar `tuned.partial_genes_overhead`) |

Per-GPU advice: [C++ engine](Cpp-Engine.md#running-fast-on-any-gpu).

### export-tensorrt

The ONNX + TensorRT exporter that `deploy` runs. Prefer `deploy`, which also tunes, verifies and installs the
engines; `gene-finder export-tensorrt --help` lists the flags. Use fp16 (the default).

## C++ CLI

The block below is `dgf_infer --help` (`dgf_infer --version` prints `dgf_infer 0.2.4 (CUDA runtime ...)`). More in
[C++ engine](Cpp-Engine.md).

```text
Usage: dgf_infer [OPTIONS] <fasta_file> <model_engine> <output_file>
       dgf_infer [OPTIONS] --manifest <jobs.tsv> <model_engine>
       dgf_infer [OPTIONS] --serve <model_engine>

DeepGeneFinder C++/CUDA Inference Engine

Single-genome positional arguments:
  fasta_file      Input FASTA file (plain or gzip-compressed)
  model_engine    Engine sidecar <stem>.singlepass.json (gene-finder deploy)
  output_file     Output predictions file

Multi-genome streaming (--manifest):
  Pass a TSV file with one '<fasta>\t<output>' per line. The CLI
  loads the model once, scores genomes sequentially on the GPU, and
  overlaps each genome's CPU post-processing with GPU scoring of
  the next genome via a background worker thread.

Persistent server (--serve):
  Loads the engines once, then reads one '<fasta>\t<output>' job per
  stdin line and prints 'DONE\t<output>\t<genes>\t<ms>' or
  'ERROR\t<output>\t<message>' per job on stdout; EOF exits.

Options:
  -h, --help              Show this help message
      --version           Print the engine version and exit
  -t, --threshold F       Scalar score threshold (default: from the sidecar,
                          else 0.5); implies --no-length-threshold unless
                          --length-threshold is given (then an error)
  -m, --min-orf N         Minimum ORF length (default: 90)
  -M, --max-orf N         Maximum ORF length (default: 100000)
  -d, --device N          CUDA device ID (default: 0)
  -f, --format FMT        Output format: csv, tsv, gff3, bed, parquet, faa,
                          ffn (default: auto, from the extension; parquet
                          needs a -DDGF_WITH_PARQUET=ON build). A list, e.g.
                          gff3,tsv: the output in the first, the others next
                          to it as <output-without-extension>.<fmt>
      --faa               Also write the predicted proteins as
                          <output-without-extension>.faa
      --ffn               Also write the predicted CDS nucleotides as
                          <output-without-extension>.ffn
      --coords CONV       CSV/TSV/Parquet coordinates: closed (1-based, default) | half-open (0-based)
  -a, --all-orfs          Keep candidates below the scalar -t gate (per-stop
                          argmax, WIS and length thresholds still apply)
  -K, --top-k-per-stop-frame N  Pre-scoring: keep K longest ORFs
                          per (seq, strand, frame, bio_stop) group
                          (default: 0 = off)
      --wis               Enable genome-wide WIS overlap resolver (default)
      --no-wis            Disable WIS
      --overlap-budget N  WIS overlap budget in bp (default: 60)
      --wis-weight FN     WIS weight: score_x_length | score | length
                          (default: score_x_length)
      --wis-per-strand    Per-strand WIS (default: cross-strand)
      --no-keep-argmax-with-wis  WIS over every candidate start (default:
                          per-stop argmax, then WIS; --keep-argmax-with-wis
                          is accepted and is the default; needs --no-gbm:
                          the re-ranker requires the argmax)
      --no-gbm            Turn the coding re-ranker off on every contig
                          (default: it runs on contigs >= 100 kb; = Python
                          predict --reranker off); uses the base length
                          thresholds
      --length-threshold  Enable length-conditional thresholds (default)
      --no-length-threshold  Disable length-conditional thresholds
      --length-bins JSON  Override bins (default: the sidecar's)
      --manifest FILE     Multi-genome manifest TSV (<fasta> <output>;
                          one genome at a time per pipeline)
      --pipelines N|auto  GPU pipelines per device: genomes run in parallel,
                          a large FASTA's contigs are split across them
                          (auto: tuned record in the sidecar + free VRAM)
      --devices LIST      CUDA devices to use, e.g. 0,1 (default: -d)
      --serve             Keep engines loaded; read '<fasta> <output>' jobs
                          from stdin, print DONE/ERROR per job (EOF exits)
      --shard-contigs M   auto|on|off: split one genome's contigs over the
                          pipelines (auto: when genomes < pipelines)
      --genetic-code C    contig (default): one NCBI table per file, and its own for
                          a contig with strong evidence; file (or 0): one per
                          file; 4, 11, 15 or 25: that table
      --two-table-scoring Score the contigs whose table is unclear under tables 11
                          and 4, keep the better (with --genetic-code contig)
      --stats             Print a line per genome once its files are written:
                          STATS, then tab-separated fasta=, output=, contigs=,
                          bp=, genetic_code=, genes=, partial_genes=, ms=
                          (--genetic-code contig: and contig_tables=, the contigs
                          per table)
                          (also with -q)
  -q, --quiet             Suppress progress output
  -v, --verbose           Verbose output

Partial genes (on by default):
      --no-partial-genes  Complete genes only, without the 'partial' column
      --partial-genes     Also call genes cut by a contig edge: 5'-open,
                          3'-open and both-open. GFF3 marks them
                          partial=XY (Prodigal convention) + start_type=Edge
                          when the 5' end is open; CSV/TSV/BED/Parquet gain a
                          'partial' column; .faa/.ffn headers gain partial=XY.
                          Needs the model the assets were fitted to (<stem>.partial/),
                          length thresholds, WIS and -m at their defaults, no
                          smaller -M, the per-stop argmax, no --all-orfs /
                          --top-k-per-stop-frame.
                          Without the option, partial genes are off, with a
                          warning, where these do not hold; with it that is an
                          error.
      --partial-assets DIR  Partial-gene assets (v3_bundle.json + v3_hexamer.bin).
                          Default: the dir recorded in the sidecar by
                          'gene-finder deploy', else <engine-stem>.partial/

Developer options (partial genes; not needed for normal use):
      --partial-param K=V   Override a bundle parameter (tp5, s5, dc, tp3, use_p3,
                          s53, t53, lock_min_len); repeatable. Changes the calls.
      --partial-dump FILE   Parity dump vs the Python reference (JSON Lines,
                          .gz = gzip; one input FASTA only)
      --partial-dump-level N  Dump detail 0|1|2 (default 2: + feature rows)
      --partial-backend B   auto (default) | cpu | cuda: where the GBM scoring
                          (auto: CUDA for >= 4096 rows, else CPU) and the 3'-open
                          scan (auto: CUDA) run. Identical output.

Examples (<stem>.singlepass.json: the engine sidecar 'gene-finder deploy'
writes):
  dgf_infer genome.fasta <stem>.singlepass.json out.gff3
  dgf_infer --faa genome.fasta <stem>.singlepass.json out.tsv
  dgf_infer --manifest genomes.tsv <stem>.singlepass.json
  dgf_infer --pipelines auto contigs.fa <stem>.singlepass.json out.gff3
  dgf_infer --no-partial-genes contigs.fa <stem>.singlepass.json out.gff3
  dgf_infer --serve <stem>.singlepass.json < jobs.tsv
```

Notes:

- `DGF_*` environment knobs (diagnostics and A/B switches; none is needed for normal use) are listed in
  `gene_finder_cpp/include/dgf/env.hpp`.
- `pip install "deepgenefinder[cuda13]"` (or `[cuda12]`) puts `dgf_infer` on `PATH`; a source build leaves it at
  `gene_finder_cpp/build/dgf_infer`.

## Benchmark and audit

### benchmark-genome

Genome-level exact-match F1 (keep-best-per-stop + WIS + tuned length thresholds) on a genome set (default: the 98
development genomes), each call matched only against its own contig's genes. `--ckpt <pt>` scores through the
Python pipeline; `--cpp-sidecar <sidecar>` runs the same protocol through a C++ engine. Both run without the GBM
re-ranker (`dgf_infer --no-gbm`) unless `--rerank` is given; with it, both give the shipped values of the
[Model card](Model-Card.md#results-of-the-default-model-lean_cl1_edge).

```bash
gene-finder benchmark-genome --ckpt models/genemodel/lean_cl1_edge.pt --load-thresholds models/genemodel/lean_cl1_edge.thresholds.json
E=$(ls outputs/rt_engines/*/lean_cl1_edge/lean_cl1_edge.singlepass.json)
gene-finder benchmark-genome --cpp-sidecar "$E" --rerank
```

| Flag | Default | Description |
|------|---------|-------------|
| `--ckpt` | - | checkpoint (required unless `--cpp-sidecar`) |
| `--eval-dir` | `$DGF_EVAL_DIR` | genomes to score (`{name}.fasta` + `{name}.gff`) |
| `--tune-dir` | `$DGF_TUNE_DIR` | threshold-tuning genomes (last `--n-tune` of the dir) |
| `--n-eval` / `--n-tune` | 98 / 32 | genome counts |
| `--overlap-budget` | 60 | WIS budget (bp) |
| `--precision` / `--device` | `fp16` / `cuda` | |
| `--save-thresholds PATH` | - | write the tuned bins (+ `len_edges`, macro F1) as a thresholds JSON |
| `--load-thresholds PATH` | - | evaluate at a saved thresholds JSON instead of re-tuning (the no-re-ranker operating point; add `--rerank` for the production F1) |
| `--cpp-sidecar PATH` | - | evaluate a C++ engine (`<x>.singlepass.json`; thresholds from this engine sidecar) |
| `--dgf-infer PATH` | `$DGF_INFER`, the installed `dgf_infer`, else a source build's | binary for `--cpp-sidecar` |
| `--rerank` | off | run the GBM re-ranker (the `predict` / `dgf_infer` default). `--cpp-sidecar`: the sidecar's re-ranker instead of `--no-gbm`; `--ckpt`: `<ckpt>.reranker.bin` at the shipped thresholds (`--load-thresholds`, default `<ckpt>.thresholds.json`, GBM bins on re-ranked contigs; contigs >= `auto_gbm_min_len` re-ranked) |
| `--gt-exclude-pseudo` | off | analysis only (changes F1): drop `pseudo=true` CDS from the ground truth |
| `--gt-merge-segments` | off | analysis only (changes F1): one gene per multi-segment CDS ID (its joint span) instead of one per segment |

Ground truth and error cases: [Reproduce](Reproduce.md#98-development-genomes-table-11).

### benchmark-altcode

Exact-match benchmark on NCBI table-4/25 genomes. Candidates are enumerated with the table's own stop set
(TAA/TAG), whereas `benchmark-genome` uses the table-11 stops. Reports start accuracy, stop recall, and micro/macro
F1 at the default and 2-fold cross-tuned length bins. Prodigal single mode with the matching table is the reference.
The test genomes come from `scripts/data/full_table/download_full_table.sh <dir> test`. See
[Reproduce](Reproduce.md).

```bash
gene-finder benchmark-altcode --dir data/full_table/test/t4 --table 4 -o outputs/t4.json
```

| Flag | Default | Description |
|------|---------|-------------|
| `--dir` | required | directory of `{acc}.fna` + `{acc}.gff` |
| `--table` | required | `4` or `25` |
| `--ckpt` | `models/genemodel/lean_cl1_edge.pt` | checkpoint |
| `-o`, `--output` | required | result JSON (summary + per genome) |
| `--rows-cache` (`--cache`) | none | pickle (trusted files only) of the scored WIS rows, keyed by checkpoint / genomes / table / device / precision / ORF and WIS settings; loaded when the key matches (no scoring), else written |
| `--device` / `--precision` | `cuda` / `fp16` | scoring device (falls back to CPU) and autocast dtype |
| `--load-thresholds PATH` | the checkpoint's `<ckpt>.thresholds.json`, else the shipped bins | bins for the "default" F1 |
| `--default-bins` | off | use the shipped `DEFAULT_LENGTH_THRESHOLD_BINS` even when the checkpoint has a thresholds file |
| `--no-prodigal` | off | skip the Prodigal reference |
| `--per-contig-tuning` | off | cross-tune the "tuned" bins with survivors keyed by (genome, contig) instead of by genome (changes `*_f1_tuned` only; the default is the published protocol) |

A genome without `{acc}.gff` is skipped with a warning.

The values the defaults and `--default-bins --precision bf16` give for `lean_cl1_edge`:
[Model card](Model-Card.md#results-of-the-default-model-lean_cl1_edge).

### regression

Accuracy / output-identity / runtime checks against committed baselines (`tests/regression/baselines.json`). Needs
the development genomes and other study data not in this repository, the deployed engines and a GPU; not part of
the unit tests. Exit status 1 on any `FAIL`, `ERROR` or check without a baseline. Details, tiers and durations:
[Code and tests](Code-and-Tests.md#regression-suite).

```bash
gene-finder regression                 # --quick: C++ only, a few minutes
gene-finder regression --full          # all 7 shipped models (98-genome F1), Python checks, altcode
gene-finder regression --quick --runtime   # + runtime checks, keyed by the GPU power profile
gene-finder regression --full --only f1    # only the checks whose name contains "f1"
```

| Flag | Default | Description |
|------|---------|-------------|
| `--quick` / `--full` / `--runtime-only` | `--quick` | tier |
| `--runtime` | off | also run the runtime checks |
| `--models` | quick: `lean_cl1_edge`; full: the 7 shipped models; runtime: `lean_cl1_edge`, c016w24, c004w16 | per-model checks to run |
| `--only` | all | comma list of substrings of check names |
| `--baselines` | `tests/regression/baselines.json` | baselines JSON |
| `--record [PATH]` | off | write the measured values as the new baselines (deliberately, when an intended change lands) |
| `--work-dir` / `-o`, `--output` | `outputs/regression/run_<timestamp>` / - | scratch dir / full results JSON |
| `--runtime-reps-scale` | 1 | scale the runtime repetitions |
| `--list` | off | list the checks of the selected tier(s) and exit |

## Train and tune (production recipe)

### build-halo-cache / merge-halo-cache / train-two-phase

The production training recipe. `build-halo-cache` writes the halo-extended detection and stop-group candidate
caches; `merge-halo-cache` concatenates caches (for example the table-11 base and a table-4/25 slice);
`train-two-phase` trains a GeneModel from scratch on them (focal detection phase, then listwise start ranking;
`--edge-p` adds edge-truncation augmentation).

```bash
gene-finder build-halo-cache --train-dir DIR --out-det det.npz --out-group group.npz
gene-finder merge-halo-cache --det A_det.npz B_det.npz --out-det AB_det.npz --group A_group.npz B_group.npz --out-group AB_group.npz
gene-finder train-two-phase --full-cache det.npz --group-cache group.npz ... -o outputs/my_model.pt
```

The main flags, the shipped model's values and the full command of the default model:
[Training](Training.md#production-recipe); all flags: `gene-finder <command> --help`.

### tune-reranker

Train the re-ranker and tune both length-threshold sets per checkpoint; writes the companion files that `predict`,
`export-tensorrt` and `deploy` load (`<ckpt>.reranker.bin`, `<ckpt>.thresholds.json`).
Exits non-zero if any checkpoint fails.

```bash
gene-finder tune-reranker --ckpt outputs/my_model.pt
```

The thresholds file records the tuning rule (`gbm_tuning`); `predict` and `dgf_infer` warn when the runtime rule
differs.

| Flag | Default | Description |
|------|---------|-------------|
| `--ckpt` | required | checkpoint paths (globs allowed) |
| `--tune-dir` | `$DGF_TUNE_DIR` | genome FASTA + GFF dir |
| `--n-tune` | 32 | genomes for threshold tuning (last N of `--tune-dir`) |
| `--n-reranker` | 50 | genomes for GBM training (the N before the tune set) |
| `--reranker-min-len` | 100000 | contigs shorter than this are not re-ranked when the GBM bins are tuned (match inference) |
| `--n-train-genomes` | 668 | the network's training genomes (first N sorted of `--tune-dir`); only recorded (`gbm_tuning.overlaps_training`) |
| `--device` | `cuda` | |

### tune-partial

Fit a checkpoint's partial-gene assets (`<ckpt stem>.partial/`: `v3_bundle.json` and `v3_hexamer.bin`), which
`predict --partial-genes` and `deploy` pick up. Needs `<ckpt>.thresholds.json` (or `--thresholds`). How it is used
in the recipe: [Training](Training.md#5-partial-gene-assets---tune-partial).

```bash
gene-finder tune-partial --ckpt outputs/my_model.pt --train-dir /path/to/training_genomes
```

| Flag | Default | Description |
|------|---------|-------------|
| `--ckpt` | required | checkpoint whose raw scores the classifiers are fitted to |
| `--train-dir` | required | training genomes (`*.fasta` + `*.gff` RefSeq CDS) |
| `-o`, `--output-dir` | `<ckpt stem>.partial/` | asset directory |
| `--work-dir` | `outputs/tune_partial/<stem>` | raw-score caches, fit report |
| `--tune-genomes` / `--alphabetical-last` / `--n-tune` / `--seed` | seeded genus-spread pick of 16 non-training genomes | tuning genomes; `--alphabetical-last` = the alphabetically last 16 (the shipped assets); explicit and alphabetical picks warn on a training genome |
| `--n-train-genomes` / `--training-list` | 668 / - | the network's training genomes (the first N sorted of `--train-dir`, as `build-halo-cache --n-genomes`, or a name list), excluded from the default pick; 0 = no exclusion |
| `--exclude-dir` | - | genome dirs whose genera may not be used for tuning (e.g. eval sets; `GCF_*` genomes use the FASTA header's genus) |
| `--hexamer-table` | build from 150 other genomes | reuse an existing `v3_hexamer.bin` (model-independent) |
| `--precision` | `fp16` | autocast of the raw scores (the shipped `lean_cl1_edge` assets were fitted on bf16 scores) |
| `--rescore` | off | ignore the raw-score caches (a cache is also rescored when its fragments, checkpoint, precision, genetic code or packing differ) |
| `--genetic-code` | 11 | NCBI table of the tuning genomes |
| `--lock-min-len` | 20000 | contigs at least this long keep the engine's complete calls |
| `--compare-to` | - | compare the exported bundle with another (reproduction check) |

Advanced flags (`--help`): `--device`, `--threads`, `--workers`, `--pack-bp`,
`--hexamer-genomes`, `--hexamer-source`, `--engine-sidecar`, `--base-model`, `--checkpoint-label`, `--save-sklearn`,
`--stage-a-dc`, `--stage-a-tp3`.

## Data utilities

| command | purpose | usage |
|---|---|---|
| `taxonomy` | build / update a local NCBI taxonomy JSON cache from FASTA headers; `NCBI_EMAIL` is the e-mail address it sends to NCBI Entrez with its requests, as NCBI asks of Entrez clients (unset: a placeholder address) | `gene-finder taxonomy --input-dir <fasta_dir> -o <cache.json>` |
