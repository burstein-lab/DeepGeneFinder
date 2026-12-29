# Changelog

All notable changes, newest first. Each release lists behavior changes (calls or output that differ) first; see
[Versioning and compatibility](wiki/Installation.md#versioning-and-compatibility) for what a release may change.

## Unreleased

Behavior changes:

- One genetic code per contig (`--genetic-code contig`, the new default of `predict` and `dgf_infer`), for metagenomes
  and other files that mix codes: a contig with strong evidence of its own gets its own table, the others keep the
  file's. Files whose contigs all use one of the tables 11, 4 and 25 give the same calls as before.
  `--genetic-code file` keeps one table per file, the previous default; its old name, `auto`, is gone in
  `dgf_infer` too, which takes the same three words as `predict` (`contig`, `file`, or the table). See
  [Genetic codes](wiki/Genetic-Codes.md#one-table-per-contig).
- Partial genes are on by default in `predict` and `dgf_infer`: genes cut by a contig end are called too, because on
  assemblies most genes on short contigs are cut and were missing. The output gains the `partial` column / attribute;
  on contigs under 20 kb a partial call can also replace a complete one. On finished genomes only a few calls at contig
  ends are added. `--no-partial-genes` gives the previous output. Where the model has no partial-gene assets or a
  setting does not support them, they are off with a warning; `--partial-genes` makes that an error, as before.
  `InferenceConfig.partial_genes` in Python stays off by default. See [Partial genes](wiki/Partial-Genes.md).

- Every gene states the genetic code it was called under: `transl_table=11` at the end of the GFF3 attributes, and a last
  column `transl_table` in CSV, TSV and Parquet. BED is unchanged.

- `interpret` is removed. It drew the network's weights, which says little about why a gene was called, and its other
  half needed the training candidate cache. With it goes the `[analysis]` extra: the package
  no longer depends on matplotlib, however it is installed.

- `gene-finder predict --help` shows what a run usually sets, in groups; `--help-all` adds the options only an ablation
  moves (`--no-wis`, `--overlap-budget`, `--wis-weight`, `--length-bins`, `--top-k-per-stop-frame`,
  `--no-tensor-cores`, ...), which work as before and are also keys of the `-c` config.
- One spelling for what the commands share. `-o` is where the output goes wherever that means something:
  `--output-dir` when it is a directory, `--output` when it is one file or a base path. The re-ranker's three flags
  become one family: `--reranker auto|all|off`, `--reranker-model PATH`, `--reranker-min-len BP`. A shipped model
  is `--model NAME` in the benchmarks and the exporter too, not only in `predict` and `deploy`.
- Four more names follow the conventions the rest of the CLI already did: `deploy --n-calib` (was `--calib-n`),
  `train-two-phase --batch-size` (was `--batch`) and `--report-path` (was `--report`, a path where `predict
  --report` is a switch), and `tune-reranker --n-reranker` (was `--n-gbm`, the last user-visible "gbm").
- Every spelling these replaced is gone, not deprecated: `--out`, `--out-root`, `--out-dir`, `--output-path`,
  `--no-gbm`, `--no-auto-gbm`, `--gbm-model`, `--auto-gbm-min-len` and the four above fail with the option to use
  instead. Command lines written for 0.2.x that use them must be updated. `dgf_infer` keeps its own flag names.
- A mistake on the command line prints a short usage line and what is wrong, not every option of the command, and a
  mistyped command or option names the one that was probably meant.
- A value that means nothing is refused instead of run with: `--overlap-budget -1` used to turn partial genes off and
  finish as if all was well. So are a `--batch-size` of 0, and a negative `--top-k-per-stop-frame` or
  `--reranker-min-len`, on the command line and in a `-c` config.
- An option that another one on the same command line makes void is an error, where it was silently ignored:
  `--reranker-model` with `--reranker off`, `--reranker-min-len` with `--reranker all` or `off`, and `--length-bins`
  with `--threshold` or `--no-length-threshold`.
- `--device 0` works wherever `--device cuda:0` does, as in `deploy`.
- In a `-c` config, a value of the wrong type is an error that names the setting: `"wis_enabled": "false"`, in quotes,
  used to leave it on.
- `regression --only NAME` fails when no check has that name; it ran nothing and exited 0, as if all had passed.
- A file that is no checkpoint, a missing training cache and a missing TensorRT are one line, not a traceback.
  `predict` warns about protein input, and `identify-table` says when a sequence is too short to tell the tables apart.
- More of what a long run needs is checked before it starts, not when it is over: `benchmark-genome
  --save-thresholds` into a directory that does not exist, `merge-halo-cache` inputs, `train-two-phase --group-cache`
  (read only after the first training phase), and the checkpoint of `deploy` and `tune-reranker`. `deploy` also says up front
  when PyTorch has no CUDA, which it needs to check the engines it builds against the model; it used to fail with a
  traceback after the build, and again at the masked encoder after that.
- `-o` is checked before the work, and a missing directory is made: `benchmark-altcode` and `regression` found out at
  the end of the run. An error names the option that was typed, which for an output that is not `-o` is its own
  (`--save-thresholds`, `--out-det`, `--out-group`), and for a value refused on the command line is the flag rather
  than the setting it carries (`--batch-size must be 1 or more`, where a `-c` config is told `batch_size`).
  Ctrl-C ends a command with one line and exit code 130.

Other changes:

- `gene-finder --help` is shorter and says where to start: one line per command that fits a terminal, a quick-start
  line. `gene-finder help predict` works too. `predict --help` is grouped - the model and the machine, output, the genetic
  code, which genes are called, what the run prints - instead of 43 options in one list. Every option of every
  command now has help text, and `identify-table` says it predicts table 4, 11, 15 or 25, which it has done since
  table 15 was added.

- `--help` says what each option does when it is left out. 51 options across eleven commands stated their default
  in the wiki and nowhere else; they now state it where it is read. Values are named from one small vocabulary
  (`N`, `BP`, `PATH`, `DIR`, `NAME`, ...) instead of the option shouted back (`--tune-dir TUNE_DIR`), a checkpoint
  is `--ckpt PATH` in all eight commands that load one, and every command's `--help` fits an 80-column terminal.
  Every option's help reads the same way, a sentence with one spelling of a default, whichever command it belongs to.
  `deploy --help` no longer prints the absolute path of the machine the release was built on.
- Genetic code 15 (TAG = Gln, some phages): `--genetic-code contig` gives it to contigs with strong evidence, and
  `--genetic-code 15` pins it. Partial genes work with it too.
- `--two-table-scoring` (off by default): contigs whose own evidence is unclear are scored
  under tables 11 and 4. Finds more short recoded contigs, with some false ones.
- `--run-summary` has a new column, `contig_tables` (contigs per table).

## 0.2.4

The first release on PyPI. The changes are against the source code on GitHub before it (also numbered 0.2.4).

Behavior changes:

- `gene-finder predict` writes GFF3 by default (`predictions.gff3`; was Parquet). `--out-format parquet` gives the
  previous file and needs the new `[parquet]` extra (`pip install "deepgenefinder[parquet]"`): pyarrow is no longer
  installed by default. Asking for Parquet without it (also with `--out-format all`) stops before the run with that
  install hint.
- `gene-finder predict` writes `report.html` only with `--report` (or `--export-graphs`); it was on by default, and
  `--no-report` is gone.
- `gene-finder predict` runs the C++ engine when one is deployed for the GPU and model (`gene-finder deploy`):
  the same options, the same output folder, and the engine's own files (for one input or with `--per-genome`,
  byte-identical to `dgf_infer`'s; up to about 0.1 % of calls and the row order differ from the Python backend's,
  see [FAQ](wiki/FAQ.md#do-python-and-c-give-the-same-output)). Otherwise it runs on Python, as before, and on a GPU
  says why (not installed, not deployed, a Python-only option, or the model's thresholds, re-ranker or partial-gene
  assets changed since the deploy) and what to run. `--backend auto|cpp|python` chooses; `run_summary.json` records
  the backend.

What `gene-finder predict` prints while it runs changed:

- A progress display for the whole run, chosen with `--progress`: `fudge` (the default: Fudge, the DeepGeneFinder
  dog, walks along the bar), `normal` (the bar alone) or `blank` (no bar). Off a terminal (a log file, a pipe, a
  cluster job) it is `blank`: the run prints its backend and input at the start and a summary at the end
  (`Done in ... s · N genes · X Mbp/s` and the files written).
- The detailed log (each file, each stage, each output) needs `-v`; `-q` prints only warnings and errors.
  `--no-tqdm` is gone: `--progress blank` replaces it. New dependency: `rich`.

Other changes:

- Published on PyPI as `deepgenefinder` (Python 3.10 to 3.14; the C++ engine 3.10 to 3.13):
  `pip install deepgenefinder`. The command is `gene-finder`, now also installed as `deepgenefinder`; the import name
  stays `gene_finder`. The distribution was named `gene-finder`: in an existing clone, `pip uninstall gene-finder`
  before `pip install -e .`. The package includes the model files, licensed CC BY-NC 4.0 (non-commercial;
  `models/LICENSE.md`).
- `--gbm-format` and `--threads-per-block` are gone, and so are their `-c` keys (`gbm_reranker_format`,
  `threads_per_block`). The re-ranker is only the `.reranker.bin` (the default before, so the same scores): the
  `.reranker.pkl` files are removed, and `tune-reranker` no longer writes one. In Python, `PredictionOutput.save` no
  longer writes a pickle (`csv`, the default, or `json`), and `PredictionOutput.load` is gone.
- All seven models are bundled with the package (a clone of the repository fetches the six speed presets from
  Zenodo on first use): `gene-finder predict` uses the default (`lean_cl1_edge`) when no model is
  given, and `--model <name>` picks one by name, e.g. `predict --model c032` or `deploy --model c032` (not together
  with `--ckpt`). `deploy` without either deploys the default model.
- `deploy --timing-iterations N` (also `export-tensorrt`): how many times TensorRT times each kernel while building
  (1, TensorRT's default, as before).
- `predict --per-genome`: for a directory of FASTA files, each file's results in a folder of its own
  (`<output-dir>/<file name without extension>/`, the same files as a run on that file alone) instead of one
  pooled set.
- `predict --run-summary`: `run_summary.json` / `.tsv` with one row per input file (contigs, bp, genes, partial
  genes, genetic code, seconds) and the run's totals.
- A `--gbm-model` file that does not exist is an error; it was ignored, and the run went without the re-ranker.
- `predict` looks up the engine of the GPU that `CUDA_VISIBLE_DEVICES` selects; with every GPU hidden, it runs on
  Python. `deploy` builds on that GPU too (it built on GPU 0); `deploy --device N` is still `nvidia-smi`'s GPU N.
- `gene-finder` numbers GPUs as `nvidia-smi` does on both backends (it sets `CUDA_DEVICE_ORDER=PCI_BUS_ID` unless
  set): `--device cuda:N` and `CUDA_VISIBLE_DEVICES` pick the same card on the C++ engine and on PyTorch, which
  numbered them fastest first.
- The C++ engine is installed with the package: `pip install "deepgenefinder[cuda13]"` (NVIDIA driver 580 or newer)
  or `[cuda12]` (driver 525 or newer, after PyTorch's CUDA 12.6 build), with TensorRT from PyPI, for Turing and newer
  GPUs on glibc 2.28 and newer; building it from source still works as before. The C++ engine does not run on the V100
  (TensorRT 10.5 and later dropped Volta; the V100 runs the Python backend), and a source build no longer compiles
  for Volta by default (CUDA 13 cannot).
- The Docker image is `ghcr.io/burstein-lab/deepgenefinder`: the release's `deepgenefinder[cuda12]` on a Python base
  (was a source build on NVIDIA's TensorRT 25.01 image), for NVIDIA driver 525 or newer, and `:0.2.4-cuda13` with
  `[cuda13]`, for driver 580 or newer and Blackwell GPUs. The models are in it
  (no `/models` volume); `deploy-engine` deploys `DGF_MODEL` (a shipped model) or `DGF_CKPT`, and `predict` runs on
  the deployed engine. Its TensorRT is 10.16, so engines in an existing `dgf-engines` volume are deployed again.
- `dgf_infer -f gff3,tsv,...` writes several formats from one scoring pass (the output in the first, the others next
  to it), and `--stats` prints a line per genome (contigs, bp, genetic code, genes, partial genes, ms) once its files
  are written.
- `gene-finder deploy` records the checkpoint's sha256 in `deploy.json`, so `predict` does not use an engine built
  from other weights, and writes `deploy.json` last, so it does not use a folder whose deploy did not finish. With
  engines for several TensorRT versions, the installed version's is used (the newest when none is installed).
- `bioenc` comes from PyPI (`bioenc==0.3.2`, prebuilt wheels; the same code as the previously pinned git commit
  7606c5b), so installing needs neither `git` nor a compiler.
