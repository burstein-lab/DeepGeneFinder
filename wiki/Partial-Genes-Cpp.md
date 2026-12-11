# Partial genes in the C++ engine (`dgf_infer --partial-genes`)

Short metagenome contigs cut many genes at their ends. The base engine calls only complete ORFs (start codon ..
stop codon), so those genes are lost. `--partial-genes` (off by default) adds three kinds of edge-partial calls
and lets them compete with the complete calls in WIS:

| kind | what | scored by |
|---|---|---|
| 5'-open (`p5`) | per strand and frame, the stretch from the frame-aligned 5' contig edge to the first in-frame stop (>= 90 bp), no start codon needed | GBM over sequence features + nearby raw network scores |
| 3'-open (`p3`) | a start codon with no in-frame stop up to the frame-aligned 3' edge - a new **network-scored** candidate type (best start per edge) | GBM over the raw network score + sequence features |
| both-open (`p53`) | a frame with no stop codon at all | GBM over sequence features |

The features are fixed GC-binned in-frame hexamer log-likelihood ratios, GC, codon counts and the raw network scores;
the three GBMs and the hexamer table are the method's **assets** (`v3_bundle.json` + `v3_hexamer.bin`). The Python
reference is `gene_finder.inference.post_processing.partial_genes`; the C++ code
reproduces it bit-for-bit on identical raw rows (features exact, probabilities identical, identical call lists).

## Usage

```bash
# deploy the engine together with the assets (see "Deployment" below), then:
DGF=gene_finder_cpp/build/dgf_infer
E=$(ls outputs/rt_engines/*/lean_cl1_edge/lean_cl1_edge.singlepass.json)   # the engine sidecar
$DGF --partial-genes --faa contigs.fa "$E" out.gff3
$DGF --partial-genes --partial-assets /path/to/assets contigs.fa "$E" out.gff3    # assets elsewhere
```

- **Off by default.** Without `--partial-genes` the output is byte-identical to a run without partial-gene
  support.
- **Asset lookup:** `--partial-assets DIR`, else the `partial_genes` block of the sidecar (written by
  `gene-finder deploy`; dgf_infer refuses a bundle whose sha256 differs from the recorded one), else
  `<engine-stem>.partial/` next to the engine.
- **Engine configuration.** dgf_infer refuses to run under another configuration than the bundle's: the engine
  whose raw scores the GBMs were fitted on (the bundle's `base_model`; a warning if the engine path does not name
  it), length-conditional thresholds with the bundle's bins (the error prints both sets), default WIS, the per-stop
  argmax, `-m 90` and `-M` >= 100000, no `--all-orfs` / `--top-k-per-stop-frame`. It works with the re-ranker on or
  off, `--manifest`, `--serve`, `--pipelines` and every `--genetic-code`.
- **Complete calls are protected.** On contigs >= 20 kb (`lock_min_len`) and on every contig the re-ranker
  re-scored, the complete calls are exactly those without `--partial-genes`; on a short contig without eligible
  partials, too.

### Developer options

`--partial-param K=V` (override a bundle parameter; changes the calls), `--partial-dump FILE` (parity dump, JSON
Lines), `--partial-dump-level` and `--partial-backend auto|cpu|cuda` (identical output on every backend) are
described in the `--help` text ([CLI reference](CLI-Reference.md#c-cli)). `-v` prints `[partial]` sub-stage timings;
`--partial-param stream=0` turns off the per-unit streaming ([How it runs](#how-it-runs)).

## Output format

The partial codes, GFF3 / BED / FASTA details and row order: [Output formats](Output-Formats.md#partial-genes).

## Deployment

`gene-finder deploy --ckpt models/genemodel/<name>.pt` picks up `<name>.partial/` next to the checkpoint (or
`--partial-assets DIR`; `none` skips), validates it (format, hexamer-table sha256), copies it next to the engine and
records it in the sidecar's `partial_genes` block (base model, parameters, file sha256s). It then runs the
partial-gene fidelity check (`cpp_fidelity.check_partial_genes`): short contigs cut from the median calibration
genome go through `dgf_infer --partial-genes --partial-dump`, the Python module re-calls them from the dumped raw
rows, and the call lists must be identical (probabilities within 1e-12). The result is stored as
`partial_genes.cpp_fidelity`; on a failure the block and the copy are removed and deploy exits with an error.

## Python bindings (`dgf_cpp`)

```python
cfg, _ = dgf_cpp.PipelineConfig.from_engine(sidecar)   # fills cfg.partial_assets_dir from the sidecar / <stem>.partial
cfg.partial_genes = True                                # (PartialGenesMethod.ON)
calls = dgf_cpp.InferencePipeline(cfg).predict(fasta)   # complete + partial calls, as dgf_infer --partial-genes
# lower level: raw = pipe.predict(fasta, apply_post_processing=False); contigs = pipe.take_clean_sequences()
#              dgf_cpp.apply_partial_genes(raw, contigs, pipe.resolved_genetic_code(), cfg.post_process, assets_dir)
```

`cfg.post_process` must match the bundle (as for the CLI: the sidecar's length bins on, default WIS). The bindings
and `dgf_infer` share one set-up (`partial::prepare`): the same asset lookup, the sidecar sha256 check and the
engine-configuration checks, and a bundle changed on disk is reloaded. Each call has `GenePrediction.partial` (the
`XY` code) and `.partial_kind` (0 complete, 1 5'-open, 2 3'-open, 3 both).

## How it runs

1. **3'-open candidates** (`src/open3_gpu.cu`; host fallback `enumerate_open3` in `partial_genes_assets.cpp`). After
   the complete candidates are found and sorted, every start codon with no in-frame stop up to the frame-aligned 3'
   edge and >= 90 bp (no N filter or maximum length) is appended per contig, strand and frame, and scored by the
   same scorer. They leave the complete-candidate scores unchanged, and the GPU list equals the host enumeration.
2. **Rows** (`scores_to_predictions`). The per-stop argmax and the re-ranker see only complete candidates; each
   prediction keeps its raw network score (`raw_score`), and the best 3'-open start per (contig, strand, edge) is
   appended as an internal `open3_row`.
3. **Calls** (`dgf::partial::apply_partial_genes`, in place of `apply_post_processing`): the engine's own WIS and
   length thresholds per contig, then the features, the three GBMs (on the GPU for large row sets,
   `src/partial_genes_gbm.cu`), the calling rule, WIS and the complete-call lock.
4. **Streaming** (`dgf_infer`): a CPU worker (`partial::ContigProcessor`) handles every finished contig the
   re-ranker does not touch while the GPU scores later units. The output equals the unstreamed path, which
   `--partial-param stream=0`, `--serve`, contig sharding and the bindings use.

The partial-gene sources are compiled without FMA contraction (`gene_finder_cpp/CMakeLists.txt`), so their doubles
round exactly as in the Python reference; keep those options when changing the build.

## Cost and accuracy

End to end the two backends differ only by the fp16 engine vs PyTorch scores; `gene-finder regression`
(`metagenome_*/partial`) tracks the C++ values. Most of the cost is network scoring of the extra 3'-open
candidates; `deploy` records it as `tuned.partial_genes_overhead` ([Model card](Model-Card.md#speed)).

## Files

`include/dgf/partial_genes.hpp`, `src/partial_genes.cpp` (WIS, dump, driver), `src/partial_genes_assets.cpp` (codon
sets, 3'-open enumeration, assets), `src/partial_genes_contig.cpp` (one contig), `src/partial_genes_gbm.cu` (GPU GBMs),
`src/open3_gpu.{hpp,cu}` (GPU 3'-open enumeration), `tests/test_partial_genes.cpp` + `tests/data/v3_golden.{jsonl,fa}`
(golden records from the Python reference for the shipped `lean_cl1_edge` bundle, regenerated with
`tests/data/make_v3_golden.py`; asset lookup: [Testing](Testing.md#4-c-tests-ctest)). Related: `types.hpp`
(`GenePrediction::partial/open3_row/raw_score`, `PartialKind`, `partial_code`) and `config.hpp` (`PartialGenesMethod`,
`partial_genes`, `partial_assets_dir`, `partial_open3_backend`, sidecar `partial_genes` block).

## Limitations

- `--partial-dump` supports one input FASTA (no `--manifest` / `--serve`). Other limitations:
  [Partial genes](Partial-Genes.md#limitations).
