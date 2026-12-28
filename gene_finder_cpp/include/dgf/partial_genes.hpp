#ifndef DGF_PARTIAL_GENES_HPP
#define DGF_PARTIAL_GENES_HPP

// Partial-gene post-processing (--partial-genes).
//
// Short metagenome contigs cut many genes at their edges; the base engine only
// calls complete ORFs (start codon .. stop codon), so those genes are lost.
// This module adds three kinds of edge-partial calls and lets them compete with
// the complete calls in WIS:
//   * 5'-open (p5): per strand+frame, the stretch from the frame-aligned 5'
//     contig edge to the first in-frame stop (>= 90 bp), no start codon needed;
//   * 3'-open (p3): a start codon with no in-frame stop up to the frame-aligned
//     3' edge -- a NEW network-scored candidate type (best start per edge);
//   * both-open (p53): a frame with no stop codon at all.
// Each kind is scored by its own gradient-boosted tree model over sequence
// features (fixed GC-binned hexamer log-likelihood ratios, GC, codon counts)
// and the raw network scores; partials enter WIS with confidence weights.
//
// Behavioral contract: the Python reference
// gene_finder.inference.post_processing.partial_genes (core.py: features and
// calling; assets.py: bundle format + forests); user guide in
// wiki/Partial-Genes.md.
//
// "Section N" in the comments of the partial-gene sources refers to this list
// (defined here only):
//   1  scope
//   2  3'-open candidates, P3 rows
//   3  contig preprocessing
//   4  5'-open groups + features
//   5  3'-open features
//   6  both-open frames
//   7  parameters (bundle constants / params)
//   8  calling (8.3 WIS + output order, 8.4 complete-call lock)
//   9  genetic codes
//   10 edge cases
//   12 parity dump
//
// The CPU reference implementation (src/partial_genes*.cpp) reproduces the
// Python module bit-for-bit on identical raw rows (features exact,
// probabilities to the libm exp ulp, identical call lists).
//
// Invariant: when the module finds nothing eligible on a contig, that contig's
// calls are exactly the engine's base calls (those without partial genes); on
// contigs >= lock_min_len and on every GBM-re-ranked contig it never changes a
// complete call (section 8.4).

#include "dgf/defaults.hpp"
#include <array>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "output_writer.hpp" // FileHandle
#include "post_processing.hpp"
#include "types.hpp"

namespace dgf {
struct PipelineConfig;
namespace partial {

// --------------------------------------------------------------------------
// Constants (section 7; the bundle's `constants`, checked at load)
// --------------------------------------------------------------------------
constexpr int kMinLen = 90;    // min ORF / open-stretch length (bp)
constexpr int kMinInside = 90; // 5'-open group: oriented end >= this
constexpr int kOvlComp = 60;   // competitor overlap for m0_comp / m0_p3comp
constexpr int kWisBudget =
    defaults::kWisOverlapBudget;   // WIS overlap budget and lock overlap limit
constexpr int kNStartMinDist = 90; // n_starts: starts at end-90, end-93, ...
constexpr double kNoRowScore = -0.1;
constexpr double kNoRowRelpos = -1.0;
constexpr int kHexScaleLog2 = 24;
constexpr int kNumF5 = 16; // open5 features
constexpr int kNumF3 = 12; // open3 features
constexpr int kNumFF = 8;  // both-open features

// --------------------------------------------------------------------------
// Codons (section 9). Bytes are matched exactly after upper-casing: any
// non-ACGT byte (N, IUPAC, U, '-') is never part of a start or a stop.
// --------------------------------------------------------------------------

/// 2-bit base code of an (upper- or lower-case) byte: A=0 C=1 G=2 T=3, 4 for
/// every other byte. Same code as the hexamer table and the ORF finder LUT.
inline uint8_t base_code(char c) {
  switch (c) {
  case 'A':
  case 'a':
    return 0;
  case 'C':
  case 'c':
    return 1;
  case 'G':
  case 'g':
    return 2;
  case 'T':
  case 't':
    return 3;
  default:
    return 4;
  }
}

/// Start / stop membership per 6-bit codon index (b0<<4 | b1<<2 | b2).
struct CodonSets {
  std::array<uint8_t, 64> start{};
  std::array<uint8_t, 64> stop{};
  /// Starts ATG/GTG/TTG for every table; stops TAA/TAG/TGA for 11, TAA/TAG
  /// for 4 and 25, TAA/TGA for 15. Throws for any other table (partial genes
  /// are disabled there).
  static CodonSets for_table(int table);
  static bool supported(int table) {
    return table == 11 || table == 4 || table == 15 || table == 25;
  }
};

/// A 3'-open candidate (section 2), forward 0-based half-open coordinates
/// [start, stop) where `stop` (+) / `start` (-) is the frame-aligned 3' edge.
struct Open3Candidate {
  int32_t start, stop;
  int8_t strand;
  int8_t frame; // oriented start coordinate mod 3 (ORF-finder convention)
};

/// Section 2: for strand +1 then -1, frame 0..2, scan back from the
/// frame-aligned 3' edge E to the first in-frame stop; every start codon with
/// E - p >= 90 is a candidate (no N filter, no max length). Appends in that
/// order (grouped per (strand, frame), nearest-the-edge start first).
void enumerate_open3(const std::string &seq, const CodonSets &codons,
                     std::vector<Open3Candidate> &out);

// --------------------------------------------------------------------------
// Assets
// --------------------------------------------------------------------------

/// v3_bundle.json `params` (section 7).
struct Params {
  double tp5 = 0.4, s5 = 1.5, dc = 0.0, tp3 = 0.5;
  bool use_p3 = true;
  double s53 = 1.0, t53 = 0.3;
  int64_t lock_min_len = 20000;
  /// GBM backend (not a model parameter; outputs are identical): -1 auto
  /// (CUDA when a device is present and the job has >= gbm_gpu_min_rows
  /// feature rows, else the CPU), 0 CPU, 1 CUDA for any non-empty job.
  int gbm_backend = -1;
  long gbm_gpu_min_rows = 4096;
  /// CUDA device of the GBM backend (not settable by set()): -1 = the calling
  /// thread's current device. The pipeline and dgf_infer set their device, so
  /// the GBMs never land on GPU 0 from a thread that did not select one.
  int gbm_device = -1;
  int stream = 1; // pipeline streaming of the per-contig work
  /// OpenMP threads of the streaming worker; 0 (default) = half the
  /// pipeline's thread budget, at least 4 (it runs beside the scoring loop
  /// and has to keep pace with the fastest presets)
  int stream_threads = 0;
  int stream_rerank =
      1; // re-rank (GBM) re-ranked contigs on the streaming worker
  /// 3'-open enumeration backend (pipeline side, outputs identical): -1 auto
  /// (= CUDA), 0 host CPU, 1 CUDA. Copied to
  /// PipelineConfig::partial_open3_backend.
  int open3_backend = -1;
  /// Set one parameter from "key=value" (CLI --partial-param). Throws
  /// std::invalid_argument naming the key on an unknown key or a malformed
  /// value (numbers must parse completely; use_p3: 1/0/true/false/yes/no;
  /// backends: auto/cpu/cuda or -1/0/1).
  void set(const std::string &key_value);
};

/// A flattened sklearn HistGradientBoostingClassifier (binary, sigmoid link).
/// Inference (partial_genes/assets.py Forest): go left iff x <= threshold (NaN
/// -> missing_left), trees summed sequentially in file order in double, p =
/// 1/(1+exp(-raw)).
class Forest {
public:
  void load(const void *json_model, int expect_features); // nlohmann::json*
  double raw(const double *x) const;
  double proba(const double *x) const;
  int n_features() const { return n_features_; }
  int n_trees() const { return static_cast<int>(root_.size()); }
  double baseline() const { return baseline_; }
  // ---- GPU backend: exact uint8 feature binning ---------------------------
  // Per feature, the sorted distinct split thresholds t_0 < ... < t_{m-1}
  // (m <= 254). bin(x) = #{j : t_j < x} (NaN -> kNanBin), so for a split on
  // threshold t_j:  x <= t_j  <=>  bin(x) <= j  (exact for every double x).
  static constexpr uint8_t kNanBin = 255;
  /// Packed node: f < 0 = leaf (value in the parallel `values` list), else go
  /// left iff (bin == kNanBin ? ml : bin <= tb). l / r absolute node indices.
  struct BinNode {
    int16_t f;
    uint8_t tb, ml;
    int32_t l, r;
  };
  bool binnable() const { return binnable_; }
  const std::vector<double> &thresholds(int f) const { return thr_sorted_[f]; }
  void bin_row(const double *x, uint8_t *out) const;
  /// Append this forest's nodes / leaf values / tree roots (absolute indices).
  void flatten(std::vector<BinNode> &nodes, std::vector<double> &values,
               std::vector<int32_t> &roots) const;

private:
  double baseline_ = 0.0;
  int n_features_ = 0;
  std::vector<int32_t> root_; // node offset of each tree's root
  std::vector<int32_t> feature_, left_, right_; // left/right: absolute nodes
  std::vector<double> threshold_, value_;
  std::vector<uint8_t> missing_left_, is_leaf_;
  std::vector<std::vector<double>> thr_sorted_; // per feature (binning)
  std::vector<uint8_t> thr_bin_;                // per node
  std::vector<double> thr_pad_; // [feature][255], +inf padded (bin_row)
  bool binnable_ = false;
};

/// GC-binned in-frame hexamer LLR table, int32 fixed point (scale 2^24).
class HexTable {
public:
  void load(const std::string &path); // v3_hexamer.bin
  /// First index minimising |grid[g] - gc| in double (ties: first).
  int row_for_gc(double gc) const;
  const int32_t *row(int g) const { return q_.data() + (size_t)g * 4096; }
  const std::vector<double> &grid() const { return grid_; }

private:
  std::vector<double> grid_;
  std::vector<int32_t> q_; // [G][4096]
};

/// Everything the module needs from a partial-gene assets directory
/// (<ckpt-stem>.partial/: v3_bundle.json + v3_hexamer.bin).
struct Bundle {
  std::string dir;
  std::string sha256; // of v3_bundle.json (the parity dump header carries it)
  std::string base_model; // the network whose raw scores the GBMs were fit on
  Params params;
  std::array<int, 5> len_edges{};  // [0, 150, 240, 360, 600]
  std::array<double, 5> len_thr{}; // base length thresholds (double)
  Forest open5, open3, both_open;
  HexTable hex;

  /// Loads <dir>/v3_bundle.json + the hexamer table it names; verifies the
  /// format, constants, codon sets, feature order and the table's sha256.
  static std::shared_ptr<Bundle> load(const std::string &dir);

  /// Throws unless the engine's base length bins equal the bundle's (the
  /// bundle was fitted under exactly those thresholds; section 1).
  void check_engine_bins(const std::vector<LengthBin> &bins) const;

  /// Threshold of an ORF length (stop - start), `length_edges` binning.
  double threshold_for_length(int len) const;
};

// --------------------------------------------------------------------------
// Per-contig computation (sections 3-8), exposed for unit tests and parity
// --------------------------------------------------------------------------

/// One raw row: complete best-start row (C) or 3'-open row (P3, `stop` = the
/// frame-aligned 3' edge on +, `start` on -). Score = raw float32 network
/// score.
struct RawRow {
  int32_t start, stop;
  int8_t strand;
  float score;
};

struct Group5 { // section 4: (strand, frame, end, lo, hi)
  int8_t strand;
  int frame, end, lo, hi;
};

struct FullFrame { // section 6: (lo, hi, strand)
  int lo, hi;
  int8_t strand;
};

struct Call { // one partial-gene output call, forward coordinates
  int32_t lo, hi;
  int8_t strand;
  uint8_t kind; // PartialKind
  int32_t row;  // complete call: index into C (lock mode: engine call index)
  double score; // kind c: engine score; p5/p3/p53: probability
};

/// CPU time (ms, summed over threads) per partial-gene sub-stage.
struct ContigTimes {
  double prep = 0, groups = 0, feat5 = 0, feat3 = 0, full = 0, gbm = 0,
         call = 0, base = 0;
};

// GPU GBM backend (partial_genes_gbm.cu). gbm_cuda_stage returns this thread's
// host staging buffer of >= n bytes: the caller writes the BINNED feature rows
// (Forest::bin_row) [B5 | B3 | BF] there (n5*nf5 + n3*nf3 + nF*nfF bytes),
// then gbm_cuda_raw returns the raw scores (same order, n5+n3+nF doubles,
// valid until the next call on this thread), bit-identical to Forest::raw.
// It runs on `device` (-1: the thread's current device) and leaves the
// thread's current device unchanged. The device scratch is a per-device slot
// pool kept for the process lifetime; only the host staging is per thread.
bool gbm_cuda_available();
uint8_t *gbm_cuda_stage(size_t n_bytes);
struct Bundle;
const double *gbm_cuda_raw(const Bundle &b, size_t n5, size_t n3, size_t nF,
                           int device = -1);

/// Inputs + results for one contig. `C` must be the engine's per-(strand,
/// biological stop) argmax survivors in engine order with RAW scores; `keep0`
/// the engine's base WIS keep-mask over C; `engine_complete` the engine's final
/// complete calls of this contig (indices into C for non-re-ranked contigs;
/// for re-ranked contigs the calls themselves are given in `engine_calls`).
struct ContigResult {
  std::vector<Group5> groups;
  std::vector<double> p5, p3, pfull;
  std::vector<FullFrame> full;
  std::vector<double> X5, X3, XF; // row-major feature rows (kept if requested)
  std::vector<int> grow;          // matching C row per group (-1: none)
  std::vector<uint8_t> c_open5;   // per C row open5 flag (only when dc != 0)
  bool lock = false, changed = false;
  std::vector<Call> calls; // output order (section 8.3 / 8.4)
};

struct ContigInput {
  const std::string *seq = nullptr; // cleaned contig (any case)
  const std::vector<RawRow> *C = nullptr;
  const std::vector<RawRow> *P3 = nullptr;
  const std::vector<uint8_t> *keep0 = nullptr; // |C|, engine base WIS mask
  // Engine final complete calls (lock mode), forward (lo, hi, strand) in
  // engine order, with their engine scores.
  const std::vector<RawRow> *engine_calls = nullptr;
  bool reranked = false;
  int table = 11;
};

/// Run the partial-gene step on one contig. Thread-safe (reads the bundle
/// only).
void run_contig(const Bundle &b, const Params &prm, const ContigInput &in,
                ContigResult &out, bool keep_features, ContigTimes *times);
/// run_contig split for batched GBM scoring: features (fills groups, full,
/// X5/X3/XF, grow, c_open5, lock), then -- with p5/p3/pfull filled by the
/// caller -- calling. run_contig == features + CPU GBM + call.
void run_contig_features(const Bundle &b, const Params &prm,
                         const ContigInput &in, ContigResult &out,
                         ContigTimes &tm);
void run_contig_call(const Bundle &b, const Params &prm, const ContigInput &in,
                     ContigResult &out, bool keep_features, ContigTimes &tm);

/// Stable-sort WIS over one contig (section 8.3): rows sorted by (hi, lo) with
/// ties in row order, then the engine's DP with budget 60 and the given double
/// weights. Returns the keep-mask.
std::vector<uint8_t> wis_keep_stable(const std::vector<int32_t> &lo,
                                     const std::vector<int32_t> &hi,
                                     const std::vector<double> &w,
                                     int budget = kWisBudget);

/// Reusable buffers for wis_keep_stable_into (no per-call allocation).
struct WisScratch {
  std::vector<int> order, gmin, gmax, j_arr;
  std::vector<double> ww, dp;
  std::vector<uint8_t> take;
};
/// wis_keep_stable writing into `keep` with caller-owned scratch.
void wis_keep_stable_into(const std::vector<int32_t> &lo,
                          const std::vector<int32_t> &hi,
                          const std::vector<double> &w, int budget,
                          WisScratch &sc, std::vector<uint8_t> &keep);

// --------------------------------------------------------------------------
// Whole-run driver
// --------------------------------------------------------------------------

/// Wall-clock (ms) per stage of apply_partial_genes + summed per-contig CPU
/// time.
struct Stats {
  double engine_base = 0; // always 0: base decisions are timed in cpu.base
  double split = 0;       // grouping raw rows per contig
  double contigs = 0;     // wall of the per-contig parallel region
  double feat_wall = 0;   // per-contig feature pass wall (part of `contigs`)
  double gbm_wall = 0; // batched GBM stage wall (CUDA backend; incl. staging)
  double gbm_bin_wall = 0; // of which: offsets + binning into staging
  double call_wall = 0;    // per-contig GBM-proba + calling + output pass wall
  size_t n_gbm_gpu_rows = 0;
  ContigTimes cpu;     // CPU ms inside it, per sub-stage
  double assemble = 0; // output vector
  double dump = 0;     // parity dump serialisation + write
  double total = 0;
  size_t n_contigs = 0, n_lock = 0, n_changed = 0, n_reranked = 0;
  size_t n_groups = 0, n_p3_rows = 0, n_full = 0;
  size_t n_calls[4] = {0, 0, 0, 0}; // by PartialKind
  size_t base_mismatch = 0; // unchanged free contigs whose base rows != engine
  // engine calls left out on unchanged free contigs: open-5' complete rows
  // below the threshold + dc (Params::dc), by design
  size_t n_dc_held = 0;
  /// "[partial] <name> <value>" lines (ms / counts), for dgf_infer's run stats.
  void print(std::FILE *f, const char *prefix = "[partial]") const;
  void add(const Stats &o);
};

/// Writer for the parity dump (section 12): JSON Lines, gzipped when
/// the path ends in ".gz". Thread-safe; one header line, then one line per
/// contig in submission order.
class DumpWriter {
public:
  DumpWriter(const std::string &path, int level, const std::string &bundle_sha,
             const std::string &corpus);
  ~DumpWriter();
  int level() const { return level_; }
  void write_lines(const std::vector<std::string> &lines);
  /// Flush and close; throws if the flush / close failed (the destructor
  /// closes silently).
  void close();

private:
  void write_raw(const std::string &s);
  bool close_quiet(); // false if the flush / close failed
  int level_;
  std::mutex mu_;
  void *gz_ = nullptr; // gzFile
  FileHandle fp_;      // plain .jsonl dump
};

/// The partial-gene post-processing step, in place of apply_post_processing().
///
/// `preds`: the pipeline's raw output under PipelineConfig::partial_enabled --
/// the complete argmax survivors (gate 0, engine order, possibly re-ranked)
/// plus the open3_row rows. `contigs`: cleaned contigs indexed by sequence_id.
/// `contig_tables`: a table per contig, by sequence_id (empty: `table` for
/// all). `names`: FASTA ids (dump only). Returns the final calls: per contig in
/// sequence_id order, complete calls carry partial = 0 and exactly the engine
/// score/frame; partial calls carry their probability as score.
std::vector<GenePrediction>
apply_partial_genes(const std::vector<GenePrediction> &preds,
                    const std::vector<std::string> &contigs, int table,
                    const PostProcessConfig &cfg, const Bundle &bundle,
                    const Params &params, Stats *stats = nullptr,
                    DumpWriter *dump = nullptr,
                    const std::vector<std::string> *names = nullptr,
                    const std::vector<std::uint8_t> &contig_tables = {});

/// The per-contig work of apply_partial_genes, callable on any subset of the
/// contigs at a time (each contig exactly once): every contig's output is a
/// function of that contig's raw rows only (rows in `preds` order), so the
/// pipeline can stream it per scoring unit. finish() assembles the outputs in
/// contig order (and writes the dump lines in contig order), exactly as
/// apply_partial_genes. process() is not thread-safe per object (one caller at
/// a time); nthreads 0 = omp_budget() (the caller's omp_get_max_threads()).
class ContigProcessor {
public:
  ContigProcessor(const Bundle &bundle, const Params &prm,
                  const PostProcessConfig &cfg, int table, size_t n_contigs,
                  int dump_level /* -1: no dump */,
                  const std::vector<std::string> *names, int nthreads = 0);
  /// cids: FASTA ids (== GenePrediction::sequence_id); preds: exactly the raw
  /// rows of those contigs; seq_by_id[ci]: cleaned contig ci.
  void process(const std::vector<int32_t> &cids,
               const std::vector<GenePrediction> &preds,
               const std::vector<const std::string *> &seq_by_id,
               int nthreads = 0 /* 0: the constructor's */);
  std::vector<GenePrediction> finish(DumpWriter *dump, Stats *stats_out);
  size_t n_contigs() const { return n_; }
  /// A table per contig for the process() calls that follow, by FASTA id
  /// (empty: the constructor's for all).
  void set_contig_tables(std::vector<std::uint8_t> tables) {
    contig_tables_ = std::move(tables);
  }

private:
  int table_of(size_t ci) const {
    return contig_tables_.empty() ? table_ : contig_tables_[ci];
  }
  const Bundle *bundle_;
  Params prm_;
  PostProcessConfig cfg_;
  int table_, level_;
  std::vector<std::uint8_t> contig_tables_;
  bool dump_on_;
  int nthreads_;
  const std::vector<std::string> *names_;
  size_t n_;
  std::vector<std::vector<GenePrediction>> out_of_;
  std::vector<std::string> lines_;
  std::vector<uint8_t> done_;
  std::vector<int32_t> slot_;
  Stats st_;

  // process()'s per-call state and steps (partial_genes.cpp): the rows per
  // contig (CSR), the feature pass and the calling pass (one contig each, run
  // largest contig first), and the batched GBM stage between them.
  struct Job;
  void build_csr(Job &j);
  void feature_contig(Job &j, long k);
  void gbm_pass(Job &j, Stats &st);
  void call_contig(Job &j, long k);
};

/// Throws std::invalid_argument when the engine configuration is not the one
/// the bundle was fitted under (WIS on, cross-strand, score_x_length, budget
/// 60; length thresholds on with the bundle's bins).
void check_engine_config(const PostProcessConfig &cfg, const Bundle &bundle);

/// Throws std::invalid_argument unless the ORF length window contains the one
/// the bundle was fitted under: min = kMinLen (the bundle's MINLEN, checked at
/// load) and max >= the engine default (`default_max_len`). The window shapes
/// the complete rows and the 3'-open candidates, so -m or a smaller -M would
/// silently change the calls; a larger -M only adds complete ORFs longer than
/// the default (giant genes), of which the fitting data had none, so it is
/// accepted (calls identical on any input without such an ORF).
void check_orf_length_window(int min_len, int max_len, int default_max_len);

/// SHA-256 of a file, lower-case hex.
std::string sha256_file(const std::string &path);

/// What a partial-gene run needs, resolved and validated.
struct Prepared {
  std::shared_ptr<Bundle> bundle;
  Params params; // bundle parameters + overrides
  std::string assets_dir;
};

/// The one set-up of a partial-gene run, shared by dgf_infer --partial-genes
/// and the Python bindings: resolves the assets directory (`assets_dir`, else
/// cfg.partial_assets_dir, else <engine-stem>.partial/), loads the bundle
/// (through `load` when given -- e.g. a cache -- else Bundle::load), refuses a
/// bundle whose sha256 differs from the one the sidecar recorded for that
/// directory (when `verify_sidecar_sha`), applies the "key=value" overrides,
/// and checks the engine configuration (WIS + length thresholds, ORF length
/// window, per-stop argmax, no all-ORFs / top-K). Warns on stderr when
/// `engine_path` does not look like the bundle's base model. Throws
/// std::invalid_argument on any mismatch.
Prepared prepare(
    const PipelineConfig &cfg, const std::string &engine_path,
    const std::string &assets_dir, bool verify_sidecar_sha,
    const std::vector<std::string> &overrides,
    const std::function<std::shared_ptr<Bundle>(const std::string &)> &load =
        nullptr);

/// The partial-gene step of a prepared run, in place of
/// apply_post_processing(), shared by dgf_infer --partial-genes and the
/// Python bindings: apply_partial_genes with prep's bundle and parameters,
/// the GBMs on GPU `device` (-1: the calling thread's current device).
std::vector<GenePrediction>
run(const Prepared &prep, const std::vector<GenePrediction> &preds,
    const std::vector<std::string> &contigs, int table,
    const PostProcessConfig &cfg, int device, Stats *stats = nullptr,
    DumpWriter *dump = nullptr, const std::vector<std::string> *names = nullptr,
    const std::vector<std::uint8_t> &contig_tables = {});

} // namespace partial
} // namespace dgf

#endif // DGF_PARTIAL_GENES_HPP
