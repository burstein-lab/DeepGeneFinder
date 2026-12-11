// Coding-potential GBM re-ranker (C++/CUDA) - parity with
// gene_finder.inference.reranker (Python).
//
// Placement in the pipeline: per-stop argmax -> RE-RANK -> WIS ->
// length-threshold. For each contig the survivors are re-scored from six
// single-genome features [cl1, coding_adapt, gc1, gc2, gc3, loglen] with a
// gradient-boosted tree model, giving the whole-ORF coding-potential signal
// (which the boundary towers never see) first-class weight. This rescues short
// genes the neural net is pessimistic about.
//
// coding_adapt is the in-frame hexamer log-likelihood ratio, self-trained per
// contig from that contig's confident long ORFs (>= 900 bp) - the
// GeneMark/Prodigal discriminant. It is computed on the GPU (kernels
// mirroring gene_finder/preprocess/coding_potential.py, validated bit-exact vs
// the Python reference). The coding feature is read over [start, stop-3) on
// the ORF's own strand (symmetric on both strands), for the self-trained
// coding table and the scores alike, exactly as Python
// preprocess.coding_potential. The GBM is a flat forest loaded from a
// <ckpt>.reranker.bin sidecar (written by
// gene_finder.inference.reranker.Reranker.save_binary) and evaluated on the
// device (rescore_seg, batched over the contigs).

#pragma once

#include "dgf/defaults.hpp"
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace dgf {

// One candidate ORF in a contig's local coordinates (0-based, half-open,
// forward frame).
struct RerankOrf {
  int32_t start;
  int32_t stop;
  int8_t strand; // +1 / -1
};

// Gradient-boosted forest: prediction = sigmoid(baseline + sum over trees of
// one leaf value). Node routing: feat < 0 => leaf (add value); else descend
// left if x[feat] <= thr, else right -- the float feature compared in double
// against sklearn's float64 threshold, so routing and margin are bit-exact
// with sklearn (DGFRRNK2 sidecars: float64 thresholds / values).
// Nodes are packed into one cache-friendly struct array (one 32-byte record
// per node, so a depth-4 descent touches ~4 cache lines instead of the
// 5-per-node of a struct-of-arrays layout).
struct GbmForest {
  struct Node {
    double thr;   // split threshold (leaf: unused)
    double value; // leaf value (internal: 0)
    int32_t feat; // split feature index; -1 => leaf
    int32_t left; // child node indices (leaf: -1)
    int32_t right;
  };
  double baseline = 0.0;
  std::vector<Node> nodes;
  std::vector<int32_t> root; // per tree (global index of its root node)

  bool empty() const { return root.empty(); }
  static GbmForest load(const std::string &path); // reads the .reranker.bin
                                                  // sidecar; throws on error
};

// One contig's inputs for the batched re-score (pointers into caller-owned
// data; not owned here).
struct RerankBatchItem {
  const std::string *seq;
  const std::vector<RerankOrf> *long_orfs;
  const std::vector<RerankOrf> *survivors;
  const std::vector<float> *cl1;
};

// Re-ranker: owns the forest + reusable GPU scratch for the coding-potential
// computation.
class CodingReranker {
public:
  CodingReranker();
  /// Loads the forest from a .reranker.bin sidecar (GbmForest::load; throws
  /// on error).
  explicit CodingReranker(const std::string &bin_path);
  ~CodingReranker();
  CodingReranker(const CodingReranker &) = delete;
  CodingReranker &operator=(const CodingReranker &) = delete;

  bool loaded() const { return !forest_.empty(); }

  // Re-score the `survivors` of many contigs in one set of segmented kernel
  // launches (amortizes per-contig launch overhead on many-contig input).
  // Per item: `long_orfs` are that contig's ORFs >= min_coding_len (>= 900
  // bp), used to self-train the coding table (pass all candidates; filtered
  // internally); `cl1` holds the survivors' current neural P(coding). Returns
  // one P(gene) vector per input item (survivor order), in input order; a
  // contig's scores depend on its own data only. Chunks internally to bound GPU
  // memory.
  std::vector<std::vector<float>>
  rescore_batch(const std::vector<RerankBatchItem> &items,
                bool device_logratio = false);

  // Optional, before a run of rescore_batch calls that overlap other GPU work
  // (the streamed --partial-genes path re-scores contigs during network
  // scoring): pre-sizes the batched path's device scratch and pinned host
  // staging, uploads the forest and sets the chunk byte budget to `chunk_bytes`
  // (pass at least the largest contig). Afterwards growth never frees a buffer
  // in use (no device-wide sync) and staging is pinned. The batched path always
  // runs on the re-ranker's own non-blocking stream. Results are unchanged:
  // chunks group whole contigs and each contig's scores depend on its own data
  // only.
  void prepare(size_t chunk_bytes, size_t max_contigs, size_t max_long_orfs,
               size_t max_survivors);
  // Grow the batched path's device scratch (rescore_batch) to the given sizes
  // without switching to the prepared (pinned) mode: a pre-run reservation for
  // an input of known shape. Results are unchanged (grow-only scratch).
  void reserve(size_t chunk_bytes, size_t max_contigs, size_t max_long_orfs,
               size_t max_survivors);
  // Free the buffers that prepared-mode growth replaced (kept until now so
  // that no free synchronised the device during scoring). Call once the job's
  // re-scoring is done; a no-op when nothing was replaced.
  void free_retired();

private:
  GbmForest forest_;

  // Reusable device scratch (grow-only), so calls avoid repeated
  // cudaMalloc/free. Not thread-safe: one caller thread at a time.
  struct BatchScratch;
  std::unique_ptr<BatchScratch> bscr_;

  // rescore_batch's steps on one chunk of contigs items[idx[0 .. C)) (byte
  // offsets boff, lengths nlen): host fallback buffers (unprepared scratch)
  // live in ChunkHost for the whole chunk.
  struct ChunkHost;
  void upload_chunk_bytes(BatchScratch &B,
                          const std::vector<RerankBatchItem> &items,
                          const size_t *idx, size_t C, const long *boff,
                          const int *nlen, long total);
  void tracks_and_bg(BatchScratch &B, size_t C, int max_m, const long *boff,
                     const int *nlen);
  void coding_hist(BatchScratch &B, const std::vector<RerankBatchItem> &items,
                   const size_t *idx, size_t C, const int *nlen, bool forward,
                   int32_t *track, ChunkHost &h);
  void logratio(BatchScratch &B, size_t C, bool device_logratio, ChunkHost &h);
  void score_survivors(BatchScratch &B,
                       const std::vector<RerankBatchItem> &items,
                       const size_t *idx, size_t C, ChunkHost &h,
                       std::vector<std::vector<float>> &results);
};

} // namespace dgf
