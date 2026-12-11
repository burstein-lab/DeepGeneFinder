#ifndef DGF_SINGLE_PASS_HPP
#define DGF_SINGLE_PASS_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace dgf {

/**
 * Geometry of a single-pass (contig-wide) model, read from the
 * ``*.singlepass.json`` sidecar written by
 * gene_finder/inference/export/export_single_pass.py (via gene-finder deploy).
 */
struct SinglePassGeometry {
  int halo = 0;
  int tile = 0; // encoder tile length T = step + 2*halo
  int step = 0; // valid interior length produced per tile
  int upstream_bp = 0;
  int downstream_bp = 0;
  int orf_head_bp = 0;
  int orf_tail_bp = 0;
  int tower_dim = 0;      // C
  int n_features = 0;     // 0 = no codon-GC feature vector (fv input absent)
  int use_up = 1;         // 0 = no upstream non-coding map
  int use_start = 1;      // 0 = no start coding tower
  int use_end = 1;        // 0 = no end coding tower
  int use_downstream = 1; // 0 = no downstream non-coding map
  int fusion_batch = 2048;
  int pool_heads =
      1; // attention-pool heads (needed for the fused gather+attn-pool path)
  int fused_up_pool = 0; // 1 = upstream pool fused into a kernel; fusion engine
                         // takes up_preproj
  int amortized_pool = 0; // 1 = amortize the fused pool's projection over the
                          // contig
  int fp16_map = 0;     // 1 = store the upstream contig map in fp16 (halves its
                        // traffic; needs fused_up_pool)
  int gpu_features = 1; // 1 = compute the codon-GC fv on the GPU (exact;
                        // default on)
};

/// Throws std::invalid_argument naming the first inconsistent field: tile > 0,
/// halo >= 0, step == tile - 2 * halo > 0, fusion_batch > 0, tower_dim > 0,
/// window lengths >= 0, n_features in {0, 4}, use_* flags in {0, 1}, and
/// pool_heads in {1, 4, 8} for a fused upstream pool. (A step or
/// fusion_batch <= 0 would make the tile / batch loops run forever.)
void validate_geometry(const SinglePassGeometry &geo);

// The parallel encoder's split of single-tile contig pieces {sub_lo, sub_hi,
// ca, cb} (encode_range): pieces whose window (halo-clipped to the contig)
// exceeds worker_max, then leading worker-sized pieces up to an equal share
// of the cost (20000 + piece length each), go to the calling thread (`mine`);
// worker w takes wsmall[cut[w], cut[w + 1]) (contiguous, cost-balanced).
// Placement never changes an enqueue, only the thread that issues it. Pure
// host function (CPU-tested).
struct EncodePartition {
  std::vector<std::array<int, 4>> mine, wsmall;
  std::vector<size_t> cut; // n_workers + 1 entries
};
EncodePartition partition_by_cost(const std::vector<std::array<int, 4>> &small,
                                  size_t n_workers, int worker_max, int halo);

/// Default bound of one segment's non-coding map (SinglePassScorer).
constexpr size_t kSinglePassMapBudgetBytes = (size_t)1 << 30;

/// Engines a SinglePassScorer may leave unloaded at construction because a
/// fused kernel is expected to replace them (sidecar ``encoder_fused`` /
/// ``head_fused``); finish_init() loads the ones still needed. A deferred
/// encoder is taken to read int32 tokens and write the fp16 map (what the
/// fused encoder needs); a deferred fusion engine needs the fused up pool.
struct DeferEngines {
  bool encoder = false;
  bool fusion = false;
};

/// A unit's strand tokens built on the GPU (enqueue's `device_tokens`) from a
/// 2-bit sequence that is already on the device, instead of uploaded from the
/// host: packed contig k is the bases [base[k], base[k] + len[k]) of
/// `seq2bit`, its forward strand (fwd[k] != 0) or its reverse complement,
/// back to back in packed order -- the `tokens` enqueue would otherwise take
/// (A 2, C 3, G 4, T / U 5, any other byte 1). The device buffers must stay
/// unchanged until the unit is collected.
struct DeviceTokens {
  /// 2 bits per base: base p in byte p / 4, bits (3 - p % 4) * 2; A 0, C 1,
  /// G 2, T / U 3 (any other byte: n_mask marks it)
  const uint8_t *seq2bit = nullptr;
  /// per base: nonzero = a byte outside ACGTUacgtu; null = none in the batch
  const uint8_t *n_mask = nullptr;
  std::vector<int64_t> base; // per packed contig: its first base in seq2bit
  std::vector<int32_t> len;
  std::vector<uint8_t> fwd;
};

/**
 * Contig-wide single-pass scorer: encodes each contig's non-coding towers once
 * (encoder engine, halo-tiled + clipped at contig ends to match
 * encode_contig_noncoding), then slices per-ORF feature windows and runs the
 * fusion engine. Reproduces
 * gene_finder.inference.single_pass.score_orfs_single_pass.
 *
 * Holds two TensorRT engines (encoder + fusion) and reusable device buffers.
 * Tokens/ORF coordinates are in the coordinate frame of the supplied strand
 * token array (caller scores the forward and reverse-complement arrays
 * separately, as the Python path does).
 */
class SinglePassScorer {
public:
  SinglePassScorer(const std::string &encoder_engine_path,
                   const std::string &fusion_engine_path,
                   const SinglePassGeometry &geo, int device_id = 0,
                   size_t map_budget_bytes = kSinglePassMapBudgetBytes,
                   DeferEngines defer = {});
  ~SinglePassScorer();

  SinglePassScorer(const SinglePassScorer &) = delete;
  SinglePassScorer &operator=(const SinglePassScorer &) = delete;

  const SinglePassGeometry &geometry() const;

  // Encoder execution contexts for packed units (PipelineConfig::
  // sp_encoder_streams; 0 = $DGF_SP_ENC_STREAMS, else 4; 1 = serial; an
  // explicit value wins over the env). Takes effect only
  // before the first packed unit (the contexts are created lazily then).
  void set_encoder_streams(int n);

  /**
   * Segment-masked encoder (sidecar ``encoder_masked``): an encoder engine
   * that zeroes every block's output at sentinel-token positions, so many
   * small contig windows packed as [gap][win][gap][win]...[gap] (gap >= the
   * widest single conv reach) encode in ONE enqueue with exactly the per-
   * window zero padding. Used by packed units for single-tile windows of at
   * most ``max_window`` bp (DGF_SP_MASKED_MAX); larger windows and
   * unpacked contigs keep the plain engine. Needs the direct fp16 map path
   * (call after init_fused_pool); returns false (and stays off) otherwise
   * or when DGF_SP_MASKED=0.
   */
  bool init_masked_encoder(const std::string &engine_path, int sentinel,
                           int gap, int max_window);
  /**
   * Fused narrow encoder (sidecar ``encoder_fused``): every window of every
   * contig (packed or not) is encoded by one CUDA kernel computing the three
   * dilated conv blocks of a C = 4 / 8 / 16 tower in fp32, with the
   * segment-masked encoder's packing ([gap][win][gap]..., ``sentinel``
   * tokens, ``gap`` >= the widest conv reach) instead of the encoder
   * engines. Not bit-identical to TensorRT (fp32 instead of fp16
   * arithmetic: closer to the PyTorch model). Needs the scratch-map path
   * (call after init_fused_pool); returns false (and stays off) otherwise or
   * when DGF_SP_FUSED_ENC=0.
   */
  bool init_fused_encoder(const std::string &weights_path, int sentinel,
                          int gap);
  /// Fused fusion network (sidecar ``head_fused``) instead of the fusion
  /// engine, for concat-head up + start models with 4 codon features (needs
  /// the fused up pool): C <= 16 towers one fp32 kernel per candidate (file
  /// DGFH), C = 32 ... 128 the start pool, tensor-core head_proj (fp32
  /// accumulation) and an fp32 MLP kernel (DGFW). DGF_SP_FUSED_HEAD=0 keeps
  /// the engine.
  bool init_fused_head(const std::string &weights_path);
  /// Load the engines deferred at construction (DeferEngines) that the
  /// init_fused_* calls did not replace; call once after them (a no-op
  /// without deferral). Throws when a deferred encoder engine's I/O differs
  /// from what was assumed.
  void finish_init();

  /**
   * Enable the fused upstream gather+attention-pool path: upload the pool
   * constants
   * (``W_attn`` [H*C], ``b_attn`` [H], ``pos_enc`` [upstream_bp*C]) to the
   * device and allocate the ``up_preproj`` buffer. Called by the pipeline when
   * the loaded fusion engine expects ``up_preproj`` (sidecar
   * ``fused_up_pool``); the default ``fu`` path is unchanged when this is not
   * called.
   */
  void init_fused_pool(const float *W_attn, const float *b_attn,
                       const float *pos_enc);

  /**
   * Score ORFs on one contig token array.
   *
   * @param tokens  k=1 token ids for the strand array, length L.
   * @param starts  per-ORF start (0-based, inclusive) in this array.
   * @param stops   per-ORF stop  (0-based, exclusive) in this array.
   * @param fv      per-ORF feature vectors, row-major [n, n_features].
   * @return        per-ORF probability of class 1, length starts.size().
   */
  // tokens are int8 (values 0..vocab): the host uploads 1 byte/base and the
  // encoder's int64 x_tokens is filled on-device (expand_tokens_i8_to_i64),
  // cutting the token H2D 8x. Lossless.
  std::vector<float> score_contig(const std::vector<int8_t> &tokens,
                                  const std::vector<int32_t> &starts,
                                  const std::vector<int32_t> &stops,
                                  const std::vector<float> &fv);
  // same, with the start-sorted order precomputed by the
  // caller (e.g. on a prefetch thread). Must equal sort_by_start(starts).
  std::vector<float> score_contig(const std::vector<int8_t> &tokens,
                                  const std::vector<int32_t> &starts,
                                  const std::vector<int32_t> &stops,
                                  const std::vector<float> &fv,
                                  const std::vector<int> *presorted_order);
  static std::vector<int> sort_by_start(const std::vector<int32_t> &starts);
  // score several contigs (same strand orientation)
  // concatenated in one array. contig_offsets [k+1] delimit them; orf_clo /
  // orf_chi give each ORF's own contig [lo, hi) in packed coords. The encoder
  // clips every tile to its contig and the pool treats rows outside the ORF's
  // contig as invalid, so scores equal per-contig score_contig.
  std::vector<float> score_packed(
      const std::vector<int8_t> &tokens, const std::vector<int> &contig_offsets,
      const std::vector<int32_t> &starts, const std::vector<int32_t> &stops,
      const std::vector<int32_t> &orf_clo, const std::vector<int32_t> &orf_chi,
      const std::vector<float> &fv, const std::vector<int> *presorted_order);
  // Asynchronous form of score_contig / score_packed (coffs, orf_clo, orf_chi
  // null for a single contig): queues the unit's GPU work and returns; at most
  // two units are in flight. collect() waits for the oldest queued unit and
  // returns its scores (input order); the unit leaves the queue only once its
  // work has completed. The input vectors are staged before
  // enqueue returns, except *presorted_order, which must stay alive and
  // unchanged until that unit is collected. Lets the caller queue unit k+1
  // before waiting for unit k, so the GPU does not idle across the host-side
  // unit turnaround.
  // device_tokens: build the strand tokens on the GPU (DeviceTokens; tokens
  // must then be empty).
  void enqueue(const std::vector<int8_t> &tokens,
               const std::vector<int32_t> &starts,
               const std::vector<int32_t> &stops, const std::vector<float> &fv,
               const std::vector<int> *presorted_order,
               const std::vector<int> *contig_offsets = nullptr,
               const std::vector<int32_t> *orf_clo = nullptr,
               const std::vector<int32_t> *orf_chi = nullptr,
               const DeviceTokens *device_tokens = nullptr);
  std::vector<float> collect();
  // Optional head start for the next unit (nothing queued): uploads one
  // contig's strand tokens (L bases at `tokens`) and encodes its non-coding
  // maps now, while the host still builds the unit (coords, sort). The next
  // enqueue reuses that work when it is the same single-contig unit (same
  // token buffer and length, one encoder segment over the same range, as
  // min_start / max_stop give it) and otherwise redoes it -- the scores are
  // identical either way. The buffer must stay alive and unchanged until that
  // enqueue or clear_pre_encode(). Returns false when it does not apply.
  bool pre_encode(const int8_t *tokens, int L, int min_start, int max_stop);
  // Forget a pre_encode() the next enqueue will not consume (waits for it).
  void clear_pre_encode() noexcept;
  // Error path: drain every stream and drop the queued units without reading
  // their scores (their presorted_order may already be gone).
  void discard_inflight() noexcept;
  // Pre-size both unit slots' pinned staging for units of up to max_tokens
  // bases and max_orfs candidates (packed or not), so that no slot regrows
  // (freeing pinned memory synchronizes the device) while a unit is in flight.
  // Call with nothing queued. pinned = false: the next units upload straight
  // from the caller's (pageable) vectors instead (few-unit batches). It also
  // pre-sizes the per-unit device buffers (tokens, candidates, scores, GC
  // scratch, packed bounds, and the feature map for one full segment), so the
  // queued units never regrow them mid-batch (each regrowth drained the queue:
  // sync + cudaFree, which also synchronizes the device).
  void reserve_units(size_t max_tokens, size_t max_orfs, bool pinned = true,
                     bool packed = false);
  bool packing_supported() const;
  // Device bytes the parallel encoder workers hold (0 before the first packed
  // unit created them, or when serial).
  int64_t encoder_worker_bytes() const;
  // Estimate of encoder_worker_bytes() once the workers exist, available
  // right after construction (for VRAM sizing of concurrent pipelines).
  int64_t encoder_worker_bytes_estimate() const;

private:
  // The scorer's engines, buffers and steps (src/single_pass_internal.hpp).
  class Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace dgf

#endif // DGF_SINGLE_PASS_HPP
