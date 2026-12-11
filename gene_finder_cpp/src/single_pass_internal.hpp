// Private to the SinglePassScorer translation units (src/single_pass.cpp,
// src/single_pass_encoder.cpp): the scorer's state and steps. The public
// class (dgf/single_pass.hpp) forwards to it.
#ifndef DGF_SRC_SINGLE_PASS_INTERNAL_HPP
#define DGF_SRC_SINGLE_PASS_INTERNAL_HPP

#include <array>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <deque>
#include <string>
#include <vector>

#include "dgf/device_buffer.hpp"
#include "dgf/single_pass.hpp"
#include "dgf/trt_loader.hpp" // TrtPtr

// Forward declarations for TensorRT types
namespace nvinfer1 {
class ICudaEngine;
class IExecutionContext;
class IRuntime;
} // namespace nvinfer1

namespace dgf {

class SinglePassScorer::Impl {
public:
  Impl(const std::string &encoder_engine_path,
       const std::string &fusion_engine_path, const SinglePassGeometry &geo,
       int device_id, size_t map_budget_bytes, DeferEngines defer);
  ~Impl();
  Impl(const Impl &) = delete;
  Impl &operator=(const Impl &) = delete;

  // The public API's work (see dgf/single_pass.hpp).
  bool init_masked_encoder(const std::string &engine_path, int sentinel,
                           int gap, int max_window);
  bool init_fused_encoder(const std::string &weights_path, int sentinel,
                          int gap);
  bool init_fused_head(const std::string &weights_path);
  void init_fused_pool(const float *W_attn, const float *b_attn,
                       const float *pos_enc);
  std::vector<float> score_contig(const std::vector<int8_t> &tokens,
                                  const std::vector<int32_t> &starts,
                                  const std::vector<int32_t> &stops,
                                  const std::vector<float> &fv,
                                  const std::vector<int> *presorted_order);
  std::vector<float> score_packed(
      const std::vector<int8_t> &tokens, const std::vector<int> &contig_offsets,
      const std::vector<int32_t> &starts, const std::vector<int32_t> &stops,
      const std::vector<int32_t> &orf_clo, const std::vector<int32_t> &orf_chi,
      const std::vector<float> &fv, const std::vector<int> *presorted_order);
  void enqueue(const std::vector<int8_t> &tokens,
               const std::vector<int32_t> &starts,
               const std::vector<int32_t> &stops, const std::vector<float> &fv,
               const std::vector<int> *presorted_order,
               const std::vector<int> *contig_offsets,
               const std::vector<int32_t> *orf_clo,
               const std::vector<int32_t> *orf_chi,
               const DeviceTokens *device_tokens = nullptr);
  std::vector<float> collect();
  void discard_inflight() noexcept;
  bool pre_encode(const int8_t *tokens, int L, int min_start, int max_stop);
  void clear_pre_encode() noexcept;
  void reserve_units(size_t max_tokens, size_t max_orfs, bool pinned,
                     bool packed);
  bool packing_supported() const {
    return geo_.fused_up_pool && !geo_.use_downstream;
  }

  // Drains the streams, then releases the TensorRT objects in dependency
  // order (destructor; a constructor that throws). The buffers, streams and
  // events free themselves afterwards.
  void release() noexcept;

  SinglePassGeometry geo_;

  // released explicitly, in dependency order, by release()
  TrtPtr<nvinfer1::IRuntime> runtime_;
  TrtPtr<nvinfer1::ICudaEngine> enc_engine_;
  TrtPtr<nvinfer1::IExecutionContext> enc_ctx_;
  TrtPtr<nvinfer1::ICudaEngine> fus_engine_;
  TrtPtr<nvinfer1::IExecutionContext> fus_ctx_;
  // Batch size the fusion context's input shapes were last set for (-1 =
  // none): within a segment only the last batch differs, so setInputShape
  // runs only when the batch size changes (fus_ctx_ is used by this scorer's
  // thread only).
  int fus_shape_nb_ = -1;
  // Set the fusion engine's input shapes (when nb changed) and tensor
  // addresses for a batch of nb candidates, binding only the inputs the
  // active towers produce.
  void bind_fusion_inputs(int nb);

  CudaStream stream_;

  // Bounds the per-segment feature map so arbitrarily long contigs are
  // processed in position-sorted segments (see enqueue_unit) without OOM.
  size_t map_budget_bytes_;

  // Encode the non-coding feature maps for contig positions [lo, hi) into
  // d_map_up_ / d_map_down_ (local index p-lo). Halo-tiled; each tile clips its
  // input to the contig [0,L) so interior/edge features match
  // encode_contig_noncoding exactly. Used per segment by enqueue_unit and
  // pre_encode.
  void encode_range(const void *d_tokens, int L, int lo, int hi,
                    const std::vector<int> *coffs = nullptr);
  // encode_range's steps: the masked-encoder pieces (removed from `pieces`),
  // the parallel set (removed from `pieces`, returned), its encode on this
  // thread + the workers, the serial tiles, the direct map's A projection.
  void take_masked(const void *d_tokens, int lo,
                   std::vector<std::array<int, 4>> &pieces);
  std::vector<std::array<int, 4>>
  take_parallel(std::vector<std::array<int, 4>> &pieces, bool packed);
  void run_parallel(const void *d_tokens, int lo,
                    const std::vector<std::array<int, 4>> &small);
  void encode_tiles_serial(const void *d_tokens, int lo,
                           const std::vector<std::array<int, 4>> &pieces);
  void finish_projection(int map_len);
  // the segment's pool rows (set by enqueue_unit around encode_range): the
  // projection covers only them; empty = every map row
  std::vector<int> proj_iv_lo_, proj_iv_pre_;
  bool proj_sel_ = false;
  DeviceBuffer<int> d_proj_iv_;
  // Parallel encoder enqueue for packed units (direct_map_ only): the many
  // small single-tile contig pieces of a fragmented assembly are launch-bound
  // (one TRT setInputShape + enqueue per contig), so they are spread over
  // extra execution contexts, each on its own stream + host thread. Same
  // engine, same shapes, disjoint map rows -> bit-identical maps.
  // DGF_SP_ENC_STREAMS=<n> (the auto count, default 4; <= 1 = serial; an
  // explicit sp_encoder_streams wins), DGF_SP_ENC_SMALL=<bp>
  // (largest single-tile window that takes the parallel path, default: tile).
  // Worker contexts own user-managed activation memory sized for windows of
  // up to enc_worker_max_ bp (DGF_SP_ENC_WORKER_BP, default 65536 + 2 halo;
  // less than the static context's max-profile memory): larger windows of the
  // parallel set run on this thread's (static) context. TRT 10.8 lays a
  // user-managed context's activations out for the max-profile shape after
  // every setInputShape unless updateDeviceMemorySizeForShapes() is called
  // again -- so the workers call it after every shape change (otherwise it
  // overruns a small buffer and gives wrong outputs under concurrency).
  struct EncWorker {
    CudaStream stream;
    CudaEvent done;
    DeviceBuffer<char> mem;   // user-managed activation memory
    int64_t mem_size = 0;     // bytes
    DeviceBuffer<__half> out; // scratch-map path: fp16 encoder output window
    int64_t out_size = 0;     // bytes
    // declared last, so released before its activation memory
    TrtPtr<nvinfer1::IExecutionContext> ctx;
  };
  // Parallel encoder enqueues: direct-write map, or the scratch path (each
  // worker encodes into its own window buffer, then cast_project_f16 casts +
  // projects the valid rows into the map on the worker's stream).
  bool enc_workers_ok() const {
    return direct_map_ ||
           (fuse_cast_project_ && enc_out_fp16_ && !geo_.use_downstream);
  }
  std::vector<EncWorker> enc_workers_;
  CudaEvent enc_start_ev_;
  int enc_small_max_ = 0;
  int enc_worker_max_ = 0;

  int64_t encoder_worker_bytes() const {
    int64_t b = 0;
    for (const auto &w : enc_workers_)
      b += w.mem_size + w.out_size;
    return b;
  }
  int64_t encoder_worker_bytes_estimate() const;
  bool enc_workers_init_ = false;
  void init_enc_workers();
  int enc_streams_req_ = 0; // set_encoder_streams (0 = default 4)
  // segment-masked encoder (init_masked_encoder)
  TrtPtr<nvinfer1::ICudaEngine> mk_engine_;
  TrtPtr<nvinfer1::IExecutionContext> mk_ctx_;
  std::string mk_path_; // set by init_masked_encoder; engine loaded lazily
  void ensure_masked_encoder();
  int mk_sentinel_ = 7, mk_gap_ = 64, mk_max_len_ = 0, mk_max_window_ = 0;
  DeviceBuffer<int32_t> d_mk_tokens_; // [mk_max_len_] gapped token buffer
  DeviceBuffer<__half> d_mk_out_;     // [mk_max_len_ * C] gapped output rows
  DeviceBuffer<int> d_mk_tab_; // per encode_range: src/dst/len/row0 tables
  long long mk_windows_ = 0, mk_batches_ = 0; // DGF_SP_PROFILE counters
  // fused narrow encoder (init_fused_encoder): weights on the device; when on,
  // the masked path runs fusedenc::launch_packed for every window (no masked
  // engine)
  DeviceBuffer<float> d_fe_w_;
  bool fe_on_ = false;
  // fused fusion network (init_fused_head): weights on the device
  DeviceBuffer<float> d_fh_w_;
  bool fh_on_ = false;
  // fusion batch with the fused head (narrow: one thread per candidate;
  // wide: the tail's blocks of 32)
  static constexpr int kNarrowHeadBatch = 65536, kWideHeadBatch = 16384;
  // wide fused head (DGFW): fp16 head_proj weights, start_preproj and z
  // scratch
  DeviceBuffer<__half> d_fh_w16_, d_fh_sp_;
  DeviceBuffer<float> d_fh_z_;
  bool fh_wide_ = false;
  // engines not loaded yet (DeferEngines; finish_init) and their paths
  DeferEngines defer_;
  std::string enc_path_, fus_path_;
  void finish_init();
  void ensure_mk_capacity(int len);
  // encode the given single-tile pieces {sub_lo, sub_hi, ca, cb} with the
  // masked engine on stream_ (windows clipped exactly as the serial path)
  void encode_masked(const void *d_tokens, int lo,
                     const std::vector<std::array<int, 4>> &pcs);
  // One queued scoring unit: pinned input staging + pinned score D2H target,
  // its completion event, and the start-sorted order for the scatter.
  struct UnitSlot {
    CudaEvent done;
    PinnedBuffer<char> h_in;      // pinned input staging
    PinnedBuffer<float> h_scores; // pinned D2H target (sorted order)
    int n = 0;
    std::vector<int> order_store;
    const std::vector<int> *order = nullptr;
  };
  UnitSlot slots_[2];
  bool pinned_stage_ = true; // see reserve_units
  std::deque<int> inflight_; // slot indices, oldest first
  int next_slot_ = 0;
  // pre_encode(): the unit whose tokens are on the device and whose map
  // [lo, hi) is encoded (L < 0: none)
  struct PreEncoded {
    const int8_t *tok = nullptr;
    int L = -1, lo = 0, hi = 0;
  } pre_;
  // Called before freeing / regrowing a device buffer the queued units may
  // still read (all GPU work is on stream_).
  void sync_inflight();
  // Grow-only device buffers (each drains the queue first when it regrows).
  void grow_map(size_t map_len);
  void grow_tokens(size_t L);
  void grow_ncand(size_t n);
  void grow_gc_scratch(size_t bytes);
  void grow_scores_all(size_t n);
  void grow_orf_bounds(size_t n);
  // Positions per encoder segment (the map budget; see enqueue_impl).
  long segment_max_pos() const;
  // enqueue_unit + error handling: if queuing a unit throws, the work it had
  // already issued (stream_, the encoder workers' streams) is drained before
  // the exception leaves, so no kernel still reads / writes buffers the
  // caller may free or reuse.
  void enqueue_impl(
      const std::vector<int8_t> &tokens, const std::vector<int32_t> &starts,
      const std::vector<int32_t> &stops, const std::vector<float> &fv,
      const std::vector<int> *presorted_order, const std::vector<int> *coffs,
      const std::vector<int32_t> *orf_clo, const std::vector<int32_t> *orf_chi);
  void enqueue_unit(
      const std::vector<int8_t> &tokens, const std::vector<int32_t> &starts,
      const std::vector<int32_t> &stops, const std::vector<float> &fv,
      const std::vector<int> *presorted_order, const std::vector<int> *coffs,
      const std::vector<int32_t> *orf_clo, const std::vector<int32_t> *orf_chi);
  // Synchronize every stream this scorer issues work on; errors ignored.
  void drain_streams() noexcept;
  // enqueue_unit's steps. UnitGeo: the active towers and their window sizes
  // (up / head / tail 0 when the tower is absent); UnitSrc: the host sources
  // of a unit's uploads (the caller's vectors, or their pinned copies).
  struct UnitGeo {
    bool use_up, use_dn, dev_feat, fused;
    int C, dn, up, head, tail, nf;
  };
  struct UnitSrc {
    const void *tok, *st, *sp, *ord, *fv, *lo, *hi;
  };
  UnitGeo unit_geo() const;
  UnitSrc stage_inputs(
      UnitSlot &slot, const UnitGeo &g, const std::vector<int8_t> &tokens,
      const std::vector<int32_t> &starts, const std::vector<int32_t> &stops,
      const std::vector<float> &fv, const std::vector<int> &order,
      const std::vector<int> *coffs, const std::vector<int32_t> *orf_clo,
      const std::vector<int32_t> *orf_chi);
  // Token + candidate uploads (and the device codon-GC features); returns the
  // encoder's token input.
  const void *upload_unit(UnitSlot &slot, const UnitGeo &g, const UnitSrc &src,
                          int L, int n, bool packed,
                          bool tokens_on_device = false);
  // enqueue's device_tokens for the unit being enqueued (null: host tokens)
  // and its contig table on the device ([base | packed start | len * 2 +
  // fwd] per contig, int64; rewritten on stream_ per unit)
  const DeviceTokens *cur_dtok_ = nullptr;
  std::vector<int64_t> h_dtok_tab_;
  DeviceBuffer<int64_t> d_dtok_tab_;
  // The start-sorted segment [si, return) whose map [map_lo, map_hi) fits
  // max_pos positions.
  static int next_segment(const std::vector<int32_t> &starts,
                          const std::vector<int32_t> &stops,
                          const std::vector<int> &order, int si, int n, int up,
                          int dn, long max_pos, int L, int &map_lo,
                          int &map_hi);
  // One fusion batch of nb sorted candidates from `base`: inputs, pool /
  // gather, fusion engine, scores into d_scores_all_.
  void score_fusion_batch(const UnitGeo &g, int base, int nb, int map_lo,
                          int map_len, int L, bool packed);
  // The scores D2H + completion event; the slot joins the in-flight queue.
  void finish_unit(UnitSlot &slot, int slot_id, int n);
  DeviceBuffer<int> d_orf_clo_, d_orf_chi_; // packed: per-ORF bounds
  DeviceBuffer<int> d_vlo_, d_vhi_;         // per-batch local bounds

  // Device buffers (grown on demand, exactly; each group's capacity is set
  // only once all of its allocations succeeded)
  // encoder x_tokens (int64), filled on-device from d_tokens_i8_
  DeviceBuffer<int64_t> d_tokens_;
  // int8 upload buffer (1 byte/base) - 8x smaller token H2D
  DeviceBuffer<signed char> d_tokens_i8_;
  size_t d_tokens_cap_ = 0;
  void *d_map_up_ =
      nullptr; // fp32, or fp16 when geo.fp16_map (upstream contig feature map)
  DeviceBuffer<float> d_map_down_;
  size_t d_map_cap_ = 0; // in elements, per map
  DeviceBuffer<float> d_enc_up_;
  DeviceBuffer<float> d_enc_down_; // encoder output scratch [tile * C]
  // Fusion I/O. The gathered non-coding windows (fu/fd) + masks (mu/md) are
  // fp32 by default (exact, bit-parity), or fp16 when the loaded fusion engine
  // declares fp16 non-coding inputs (opt-in: removes the input reformat +
  // halves that HBM footprint, at ~fp16 precision). Auto-detected from the
  // engine at load (`fu_fp16_`); the buffers are typeless (bytes) and the
  // gather/allocation pick the dtype. Coding tokens (xs/xe) stay int64 and
  // features (fv) stay fp32.
  bool fu_fp16_ = false;
  DeviceBuffer<char> d_fu_, d_fd_, d_mu_, d_md_;
  DeviceBuffer<int64_t> d_xs_, d_xe_;
  DeviceBuffer<float> d_fv_;
  DeviceBuffer<float> d_logits_;
  DeviceBuffer<float> d_scores_all_; // [n] sorted-order scores
  bool fuse_cast_project_ = false;   // fused up pool: fp16 map + A rows
                                     // (scratch path: cast_project_f16)
  bool enc_out_fp16_ = false;        // encoder engine emits fp16 feat_up
  bool enc_in_i32_ = false;          // encoder engine takes int32 x_tokens
  DeviceBuffer<int32_t> d_tokens_i32_;
  DeviceBuffer<char> d_gc_scratch_; // codon_gc_features_prefix scratch
  bool direct_map_ = false;         // encoder writes straight into the fp16 map
  DeviceBuffer<char> d_map_up_base_; // allocation base (map has halo-row pads)
  DeviceBuffer<__half> d_halo_save_; // [halo * C] rows saved across a tile
  DeviceBuffer<int> d_winlo_;
  DeviceBuffer<int> d_winlo_dn_; // downstream window offsets (built with the
                                 // upstream ones)
  // Per-batch inputs are built on the GPU from these, uploaded once per unit:
  DeviceBuffer<int> d_starts_, d_stops_, d_order_;
  DeviceBuffer<float> d_fv_full_;
  size_t d_ncand_cap_ =
      0; // capacity (in candidates) of d_starts_/d_stops_/d_order_/d_fv_full_

  // Fused upstream attention-pool path (enabled via init_fused_pool): device
  // constants for pool_amortized_reg + the pre-head_proj output the fused
  // fusion engine consumes.
  DeviceBuffer<float> d_W_attn_;      // [pool_heads * tower_dim]
  std::vector<float> h_W_attn_;       // host copy (fused encoder argument)
  DeviceBuffer<float> d_b_attn_;      // [pool_heads]
  DeviceBuffer<float> d_pos_enc_;     // [upstream_bp * tower_dim]
  DeviceBuffer<__half> d_up_preproj_; // [fusion_batch * pool_heads * tower_dim]
  // geo.amortized_pool: precomputed constants for the amortized
  // upstream pool.
  DeviceBuffer<float>
      d_Bpos_; // [upstream_bp * pool_heads]  (constant, filled at init)
  DeviceBuffer<float> d_A_scratch_; // [tile * pool_heads]  (A[q]=map*W^T over
                                    // the contig, per segment)

  void load_engines(const std::string &enc_path, const std::string &fus_path);
  void allocate_fusion_buffers();
};

} // namespace dgf

#endif // DGF_SRC_SINGLE_PASS_INTERNAL_HPP
