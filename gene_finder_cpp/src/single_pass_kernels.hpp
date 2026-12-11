// Private: the single-pass scorer's kernel launchers
// (src/single_pass_kernels.cu), used by src/single_pass*.cpp.
#ifndef DGF_SRC_SINGLE_PASS_KERNELS_HPP
#define DGF_SRC_SINGLE_PASS_KERNELS_HPP

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace dgf {

/**
 * Device-side slice+zero-pad gather of a non-coding feature window out of a
 * stitched per-contig feature map. For each ORF n and window position p:
 *   src = win_lo[n] + p;  out[n,p,:] = (0<=src<L) ? map[src,:] : 0;
 *   mask[n,p] = (0<=src<L) ? 1 : 0
 * ``win_lo[n]`` is ``start_n - upstream_bp`` (upstream) or ``stop_n``
 * (downstream). ``out``/``mask`` are written as fp32 (out_fp16=false) or fp16
 * (out_fp16=true) to match the fusion engine's non-coding input dtype.
 * Implemented in single_pass_kernels.cu.
 */
void slice_pad_gather(const float *map, int L, int C, const int *win_lo, int n,
                      int win_len, void *out, void *mask, bool out_fp16,
                      cudaStream_t stream);

// Constant Bpos[j][h] = pos_enc[j]*W_attn[h] + b[h] for the amortized pool
// (computed once at init).
void project_pos_attn(const float *pos_enc, int up_w, int C, int H,
                      const float *W_attn, const float *b_attn, float *d_Bpos,
                      cudaStream_t stream);
// Map build + pooling + per-batch inputs (single_pass_kernels.cu): fused
// fp16 cast + projection (cast_project_f16), projection only for direct
// writes (project_rows_f16), the pool (pool_amortized_reg), codon-GC features
// from a prefix count (codon_gc_features_prefix), int8 -> int32 tokens,
// batch builder.
void cast_project_f16(const void *src, bool src_fp16, __half *map16, int nrows,
                      int C, int H, const float *W_attn, float *A_out,
                      cudaStream_t stream);
size_t gc_prefix_scratch_bytes(int L);
void codon_gc_features_prefix(const int *starts, const int *stops,
                              const signed char *tokens, int n, int nf, int L,
                              float *fv_full, void *scratch,
                              size_t scratch_bytes, cudaStream_t stream);
// A unit's int8 strand tokens from the 2-bit sequence (DeviceTokens): per
// packed contig k, tab[k] = first base, tab[G + k] = packed start (ascending,
// tab[G] = 0), tab[2G + k] = length * 2 + forward; out[0, L).
void build_unit_tokens(const uint8_t *seq2bit, const uint8_t *n_mask,
                       const int64_t *tab, int G, int L, signed char *out,
                       cudaStream_t stream);

void expand_tokens_i8_to_i32(const signed char *in, int32_t *out, int n,
                             cudaStream_t stream);
void build_batch_inputs_i8(const int *starts, const int *stops,
                           const int *order, const signed char *tokens,
                           const float *fv_full, int base, int nb, int map_lo,
                           int up, int head, int tail, int nf, int L,
                           int *winlo_up, int *winlo_dn, int64_t *xs,
                           int64_t *xe, float *fvb, cudaStream_t stream,
                           const int *clo = nullptr, const int *chi = nullptr,
                           int *vlo = nullptr, int *vhi = nullptr);
bool project_rows_f16(const __half *map, int nrows, int C, int H,
                      const float *W_attn, float *A_out, cudaStream_t stream,
                      const int *iv_lo = nullptr, const int *iv_pre = nullptr,
                      int n_iv = 0);
bool pool_amortized_reg(const __half *map, int map_len, int C, int up_w, int H,
                        const int *win_lo, int n, const float *A,
                        const float *pos_enc, const float *Bpos, __half *out,
                        cudaStream_t stream, const int *vlo = nullptr,
                        const int *vhi = nullptr);

// Segment-masked encoder (sidecar "encoder_masked"): pack windows
// (src[k] .. +len[k] of tok) into a sentinel-gapped buffer at dst[k], and copy
// each window's output rows back to map rows row0[k] (C % 8 == 0).
void masked_pack_tokens(const int32_t *tok, const int *src, const int *dst,
                        const int *len, int nwin, int total, int sentinel,
                        int32_t *out, cudaStream_t stream);
void masked_unpack_rows(const __half *in, const int *dst, const int *len,
                        const int *row0, int nwin, int total, int C,
                        __half *map, cudaStream_t stream);
// Scratch-map variant (towers narrower than the direct-write map): copy each
// window's valid rows and write their amortized-pool A rows (project_rows'
// fma chain -> the A of cast_project). C % 4 == 0 (C % 8: 16 B vectors;
// C = 4: the linear 8 B rows), H in {4, 8}.
bool masked_unpack_project(const __half *in, const int *dst, const int *len,
                           const int *row0, int nwin, int total, int C, int H,
                           const float *W_attn, __half *map, float *A,
                           cudaStream_t stream);

// Widen int8 tokens (uploaded 1 byte/base) to the encoder's int64 x_tokens
// on-device. Lossless; cuts the per-contig token H2D 8x.
void expand_tokens_i8_to_i64(const signed char *in, int64_t *out, int n,
                             cudaStream_t stream);

} // namespace dgf

#endif // DGF_SRC_SINGLE_PASS_KERNELS_HPP
