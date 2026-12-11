#include "dgf/cuda_utils.hpp"
#include "dgf/env.hpp"
#include "dgf/single_pass.hpp"
#include "single_pass_kernels.hpp"

#include <algorithm>
#include <cstdlib>
#include <map>
#include <mutex>
#include <type_traits>
#include <utility>

#include <cub/cub.cuh>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace dgf {

// Bpos[j,h] = sum_c pos_enc[j,c]*W_attn[h,c] + b[h] (constant; computed once at
// init).
__global__ void project_pos_attn_kernel(const float *__restrict__ pos_enc,
                                        int up_w, int C, int H,
                                        const float *__restrict__ W_attn,
                                        const float *__restrict__ b,
                                        float *__restrict__ Bpos) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= up_w * H)
    return;
  int j = i / H, h = i % H;
  float a = 0.0f;
  const float *wr = W_attn + (size_t)h * C;
  const float *pj = pos_enc + (size_t)j * C;
  for (int c = 0; c < C; ++c)
    a += pj[c] * wr[c];
  Bpos[i] = a + b[h];
}

// Precompute constant Bpos (once, at init). d_Bpos must be [up_w * H].
void project_pos_attn(const float *pos_enc, int up_w, int C, int H,
                      const float *W_attn, const float *b_attn, float *d_Bpos,
                      cudaStream_t stream) {
  int total = up_w * H;
  project_pos_attn_kernel<<<(total + 127) / 128, 128, 0, stream>>>(
      pos_enc, up_w, C, H, W_attn, b_attn, d_Bpos);
  CHECK_CUDA_KERNEL();
}

// Store a float into the output buffer as either fp32 or fp16, so one kernel
// serves both the exact fp32-I/O fusion engine and the opt-in fp16-I/O engine.
__device__ inline void spg_store(float *p, float v) { *p = v; }
__device__ inline void spg_store(__half *p, float v) { *p = __float2half(v); }

// One thread per (orf, position): copies C channels from the contig feature map
// (zero-padding off-contig) and writes the validity mask. C is small (16-256),
// so the per-thread channel loop is cheap and keeps the launch simple. T =
// float for the exact path, __half for the fp16 path (fp16 removes the fusion
// input reformat and halves the gathered window's HBM footprint; the map holds
// fp16-precision encoder features so the cast is near-lossless).
template <typename T>
__global__ void slice_pad_gather_kernel(const float *__restrict__ map, int L,
                                        int C, const int *__restrict__ win_lo,
                                        int n, int win_len, T *__restrict__ out,
                                        T *__restrict__ mask) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = n * win_len;
  if (idx >= total)
    return;
  int orf = idx / win_len;
  int p = idx % win_len;
  int src = win_lo[orf] + p;
  bool valid = (src >= 0 && src < L);
  spg_store(&mask[orf * win_len + p], valid ? 1.0f : 0.0f);
  T *dst = out + static_cast<size_t>(idx) * C;
  if (valid) {
    const float *srcp = map + static_cast<size_t>(src) * C;
    for (int c = 0; c < C; ++c)
      spg_store(&dst[c], srcp[c]);
  } else {
    for (int c = 0; c < C; ++c)
      spg_store(&dst[c], 0.0f);
  }
}

void slice_pad_gather(const float *map, int L, int C, const int *win_lo, int n,
                      int win_len, void *out, void *mask, bool out_fp16,
                      cudaStream_t stream) {
  if (n == 0 || win_len == 0)
    return;
  const int total = n * win_len;
  const unsigned blocks = grid_blocks(total);
  const int threads = kTpb;
  if (out_fp16) {
    slice_pad_gather_kernel<__half><<<blocks, threads, 0, stream>>>(
        map, L, C, win_lo, n, win_len, static_cast<__half *>(out),
        static_cast<__half *>(mask));
    CHECK_CUDA_KERNEL();
  } else {
    slice_pad_gather_kernel<float><<<blocks, threads, 0, stream>>>(
        map, L, C, win_lo, n, win_len, static_cast<float *>(out),
        static_cast<float *>(mask));
    CHECK_CUDA_KERNEL();
  }
}

// ---------------------------------------------------------------------------
// Optimised kernels (exact re-implementations, bit-identical outputs).
// ---------------------------------------------------------------------------

// Fused fp32->fp16 map cast + amortized-pool projection. For each valid
// encoder-output row q: map16[q,:] = half(src[q,:]) and
// A[q,h] = sum_c float(map16[q,c]) * W[h,c] (sequential-c fma chain), so the
// map is read once from the encoder output instead of a cast pass plus a
// separate projection pass.
// Block = CP_ROWS rows; rows staged in smem as the fp16-rounded float values.
constexpr int CP_ROWS = 32;
__device__ __forceinline__ __half to_half(float v) { return __float2half(v); }
__device__ __forceinline__ __half to_half(__half v) { return v; }
template <typename SrcT>
__global__ void cast_project_kernel(const SrcT *__restrict__ src,
                                    __half *__restrict__ map16, int nrows,
                                    int C, int H, const float *__restrict__ W,
                                    float *__restrict__ A) {
  extern __shared__ float cp_smem[];
  float *xs = cp_smem;                             // [CP_ROWS][C+1]
  float *ws = cp_smem + (size_t)CP_ROWS * (C + 1); // [H][C+1]
  const int r0 = blockIdx.x * CP_ROWS;
  const int nr = min(CP_ROWS, nrows - r0);
  for (int k = threadIdx.x; k < H * C; k += blockDim.x)
    ws[(k / C) * (C + 1) + (k % C)] = W[k];
  // coalesced row load + cast + store (each element touched once). fp16 source
  // with C % 8 == 0 (16 B-aligned rows): 16 B vector copies.
  if (sizeof(SrcT) == 2 && (C & 7) == 0) {
    const int nvec = nr * C / 8;
    const uint4 *sv = reinterpret_cast<const uint4 *>(src + (size_t)r0 * C);
    uint4 *dv =
        map16 ? reinterpret_cast<uint4 *>(map16 + (size_t)r0 * C) : nullptr;
    for (int k = threadIdx.x; k < nvec; k += blockDim.x) {
      const uint4 u = sv[k];
      if (map16)
        dv[k] = u;
      const __half2 *h2 = reinterpret_cast<const __half2 *>(&u);
      const int e = k * 8, r = e / C, c = e % C;
      float *xr = xs + r * (C + 1) + c;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float2 f = __half22float2(h2[q]);
        xr[2 * q] = f.x;
        xr[2 * q + 1] = f.y;
      }
    }
  } else
    for (int k = threadIdx.x; k < nr * C; k += blockDim.x) {
      const int r = k / C, c = k % C;
      const size_t g = (size_t)(r0 + r) * C + c;
      const __half hv = to_half(src[g]);
      if (map16)
        map16[g] = hv;
      xs[r * (C + 1) + c] = __half2float(hv);
    }
  __syncthreads();
  for (int k = threadIdx.x; k < nr * H; k += blockDim.x) {
    const int r = k / H, h = k % H;
    const float *xr = xs + r * (C + 1);
    const float *wr = ws + h * (C + 1);
    float a = 0.0f;
    for (int c = 0; c < C; ++c)
      a += xr[c] * wr[c];
    A[(size_t)(r0 + r) * H + h] = a;
  }
}

void cast_project_f16(const void *src, bool src_fp16, __half *map16, int nrows,
                      int C, int H, const float *W_attn, float *A_out,
                      cudaStream_t stream) {
  if (nrows <= 0)
    return;
  const size_t smem = (size_t)(CP_ROWS + H) * (C + 1) * sizeof(float);
  const int blocks = (nrows + CP_ROWS - 1) / CP_ROWS;
  if (src_fp16) {
    cast_project_kernel<__half><<<blocks, kTpb, smem, stream>>>(
        static_cast<const __half *>(src), map16, nrows, C, H, W_attn, A_out);
    CHECK_CUDA_KERNEL();
  } else {
    cast_project_kernel<float><<<blocks, kTpb, smem, stream>>>(
        static_cast<const float *>(src), map16, nrows, C, H, W_attn, A_out);
    CHECK_CUDA_KERNEL();
  }
}

// Strand tokens from the 2-bit sequence: the k=1 tokens of
// NucleotideEncoder (A 2, C 3, G 4, T / U 5, any other byte 1), forward or
// reverse complement (complement code = 3 - code; the complement of a masked
// byte is 'N' -> 1). One thread per token.
__global__ void unit_tokens_kernel(const uint8_t *__restrict__ seq2bit,
                                   const uint8_t *__restrict__ n_mask,
                                   const int64_t *__restrict__ tab, int G,
                                   int L, signed char *__restrict__ out) {
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= L)
    return;
  const int64_t *start = tab + G, *lenf = tab + 2 * G;
  int lo = 0, hi = G; // last k with start[k] <= p (start[0] = 0)
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (start[mid] <= p)
      lo = mid + 1;
    else
      hi = mid;
  }
  const int k = lo - 1;
  const int64_t q = p - start[k], len = lenf[k] >> 1;
  const bool fwd = (lenf[k] & 1) != 0;
  const int64_t gp = tab[k] + (fwd ? q : len - 1 - q);
  const int code =
      (seq2bit[gp >> 2] >> ((3 - static_cast<int>(gp & 3)) * 2)) & 3;
  out[p] = static_cast<signed char>(
      n_mask != nullptr && n_mask[gp] != 0 ? 1 : (fwd ? 2 + code : 5 - code));
}

void build_unit_tokens(const uint8_t *seq2bit, const uint8_t *n_mask,
                       const int64_t *tab, int G, int L, signed char *out,
                       cudaStream_t stream) {
  if (L <= 0 || G <= 0)
    return;
  unit_tokens_kernel<<<grid_blocks(L), kTpb, 0, stream>>>(seq2bit, n_mask, tab,
                                                          G, L, out);
  CHECK_CUDA_KERNEL();
}

// Widen int8 tokens -> int32 (encoder engines exported with int32 x_tokens).
__global__ void expand_i8_to_i32_kernel(const signed char *__restrict__ in,
                                        int32_t *__restrict__ out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    out[i] = static_cast<int32_t>(in[i]);
}
void expand_tokens_i8_to_i32(const signed char *in, int32_t *out, int n,
                             cudaStream_t stream) {
  if (n == 0)
    return;
  expand_i8_to_i32_kernel<<<grid_blocks(n), kTpb, 0, stream>>>(in, out, n);
  CHECK_CUDA_KERNEL();
}

// Segment-masked encoder packing (masked encoder engine). Window k
// occupies [dst[k], dst[k]+len[k]) of the gapped buffer (dst ascending); every
// other position holds the sentinel token, which the masked engine zeroes
// after each block. One thread per buffer position, binary search over dst.
__device__ __forceinline__ int masked_find_window(const int *__restrict__ dst,
                                                  int nwin, int p) {
  int lo = 0, hi = nwin; // last k with dst[k] <= p, or -1
  while (lo < hi) {
    int mid = (lo + hi) >> 1;
    if (dst[mid] <= p)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo - 1;
}

__global__ void masked_pack_tokens_kernel(const int32_t *__restrict__ tok,
                                          const int *__restrict__ src,
                                          const int *__restrict__ dst,
                                          const int *__restrict__ len, int nwin,
                                          int total, int sentinel,
                                          int32_t *__restrict__ out) {
  int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= total)
    return;
  int k = masked_find_window(dst, nwin, p);
  int v = sentinel;
  if (k >= 0) {
    int r = p - dst[k];
    if (r < len[k])
      v = tok[src[k] + r];
  }
  out[p] = v;
}

// Copy each window's output rows (C fp16 = C/8 int4 per row) to map rows
// row0[k] .. row0[k]+len[k]. 16 B vectors; C % 8 == 0 and 16 B-aligned rows.
__global__ void masked_unpack_rows_kernel(const int4 *__restrict__ in,
                                          const int *__restrict__ dst,
                                          const int *__restrict__ len,
                                          const int *__restrict__ row0,
                                          int nwin, int total, int vpr,
                                          int4 *__restrict__ map) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long long)total * vpr)
    return;
  int p = static_cast<int>(i / vpr), v = static_cast<int>(i % vpr);
  int k = masked_find_window(dst, nwin, p);
  if (k < 0)
    return;
  int r = p - dst[k];
  if (r >= len[k])
    return;
  map[((long long)row0[k] + r) * vpr + v] = in[(long long)p * vpr + v];
}

// One thread per packed position: rows inside a window's valid range are
// copied to map row row0[k] + r and projected exactly as project_rows_kernel
// does (W staged [c][h]; per (row, h) an ascending fma chain over c).
template <int HH, int VW>
__global__ void masked_unpack_project_kernel(
    const __half *__restrict__ in, const int *__restrict__ dst,
    const int *__restrict__ len, const int *__restrict__ row0, int nwin,
    int total, int C, const float *__restrict__ W, __half *__restrict__ map,
    float *__restrict__ A) {
  // VW halves per vector: 8 (uint4, C % 8 == 0) or 4 (uint2, C % 4 == 0:
  // the linear-layout C = 4 map). Same ascending fma chain over c either way.
  using Vec = typename std::conditional<VW == 8, uint4, uint2>::type;
  extern __shared__ float sm[];
  float *wsT = sm;
  for (int k = threadIdx.x; k < HH * C; k += blockDim.x) {
    const int h = k / C, c = k % C;
    wsT[c * HH + h] = W[k];
  }
  __syncthreads();
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= total)
    return;
  const int k = masked_find_window(dst, nwin, p);
  if (k < 0)
    return;
  const int r = p - dst[k];
  if (r >= len[k])
    return;
  const long long q = (long long)row0[k] + r;
  const int vpr = C / VW;
  const Vec *src = reinterpret_cast<const Vec *>(in + (long long)p * C);
  Vec *out = reinterpret_cast<Vec *>(map + q * C);
  float acc[HH];
#pragma unroll
  for (int h = 0; h < HH; ++h)
    acc[h] = 0.0f;
  for (int v = 0; v < vpr; ++v) {
    const Vec u = src[v];
    out[v] = u;
    const __half2 *h2 = reinterpret_cast<const __half2 *>(&u);
#pragma unroll
    for (int qq = 0; qq < VW / 2; ++qq) {
      const float2 f = __half22float2(h2[qq]);
      const float x2[2] = {f.x, f.y};
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const float *w = wsT + (size_t)(v * VW + 2 * qq + e) * HH;
#pragma unroll
        for (int h = 0; h < HH; ++h)
          acc[h] += x2[e] * w[h];
      }
    }
  }
  float *o = A + q * HH;
#pragma unroll
  for (int h = 0; h < HH; ++h)
    o[h] = acc[h];
}

bool masked_unpack_project(const __half *in, const int *dst, const int *len,
                           const int *row0, int nwin, int total, int C, int H,
                           const float *W_attn, __half *map, float *A,
                           cudaStream_t stream) {
  if (C % 4 != 0 || (H != 4 && H != 8))
    return false;
  if (total <= 0)
    return true;
  const int th = 128;
  const unsigned blocks = (unsigned)((total + th - 1) / th);
  const size_t smem = (size_t)C * H * sizeof(float);
  const bool v8 = C % 8 == 0;
  if (H == 8 && v8) {
    masked_unpack_project_kernel<8, 8><<<blocks, th, smem, stream>>>(
        in, dst, len, row0, nwin, total, C, W_attn, map, A);
    CHECK_CUDA_KERNEL();
  } else if (H == 8) {
    masked_unpack_project_kernel<8, 4><<<blocks, th, smem, stream>>>(
        in, dst, len, row0, nwin, total, C, W_attn, map, A);
    CHECK_CUDA_KERNEL();
  } else if (v8) {
    masked_unpack_project_kernel<4, 8><<<blocks, th, smem, stream>>>(
        in, dst, len, row0, nwin, total, C, W_attn, map, A);
    CHECK_CUDA_KERNEL();
  } else {
    masked_unpack_project_kernel<4, 4><<<blocks, th, smem, stream>>>(
        in, dst, len, row0, nwin, total, C, W_attn, map, A);
    CHECK_CUDA_KERNEL();
  }
  return true;
}

void masked_pack_tokens(const int32_t *tok, const int *src, const int *dst,
                        const int *len, int nwin, int total, int sentinel,
                        int32_t *out, cudaStream_t stream) {
  if (total <= 0)
    return;
  masked_pack_tokens_kernel<<<grid_blocks(total), kTpb, 0, stream>>>(
      tok, src, dst, len, nwin, total, sentinel, out);
  CHECK_CUDA_KERNEL();
}

void masked_unpack_rows(const __half *in, const int *dst, const int *len,
                        const int *row0, int nwin, int total, int C,
                        __half *map, cudaStream_t stream) {
  if (total <= 0)
    return;
  const int vpr = C / 8;
  const long long n = (long long)total * vpr;
  masked_unpack_rows_kernel<<<grid_blocks(n), kTpb, 0, stream>>>(
      reinterpret_cast<const int4 *>(in), dst, len, row0, nwin, total, vpr,
      reinterpret_cast<int4 *>(map));
  CHECK_CUDA_KERNEL();
}

// Batch inputs, one block per ORF: up / down window starts, int64 start / end
// token windows (own contig only), fv rows.
__global__ void build_batch_inputs_i8_kernel(
    const int *__restrict__ starts, const int *__restrict__ stops,
    const int *__restrict__ order, const signed char *__restrict__ tokens,
    const float *__restrict__ fv_full, int base, int nb, int map_lo, int up,
    int head, int tail, int nf, int L, int *__restrict__ winlo_up,
    int *__restrict__ winlo_dn, int64_t *__restrict__ xs,
    int64_t *__restrict__ xe, float *__restrict__ fvb,
    const int *__restrict__ clo, const int *__restrict__ chi,
    int *__restrict__ vlo, int *__restrict__ vhi) {
  int i = blockIdx.x;
  if (i >= nb)
    return;
  int oi = order[base + i];
  int s = starts[oi], e = stops[oi];
  int t = threadIdx.x;
  if (t == 0) {
    winlo_up[i] = s - up - map_lo;
    winlo_dn[i] = e - map_lo;
    if (clo) { // packed contigs: the ORF's contig bounds, local map coords
      vlo[i] = clo[oi] - map_lo;
      vhi[i] = chi[oi] - map_lo;
    }
  }
  // Start / end token windows read only the ORF's own contig: [0, L) for a
  // single-contig unit, [clo, chi) in a packed one (zero padding past it, as
  // the unpacked path and Python do; an ORF shorter than the window at a
  // contig end would otherwise read the neighbouring contig's bases).
  const int lo = clo ? clo[oi] : 0, hi = chi ? chi[oi] : L;
  for (int p = t; p < head; p += blockDim.x) {
    int src = s + p;
    xs[(size_t)i * head + p] = (src >= lo && src < hi) ? tokens[src] : 0;
  }
  for (int p = t; p < tail; p += blockDim.x) {
    int src = e - tail + p;
    xe[(size_t)i * tail + p] = (src >= lo && src < hi) ? tokens[src] : 0;
  }
  for (int p = t; p < nf; p += blockDim.x)
    fvb[(size_t)i * nf + p] = fv_full[(size_t)oi * nf + p];
}
void build_batch_inputs_i8(const int *starts, const int *stops,
                           const int *order, const signed char *tokens,
                           const float *fv_full, int base, int nb, int map_lo,
                           int up, int head, int tail, int nf, int L,
                           int *winlo_up, int *winlo_dn, int64_t *xs,
                           int64_t *xe, float *fvb, cudaStream_t stream,
                           const int *clo, const int *chi, int *vlo, int *vhi) {
  if (nb == 0)
    return;
  int th = head;
  if (tail > th)
    th = tail;
  if (nf > th)
    th = nf;
  if (th < 1)
    th = 1;
  if (th > 256)
    th = 256;
  build_batch_inputs_i8_kernel<<<nb, th, 0, stream>>>(
      starts, stops, order, tokens, fv_full, base, nb, map_lo, up, head, tail,
      nf, L, winlo_up, winlo_dn, xs, xe, fvb, clo, chi, vlo, vhi);
  CHECK_CUDA_KERNEL();
}

// Projection-only pass over an fp16 map (direct-write path). One thread
// per row, HH register accumulators; W is staged [c][h] so each c step is two
// broadcast float4 loads. Per (row, h) the fma chain over c is ascending, the
// same as cast_project -> bit-identical A.
// SEL: the rows are the n_iv intervals [iv_lo[k], iv_lo[k] + iv_pre[k + 1] -
// iv_pre[k]) (iv_pre: exclusive prefix of the lengths, nrows = their total)
// instead of [0, nrows): the rows the pool reads, the same values.
template <int HH, bool SEL>
__global__ void project_rows_kernel(const __half *__restrict__ map, int nrows,
                                    int C, const float *__restrict__ W,
                                    float *__restrict__ A,
                                    const int *__restrict__ iv_lo,
                                    const int *__restrict__ iv_pre, int n_iv) {
  // smem: W as [C][HH] floats, then blockDim.x rows of C halves padded by 8
  // halves (16 B) so per-thread 16 B row reads are bank-conflict-free, then
  // (SEL) each thread's map row.
  extern __shared__ float sm[];
  float *wsT = sm;
  const int rs = C + 8; // padded row stride (halves)
  __half *xs = reinterpret_cast<__half *>(sm + (size_t)C * HH);
  int *rowof = reinterpret_cast<int *>(xs + (size_t)blockDim.x * rs);
  for (int k = threadIdx.x; k < HH * C; k += blockDim.x) {
    const int h = k / C, c = k % C;
    wsT[c * HH + h] = W[k];
  }
  const int r0 = blockIdx.x * blockDim.x;
  const int nr = min((int)blockDim.x, nrows - r0);
  const int vpr = C / 8; // uint4 per row
  if constexpr (SEL) {
    if ((int)threadIdx.x < nr) {
      const int g = r0 + threadIdx.x;
      int lo = 0, hi = n_iv; // last k with iv_pre[k] <= g
      while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (iv_pre[mid] <= g)
          lo = mid + 1;
        else
          hi = mid;
      }
      rowof[threadIdx.x] = iv_lo[lo - 1] + (g - iv_pre[lo - 1]);
    }
    __syncthreads();
  }
  const uint4 *src = reinterpret_cast<const uint4 *>(map);
  for (int k = threadIdx.x; k < nr * vpr; k += blockDim.x) {
    const int r = k / vpr, v = k % vpr;
    const size_t row = SEL ? (size_t)rowof[r] : (size_t)(r0 + r);
    *reinterpret_cast<uint4 *>(xs + (size_t)r * rs + v * 8) =
        src[row * vpr + v];
  }
  __syncthreads();
  const int r = threadIdx.x;
  if (r >= nr)
    return;
  float acc[HH];
#pragma unroll
  for (int h = 0; h < HH; ++h)
    acc[h] = 0.0f;
  const __half *row = xs + (size_t)r * rs;
  for (int v = 0; v < vpr; ++v) {
    const uint4 u = *reinterpret_cast<const uint4 *>(row + v * 8);
    const __half2 *h2 = reinterpret_cast<const __half2 *>(&u);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float2 f = __half22float2(h2[q]);
      const float x2[2] = {f.x, f.y};
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const float *w = wsT + (size_t)(v * 8 + 2 * q + e) * HH;
#pragma unroll
        for (int h = 0; h < HH; ++h)
          acc[h] += x2[e] * w[h];
      }
    }
  }
  float *o = A + (SEL ? (size_t)rowof[r] : (size_t)(r0 + r)) * HH;
#pragma unroll
  for (int h = 0; h < HH; ++h)
    o[h] = acc[h];
}

namespace {
// Opt a kernel in to `smem` bytes of dynamic shared memory (needed above
// 48 KB) on the current device. The attribute is per kernel and device and is
// an upper bound, so it is set once per kernel, device and size: a size the
// device already granted needs no call. Shared by concurrent pipelines (one
// lock, taken only above 48 KB). A refusal is not cached.
bool allow_dynamic_smem(const void *kernel, size_t smem) {
  if (smem <= 48 * 1024)
    return true;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  static std::mutex mu;
  static std::map<std::pair<const void *, int>, size_t> granted;
  std::lock_guard<std::mutex> lock(mu);
  size_t &g = granted[{kernel, dev}];
  if (g >= smem)
    return true;
  if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           static_cast<int>(smem)) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  g = smem;
  return true;
}
} // namespace

bool project_rows_f16(const __half *map, int nrows, int C, int H,
                      const float *W_attn, float *A_out, cudaStream_t stream,
                      const int *iv_lo, const int *iv_pre, int n_iv) {
  if (nrows <= 0)
    return true;
  if (C % 8 != 0)
    return false;
  const int th = 128;
  const int blocks = (nrows + th - 1) / th;
  const bool sel = iv_lo != nullptr;
  const size_t smem = (size_t)C * H * sizeof(float) +
                      (size_t)th * (C + 8) * sizeof(__half) +
                      (sel ? th * sizeof(int) : 0);
  // > 48 KB of dynamic shared memory (tower_dim >= 168 with 8 pool heads,
  // >= 176 with 4) needs an opt-in per kernel; if the device refuses, or H is
  // not 4 / 8, the caller falls back to cast_project.
  auto go = [&](auto kernel) {
    if (!allow_dynamic_smem(reinterpret_cast<const void *>(kernel), smem))
      return false;
    kernel<<<blocks, th, smem, stream>>>(map, nrows, C, W_attn, A_out, iv_lo,
                                         iv_pre, n_iv);
    CHECK_CUDA_KERNEL();
    return true;
  };
  switch (H) {
  case 8:
    return sel ? go(&project_rows_kernel<8, true>)
               : go(&project_rows_kernel<8, false>);
  case 4:
    return sel ? go(&project_rows_kernel<4, true>)
               : go(&project_rows_kernel<4, false>);
  default:
    return false;
  }
}

// Fused upstream attention pool over the fp16 map, amortized: the attention
// logit of window position j is A[pos][h] + Bpos[j][h] (A from cast_project /
// project_rows, Bpos constant), then a masked softmax per head and the
// per-head weighted sum of half(map + pos_enc) -> the pre-head_proj vector
// up_preproj [n, H*C] the fused fusion engine consumes. The window is read from
// the (L2-resident) map, not staged in shared memory; j-outer / h-inner with HH
// register accumulators, so each x[j,c] is loaded once. Optional per-ORF
// valid-row bounds (packed contigs).
template <int HH>
__global__ void pool_amortized_reg_kernel(
    const __half *__restrict__ map, int map_len, int C, int up_w,
    const int *__restrict__ win_lo, int n, const float *__restrict__ A,
    const float *__restrict__ Bpos, const float *__restrict__ pos_enc,
    __half *__restrict__ out, const int *__restrict__ vlo,
    const int *__restrict__ vhi) {
  extern __shared__ float aw[]; // [up_w][HH]
  const int orf = blockIdx.x;
  if (orf >= n)
    return;
  const int i = threadIdx.x;
  const int base = win_lo[orf];
  // valid map rows: [0, map_len) for one contig; packed contigs pass the
  // ORF's own contig bounds (local coords) so neighbours stay invalid (-inf).
  const int lo_ok = vlo ? max(0, vlo[orf]) : 0;
  const int hi_ok = vhi ? min(map_len, vhi[orf]) : map_len;
  for (int k = i; k < up_w * HH; k += blockDim.x) {
    const int j = k / HH, h = k % HH;
    const int pos = base + j;
    aw[k] = (pos >= lo_ok && pos < hi_ok)
                ? (A[(size_t)pos * HH + h] + Bpos[(size_t)j * HH + h])
                : -CUDART_INF_F;
  }
  __syncthreads();
  if (i < HH) { // masked softmax per head (identical serial order)
    float mx = -CUDART_INF_F;
    for (int j = 0; j < up_w; ++j)
      mx = fmaxf(mx, aw[j * HH + i]);
    float sum = 0.0f;
    for (int j = 0; j < up_w; ++j) {
      float e = (mx == -CUDART_INF_F) ? 0.0f : __expf(aw[j * HH + i] - mx);
      aw[j * HH + i] = e;
      sum += e;
    }
    float inv = (sum > 0.0f) ? 1.0f / sum : 0.0f;
    for (int j = 0; j < up_w; ++j)
      aw[j * HH + i] *= inv;
  }
  __syncthreads();
  for (int c = i; c < C; c += blockDim.x) {
    float acc[HH];
#pragma unroll
    for (int h = 0; h < HH; ++h)
      acc[h] = 0.0f;
    for (int j = 0; j < up_w; ++j) {
      const int pos = base + j;
      const float v = (pos >= lo_ok && pos < hi_ok)
                          ? __half2float(map[(size_t)pos * C + c])
                          : 0.0f;
      const float xv =
          __half2float(__float2half(v + pos_enc[(size_t)j * C + c]));
      const float *a = aw + j * HH;
#pragma unroll
      for (int h = 0; h < HH; ++h)
        acc[h] += a[h] * xv;
    }
#pragma unroll
    for (int h = 0; h < HH; ++h)
      out[(size_t)orf * ((size_t)HH * C) + (size_t)h * C + c] =
          __float2half(acc[h]);
  }
}

// Same pool, faster schedule (bit-identical output): the per-head
// softmax's exp and scale passes are spread over the block (the max and the
// sum keep the serial j order in one thread per head), and each thread
// accumulates two adjacent channels from one half2 map load + one float2
// pos_enc load (C/2 threads; per-(channel, head) the fma chain over j is the
// one above).
template <int HH>
__global__ void pool_amortized_reg2_kernel(
    const __half *__restrict__ map, int map_len, int C, int up_w,
    const int *__restrict__ win_lo, int n, const float *__restrict__ A,
    const float *__restrict__ Bpos, const float *__restrict__ pos_enc,
    __half *__restrict__ out, const int *__restrict__ vlo,
    const int *__restrict__ vhi) {
  extern __shared__ float aw[]; // [up_w][HH], then mx[HH], inv[HH]
  float *red = aw + up_w * HH;
  const int orf = blockIdx.x;
  if (orf >= n)
    return;
  const int i = threadIdx.x;
  const int base = win_lo[orf];
  const int lo_ok = vlo ? max(0, vlo[orf]) : 0;
  const int hi_ok = vhi ? min(map_len, vhi[orf]) : map_len;
  for (int k = i; k < up_w * HH; k += blockDim.x) {
    const int j = k / HH, h = k % HH;
    const int pos = base + j;
    aw[k] = (pos >= lo_ok && pos < hi_ok)
                ? (A[(size_t)pos * HH + h] + Bpos[(size_t)j * HH + h])
                : -CUDART_INF_F;
  }
  __syncthreads();
  if (i < HH) {
    float mx = -CUDART_INF_F;
    for (int j = 0; j < up_w; ++j)
      mx = fmaxf(mx, aw[j * HH + i]);
    red[i] = mx;
  }
  __syncthreads();
  for (int k = i; k < up_w * HH; k += blockDim.x) {
    const float mx = red[k % HH];
    aw[k] = (mx == -CUDART_INF_F) ? 0.0f : __expf(aw[k] - mx);
  }
  __syncthreads();
  if (i < HH) {
    float sum = 0.0f;
    for (int j = 0; j < up_w; ++j)
      sum += aw[j * HH + i];
    red[HH + i] = (sum > 0.0f) ? 1.0f / sum : 0.0f;
  }
  __syncthreads();
  for (int k = i; k < up_w * HH; k += blockDim.x)
    aw[k] *= red[HH + k % HH];
  __syncthreads();
  for (int c2 = i; c2 < C / 2; c2 += blockDim.x) {
    const int c = 2 * c2;
    float acc0[HH], acc1[HH];
#pragma unroll
    for (int h = 0; h < HH; ++h) {
      acc0[h] = 0.0f;
      acc1[h] = 0.0f;
    }
#pragma unroll 2
    for (int j = 0; j < up_w; ++j) {
      const int pos = base + j;
      float2 v = make_float2(0.0f, 0.0f);
      if (pos >= lo_ok && pos < hi_ok)
        v = __half22float2(
            *reinterpret_cast<const __half2 *>(map + (size_t)pos * C + c));
      const float2 pe =
          *reinterpret_cast<const float2 *>(pos_enc + (size_t)j * C + c);
      const float x0 = __half2float(__float2half(v.x + pe.x));
      const float x1 = __half2float(__float2half(v.y + pe.y));
      const float *a = aw + j * HH;
#pragma unroll
      for (int h = 0; h < HH; ++h) {
        acc0[h] += a[h] * x0;
        acc1[h] += a[h] * x1;
      }
    }
#pragma unroll
    for (int h = 0; h < HH; ++h)
      *reinterpret_cast<__half2 *>(out + (size_t)orf * ((size_t)HH * C) +
                                   (size_t)h * C + c) =
          __floats2half2_rn(acc0[h], acc1[h]);
  }
}

bool pool_amortized_reg(const __half *map, int map_len, int C, int up_w, int H,
                        const int *win_lo, int n, const float *A,
                        const float *pos_enc, const float *Bpos, __half *out,
                        cudaStream_t stream, const int *vlo, const int *vhi) {
  if (n == 0)
    return true;
  // Two channels per thread when C is even; an odd C takes the
  // one-channel-per-thread schedule below (same output).
  if (C % 2 == 0 && (H == 8 || H == 4 || H == 1)) {
    const int th2 = C / 2 < 32 ? 32 : (C / 2 > 256 ? 256 : C / 2);
    const size_t smem2 = ((size_t)up_w * H + 2 * (size_t)H) * sizeof(float);
    switch (H) {
    case 8:
      pool_amortized_reg2_kernel<8><<<n, th2, smem2, stream>>>(
          map, map_len, C, up_w, win_lo, n, A, Bpos, pos_enc, out, vlo, vhi);
      CHECK_CUDA_KERNEL();
      return true;
    case 4:
      pool_amortized_reg2_kernel<4><<<n, th2, smem2, stream>>>(
          map, map_len, C, up_w, win_lo, n, A, Bpos, pos_enc, out, vlo, vhi);
      CHECK_CUDA_KERNEL();
      return true;
    default:
      pool_amortized_reg2_kernel<1><<<n, th2, smem2, stream>>>(
          map, map_len, C, up_w, win_lo, n, A, Bpos, pos_enc, out, vlo, vhi);
      CHECK_CUDA_KERNEL();
      return true;
    }
  }
  const int th = C < 32 ? 32 : (C > 256 ? 256 : C);
  const size_t smem = (size_t)up_w * H * sizeof(float);
  switch (H) {
  case 8:
    pool_amortized_reg_kernel<8><<<n, th, smem, stream>>>(
        map, map_len, C, up_w, win_lo, n, A, Bpos, pos_enc, out, vlo, vhi);
    CHECK_CUDA_KERNEL();
    return true;
  case 4:
    pool_amortized_reg_kernel<4><<<n, th, smem, stream>>>(
        map, map_len, C, up_w, win_lo, n, A, Bpos, pos_enc, out, vlo, vhi);
    CHECK_CUDA_KERNEL();
    return true;
  case 1:
    pool_amortized_reg_kernel<1><<<n, th, smem, stream>>>(
        map, map_len, C, up_w, win_lo, n, A, Bpos, pos_enc, out, vlo, vhi);
    CHECK_CUDA_KERNEL();
    return true;
  default:
    return false; // unsupported pool_heads
  }
}

// Codon-GC features in O(1)/ORF from a per-residue (i mod 3) exclusive
// prefix count of GC tokens. gc[j] / cnt[j] are the same integers
// dgf::codon_gc_features (sequence_encoder.cpp) counts per ORF ->
// bit-identical features.
struct Tri {
  int v[3];
};
struct TriSum {
  __device__ __forceinline__ Tri operator()(const Tri &a, const Tri &b) const {
    Tri r;
    r.v[0] = a.v[0] + b.v[0];
    r.v[1] = a.v[1] + b.v[1];
    r.v[2] = a.v[2] + b.v[2];
    return r;
  }
};
__global__ void gc_flags_kernel(const signed char *__restrict__ tok, int L,
                                Tri *__restrict__ f) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i > L)
    return;
  Tri t{{0, 0, 0}};
  if (i < L && (tok[i] == 3 || tok[i] == 4))
    t.v[i % 3] = 1;
  f[i] = t;
}
__device__ __forceinline__ int count_res(int x,
                                         int r) { // #{i in [0,x): i%3==r}
  return x > r ? (x - r + 2) / 3 : 0;
}
__global__ void gc_from_prefix_kernel(const int *__restrict__ starts,
                                      const int *__restrict__ stops,
                                      const Tri *__restrict__ P, int n, int nf,
                                      int L, float *__restrict__ fv_full) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n)
    return;
  const int lo = starts[k], hi = stops[k];
  const int len = hi - lo;
  const int clo = lo < 0 ? 0 : lo;
  const int chi = hi > L ? L : hi;
  float *o = fv_full + (size_t)k * nf;
  for (int j = 0; j < 3; ++j) {
    int gc = 0, cnt = 0;
    if (chi > clo) {
      const int r = ((lo + j) % 3 + 3) % 3;
      gc = P[chi].v[r] - P[clo].v[r];
      cnt = count_res(chi, r) - count_res(clo, r);
    }
    o[j] = static_cast<float>(gc) / static_cast<float>(cnt > 1 ? cnt : 1);
  }
  o[3] = logf(static_cast<float>(len > 1 ? len : 1));
}

// Bit-word layout (default; DGF_SP_GC_BITS=0: the per-position Tri prefix
// above): word w holds the GC bits of unit positions [32w, 32w + 32) (bit b:
// token 32w + b is C / G; positions >= L are not) and its GC count per residue
// i mod 3; an exclusive scan over the words then gives the count below x as
// the word prefix + a popcount of the word's lower bits in that residue -- the
// same integers from 0.5 B of scratch per position instead of 12.
__device__ __forceinline__ uint32_t gc_res_mask(int w, int r) {
  // bits b with (32w + b) % 3 == r; 32w = 2w (mod 3)
  const int q = (r - (2 * (w % 3)) % 3 + 3) % 3;
  return q == 0 ? 0x49249249u : (q == 1 ? 0x92492492u : 0x24924924u);
}
__global__ void gc_bits_kernel(const signed char *__restrict__ tok, int L,
                               int nw, uint32_t *__restrict__ bits,
                               Tri *__restrict__ wcount) {
  const int lane = threadIdx.x & 31;
  const int nwarps = static_cast<int>((gridDim.x * blockDim.x) >> 5);
  for (int w = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
       w < nw; w += nwarps) {
    const int i = (w << 5) + lane;
    const bool g = i < L && (tok[i] == 3 || tok[i] == 4);
    const uint32_t m = __ballot_sync(0xffffffffu, g);
    if (lane == 0) {
      bits[w] = m;
      Tri t;
      for (int r = 0; r < 3; ++r)
        t.v[r] = __popc(m & gc_res_mask(w, r));
      wcount[w] = t;
    }
  }
}
__device__ __forceinline__ int gc_count_below(const uint32_t *__restrict__ bits,
                                              const Tri *__restrict__ P, int x,
                                              int r) {
  const int w = x >> 5, b = x & 31;
  int v = P[w].v[r];
  if (b)
    v += __popc(bits[w] & ((1u << b) - 1u) & gc_res_mask(w, r));
  return v;
}
__global__ void gc_from_bits_kernel(const int *__restrict__ starts,
                                    const int *__restrict__ stops,
                                    const uint32_t *__restrict__ bits,
                                    const Tri *__restrict__ P, int n, int nf,
                                    int L, float *__restrict__ fv_full) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n)
    return;
  const int lo = starts[k], hi = stops[k];
  const int len = hi - lo;
  const int clo = lo < 0 ? 0 : lo;
  const int chi = hi > L ? L : hi;
  float *o = fv_full + (size_t)k * nf;
  for (int j = 0; j < 3; ++j) {
    int gc = 0, cnt = 0;
    if (chi > clo) {
      const int r = ((lo + j) % 3 + 3) % 3;
      gc = gc_count_below(bits, P, chi, r) - gc_count_below(bits, P, clo, r);
      cnt = count_res(chi, r) - count_res(clo, r);
    }
    o[j] = static_cast<float>(gc) / static_cast<float>(cnt > 1 ? cnt : 1);
  }
  o[3] = logf(static_cast<float>(len > 1 ? len : 1));
}

namespace {
bool gc_bits_on() {
  static const bool on = !env_off("DGF_SP_GC_BITS");
  return on;
}
size_t align256(size_t b) { return (b + 255) & ~(size_t)255; }
} // namespace

size_t gc_prefix_scratch_bytes(int L) {
  size_t temp = 0;
  if (gc_bits_on()) {
    const int nw = (L >> 5) + 1; // words covering positions [0, L]
    CHECK_CUDA(cub::DeviceScan::ExclusiveScan(nullptr, temp, (Tri *)nullptr,
                                              (Tri *)nullptr, TriSum(),
                                              Tri{{0, 0, 0}}, nw));
    return align256((size_t)nw * sizeof(uint32_t)) +
           align256((size_t)nw * sizeof(Tri)) + temp;
  }
  CHECK_CUDA(cub::DeviceScan::ExclusiveScan(nullptr, temp, (Tri *)nullptr,
                                            (Tri *)nullptr, TriSum(),
                                            Tri{{0, 0, 0}}, L + 1));
  // flags/prefix [L+1] (scanned in place) + cub temp (256-aligned)
  return align256((size_t)(L + 1) * sizeof(Tri)) + temp;
}

void codon_gc_features_prefix(const int *starts, const int *stops,
                              const signed char *tokens, int n, int nf, int L,
                              float *fv_full, void *scratch,
                              size_t scratch_bytes, cudaStream_t stream) {
  if (n == 0)
    return;
  if (gc_bits_on()) {
    const int nw = (L >> 5) + 1;
    const size_t bits_b = align256((size_t)nw * sizeof(uint32_t));
    const size_t w_b = align256((size_t)nw * sizeof(Tri));
    uint32_t *bits = static_cast<uint32_t *>(scratch);
    Tri *P = reinterpret_cast<Tri *>(static_cast<char *>(scratch) + bits_b);
    void *temp = static_cast<char *>(scratch) + bits_b + w_b;
    size_t temp_bytes = scratch_bytes - bits_b - w_b;
    const long long threads = (long long)nw * 32;
    const int blocks = static_cast<int>(
        std::min<long long>((threads + kTpb - 1) / kTpb, 65535));
    gc_bits_kernel<<<blocks, kTpb, 0, stream>>>(tokens, L, nw, bits, P);
    CHECK_CUDA_KERNEL();
    CHECK_CUDA(cub::DeviceScan::ExclusiveScan(temp, temp_bytes, P, P, TriSum(),
                                              Tri{{0, 0, 0}}, nw, stream));
    gc_from_bits_kernel<<<grid_blocks(n), kTpb, 0, stream>>>(
        starts, stops, bits, P, n, nf, L, fv_full);
    CHECK_CUDA_KERNEL();
    return;
  }
  const size_t arr = align256((size_t)(L + 1) * sizeof(Tri));
  Tri *flags = static_cast<Tri *>(scratch);
  Tri *P = flags; // in-place exclusive scan
  void *temp = static_cast<char *>(scratch) + arr;
  size_t temp_bytes = scratch_bytes - arr;
  gc_flags_kernel<<<grid_blocks(L + 1), kTpb, 0, stream>>>(tokens, L, flags);
  CHECK_CUDA_KERNEL();
  CHECK_CUDA(cub::DeviceScan::ExclusiveScan(
      temp, temp_bytes, flags, P, TriSum(), Tri{{0, 0, 0}}, L + 1, stream));
  gc_from_prefix_kernel<<<grid_blocks(n), kTpb, 0, stream>>>(starts, stops, P,
                                                             n, nf, L, fv_full);
  CHECK_CUDA_KERNEL();
}

// Widen int8 tokens -> int64 (the encoder engine's x_tokens dtype). Lets the
// host upload 1 byte/base instead of 8 (the token values are 0..vocab, so int8
// is lossless), cutting the per-contig token H2D 8x.
__global__ void
expand_tokens_i8_to_i64_kernel(const signed char *__restrict__ in,
                               int64_t *__restrict__ out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    out[i] = static_cast<int64_t>(in[i]);
}

void expand_tokens_i8_to_i64(const signed char *in, int64_t *out, int n,
                             cudaStream_t stream) {
  if (n == 0)
    return;
  expand_tokens_i8_to_i64_kernel<<<grid_blocks(n), kTpb, 0, stream>>>(in, out,
                                                                      n);
  CHECK_CUDA_KERNEL();
}

} // namespace dgf
