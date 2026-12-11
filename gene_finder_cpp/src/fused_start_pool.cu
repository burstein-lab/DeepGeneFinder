#include "fused_start_pool.hpp"

#include <cmath>
#include <math_constants.h>

// Fused start-tower attention pool (see fused_start_pool.hpp). The start
// tower's output at codon s depends only on the codon's three tokens, so the
// exporter tabulates (in float64) R[codon][c] = ReLU(conv)(codon) for the
// 8^3 token triples, and splits the attention logit
// AT_W[h] . (R[codon_s] + POS[s]) + AT_B[h] into T1[codon_s][h] + T2[s][h].
// Per candidate (one warp): lane s < S reads its codon's logits, a masked
// softmax over the codons runs per head (warp reductions; a codon is valid
// when its first token is not padding, all-masked heads get zero weights),
// then each lane accumulates sum_s w[s][h] * (R[codon_s][c] + POS[s][c]) for
// its channels c = lane + 32 k.

namespace dgf {
namespace startpool {

namespace {

constexpr unsigned kFull = 0xffffffffu;
constexpr int kTriples = 512; // 8^3 token triples
constexpr int kWarps = 8;     // per block

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v = fmaxf(v, __shfl_xor_sync(kFull, v, o));
  return v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v += __shfl_xor_sync(kFull, v, o);
  return v;
}

// CPL = channels per lane (C <= 32 * CPL)
template <int H, int CPL>
__global__ void __launch_bounds__(kWarps * 32)
    start_pool_kernel(const int64_t *__restrict__ xs, int n, int hb, int S,
                      int C, const float *__restrict__ R,
                      const float *__restrict__ POS,
                      const float *__restrict__ T1,
                      const float *__restrict__ T2, __half *__restrict__ out) {
  const int lane = threadIdx.x & 31;
  for (int q = blockIdx.x * kWarps + (threadIdx.x >> 5); q < n;
       q += gridDim.x * kWarps) {
    const int64_t *x = xs + static_cast<size_t>(q) * hb;
    // token p (< 3S <= 96) sits in lane p % 32, slot p / 32
    int tk[3];
#pragma unroll
    for (int r = 0; r < 3; ++r) {
      const int p = lane + 32 * r;
      tk[r] = p < hb ? static_cast<int>(x[p]) & 7 : 0;
    }
    int tri = 0;
    bool valid = false;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const int p = 3 * lane + j; // lane's codon s = lane
      const int src = p & 31;
      const int v0 = __shfl_sync(kFull, tk[0], src);
      const int v1 = __shfl_sync(kFull, tk[1], src);
      const int v2 = __shfl_sync(kFull, tk[2], src);
      const int t = p < 32 ? v0 : (p < 64 ? v1 : v2);
      tri = tri * 8 + t;
      if (j == 0)
        valid = t != 0;
    }
    valid = valid && lane < S;
    if (lane >= S)
      tri = 0;
    // masked softmax over the codons, per head
    float w[H];
#pragma unroll
    for (int h = 0; h < H; ++h) {
      const float a =
          valid ? T1[tri * H + h] + T2[lane * H + h] : -CUDART_INF_F;
      const float mx = warp_max(a);
      const float e = (valid && mx != -CUDART_INF_F) ? expf(a - mx) : 0.f;
      const float sum = warp_sum(e);
      w[h] = sum > 0.f ? e / sum : 0.f;
    }
    float acc[H][CPL];
#pragma unroll
    for (int h = 0; h < H; ++h)
#pragma unroll
      for (int k = 0; k < CPL; ++k)
        acc[h][k] = 0.f;
    for (int s = 0; s < S; ++s) {
      const int ts = __shfl_sync(kFull, tri, s);
      float ws[H];
#pragma unroll
      for (int h = 0; h < H; ++h)
        ws[h] = __shfl_sync(kFull, w[h], s);
#pragma unroll
      for (int k = 0; k < CPL; ++k) {
        const int c = lane + 32 * k;
        if (c < C) {
          const float f = R[ts * C + c] + POS[s * C + c];
#pragma unroll
          for (int h = 0; h < H; ++h)
            acc[h][k] = fmaf(ws[h], f, acc[h][k]);
        }
      }
    }
    __half *o = out + static_cast<size_t>(q) * H * C;
#pragma unroll
    for (int h = 0; h < H; ++h)
#pragma unroll
      for (int k = 0; k < CPL; ++k) {
        const int c = lane + 32 * k;
        if (c < C)
          o[h * C + c] = __float2half(acc[h][k]);
      }
  }
}

template <int H, int CPL>
void launch_t(const int64_t *xs, int n, int hb, int S, int C, const float *w,
              __half *out, cudaStream_t stream) {
  const float *R = w, *POS = R + kTriples * C, *T1 = POS + S * C,
              *T2 = T1 + kTriples * H;
  const int grid = (n + kWarps - 1) / kWarps;
  start_pool_kernel<H, CPL>
      <<<grid, kWarps * 32, 0, stream>>>(xs, n, hb, S, C, R, POS, T1, T2, out);
}

template <int H>
void launch_h(const int64_t *xs, int n, int hb, int S, int C, const float *w,
              __half *out, cudaStream_t stream) {
  if (C <= 32)
    launch_t<H, 1>(xs, n, hb, S, C, w, out, stream);
  else if (C <= 64)
    launch_t<H, 2>(xs, n, hb, S, C, w, out, stream);
  else
    launch_t<H, 4>(xs, n, hb, S, C, w, out, stream);
}

} // namespace

size_t weight_count(int C, int H, int S) {
  return static_cast<size_t>(kTriples) * C + static_cast<size_t>(S) * C +
         static_cast<size_t>(kTriples) * H + static_cast<size_t>(S) * H;
}

bool supported(int C, int H, int head_bp) {
  const int S = (head_bp + 2) / 3;
  return C > 0 && C <= 128 && (H == 4 || H == 8) && head_bp > 0 && S <= 32;
}

bool launch(int C, int H, int head_bp, const int64_t *xs, int n, const float *w,
            __half *out, cudaStream_t stream) {
  if (!supported(C, H, head_bp))
    return false;
  if (n <= 0)
    return true;
  const int S = (head_bp + 2) / 3;
  if (H == 8)
    launch_h<8>(xs, n, head_bp, S, C, w, out, stream);
  else
    launch_h<4>(xs, n, head_bp, S, C, w, out, stream);
  return true;
}

} // namespace startpool
} // namespace dgf
