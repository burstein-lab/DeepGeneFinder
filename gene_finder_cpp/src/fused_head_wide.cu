#include "fused_head_wide.hpp"
#include "fused_start_pool.hpp"
#include "smem_fit.cuh"

#include <cuda_pipeline.h>
#include <mma.h>

// Wide fused fusion network (see fused_head_wide.hpp). Weights, float32 part
// (file order): start-pool tables R [512][C], POS [S][C], T1 [512][H],
// T2 [S][H]; HU_B [C], HS_B [C] (head_proj biases); FP_W [F][4], FP_B [F];
// LN_G [Z], LN_B [Z]; W1T [Z][D1], B1 [D1]; W2T [D1][D2], B2 [D2];
// W3T [D2][2], B3 [2] (the MLP weights transposed: [in][out]). float16 part:
// HU_W [C][H*C], HS_W [C][H*C] (head_proj weights, [out][in]).

namespace dgf {
namespace fusedheadw {

namespace {

using namespace nvcuda;

constexpr int F = 32, D1 = 96, D2 = 48, NF = 4;
constexpr int kTileM = 64; // GEMM rows per block (every configuration)
constexpr int kTailM = 32; // tail candidates per block

struct Off { // float offsets of the float32 part
  size_t hu_b, hs_b, fp_w, fp_b, ln_g, ln_b, w1, b1, w2, b2, w3, b3, total;
};

Off offsets(int C, int H, int hb) {
  const size_t S = (hb + 2) / 3, Z = 2 * C + F;
  Off o;
  o.hu_b = 512 * (size_t)C + S * C + 512 * (size_t)H + S * H;
  o.hs_b = o.hu_b + C;
  o.fp_w = o.hs_b + C;
  o.fp_b = o.fp_w + F * NF;
  o.ln_g = o.fp_b + F;
  o.ln_b = o.ln_g + Z;
  o.w1 = o.ln_b + Z;
  o.b1 = o.w1 + Z * D1;
  o.w2 = o.b1 + D1;
  o.b2 = o.w2 + D1 * D2;
  o.w3 = o.b2 + D2;
  o.b3 = o.w3 + D2 * 2;
  o.total = o.b3 + 2;
  return o;
}

// z[:, g*N:(g+1)*N] = A_g [n][K] . W_g^T + b_g (g = 0: up, 1: start); warps
// WR x WC, each a (WMF x 16) x (WNF x 16) tile; K chunks of 32, double-
// buffered (cp.async); rows >= n read as zero (z has z_rows(n) rows).
template <int N, int WR, int WC, int WMF, int WNF>
__global__ void __launch_bounds__(WR *WC * 32)
    proj_kernel(const __half *__restrict__ A0, const __half *__restrict__ A1,
                int n, int K, const __half *__restrict__ W0,
                const __half *__restrict__ W1, const float *__restrict__ b0,
                const float *__restrict__ b1, float *__restrict__ z) {
  static_assert(WC * WNF * 16 == N && WR * WMF * 16 == kTileM, "tiling");
  constexpr int KC = 32, LD = KC + 8, T = WR * WC * 32;
  extern __shared__ __align__(128) unsigned char smem[];
  __half *As = reinterpret_cast<__half *>(smem);            // [2][kTileM][LD]
  __half *Bs = As + 2 * kTileM * LD;                        // [2][N][LD]
  float *Bias = reinterpret_cast<float *>(Bs + 2 * N * LD); // [16][N]
  const int g = blockIdx.y;
  const __half *A = g ? A1 : A0, *W = g ? W1 : W0;
  const float *b = g ? b1 : b0;
  const int row0 = blockIdx.x * kTileM, tid = threadIdx.x, warp = tid >> 5;
  const int wr = warp / WC, wc = warp % WC;
  for (int i = tid; i < 16 * N; i += T)
    Bias[i] = b[i % N];
  auto load = [&](int buf, int k0) {
    __half *as = As + buf * kTileM * LD, *bs = Bs + buf * N * LD;
    for (int i = tid; i < kTileM * KC / 8; i += T) {
      const int r = i / (KC / 8), c = (i % (KC / 8)) * 8;
      if (row0 + r < n)
        __pipeline_memcpy_async(as + r * LD + c,
                                A + (size_t)(row0 + r) * K + k0 + c, 16);
      else
        *reinterpret_cast<uint4 *>(as + r * LD + c) = make_uint4(0, 0, 0, 0);
    }
    for (int i = tid; i < N * KC / 8; i += T) {
      const int r = i / (KC / 8), c = (i % (KC / 8)) * 8;
      __pipeline_memcpy_async(bs + r * LD + c, W + (size_t)r * K + k0 + c, 16);
    }
    __pipeline_commit();
  };
  load(0, 0);
  __syncthreads(); // Bias
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[WMF][WNF];
#pragma unroll
  for (int i = 0; i < WMF; ++i)
#pragma unroll
    for (int j = 0; j < WNF; ++j)
      wmma::load_matrix_sync(acc[i][j], Bias + (wc * WNF + j) * 16, N,
                             wmma::mem_row_major);
  const int nk = K / KC;
  for (int kc = 0; kc < nk; ++kc) {
    const int buf = kc & 1;
    if (kc + 1 < nk) {
      load(buf ^ 1, (kc + 1) * KC);
      __pipeline_wait_prior(1);
    } else {
      __pipeline_wait_prior(0);
    }
    __syncthreads();
    const __half *as = As + buf * kTileM * LD, *bs = Bs + buf * N * LD;
#pragma unroll
    for (int kk = 0; kk < KC; kk += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major>
          af[WMF];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major>
          bf[WNF];
#pragma unroll
      for (int i = 0; i < WMF; ++i)
        wmma::load_matrix_sync(af[i], as + ((wr * WMF + i) * 16) * LD + kk, LD);
#pragma unroll
      for (int j = 0; j < WNF; ++j)
        wmma::load_matrix_sync(bf[j], bs + ((wc * WNF + j) * 16) * LD + kk, LD);
#pragma unroll
      for (int i = 0; i < WMF; ++i)
#pragma unroll
        for (int j = 0; j < WNF; ++j)
          wmma::mma_sync(acc[i][j], af[i], bf[j], acc[i][j]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < WMF; ++i)
#pragma unroll
    for (int j = 0; j < WNF; ++j)
      wmma::store_matrix_sync(
          z + (size_t)(row0 + (wr * WMF + i) * 16) * (2 * N) + g * N +
              (wc * WNF + j) * 16,
          acc[i][j], 2 * N, wmma::mem_row_major);
}

template <int N, int WR, int WC, int WMF, int WNF>
void launch_proj(const __half *A0, const __half *A1, int n, int K,
                 const __half *W0, const __half *W1, const float *b0,
                 const float *b1, float *z, cudaStream_t stream) {
  constexpr size_t smem =
      (2 * kTileM * 40 + 2 * N * 40) * sizeof(__half) + 16 * N * sizeof(float);
  auto k = proj_kernel<N, WR, WC, WMF, WNF>;
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize,
                       static_cast<int>(smem));
  const dim3 grid((n + kTileM - 1) / kTileM, 2);
  k<<<grid, WR * WC * 32, smem, stream>>>(A0, A1, n, K, W0, W1, b0, b1, z);
}

// feature_proj + ReLU, LayerNorm (eps 1e-5), Z -> 96 -> 48 -> 2 (ReLU after
// the first two), fp32; kTailM candidates per block of 128 threads. Shared
// memory: the block's rows [kTailM][Z + 1], then a kTailK-row chunk of W1
// staged per pass of layer 1; h1 and h2 reuse that space once layer 1 is
// done (less shared memory per block, so more blocks per SM). The fma
// order is fixed: each output starts from its bias and runs over k
// ascending.
constexpr int kTailK = 32;

__global__ void __launch_bounds__(128)
    tail_kernel(const float *__restrict__ z, const float *__restrict__ fv,
                int n, int C, const float *__restrict__ w, Off o,
                float *__restrict__ logits) {
  extern __shared__ float sm[];
  const int Z = 2 * C + F, LZ = Z + 1;
  float *zs = sm;               // [kTailM][LZ]
  float *ws = zs + kTailM * LZ; // [kTailK][D1]
  float *h1 = zs; // [kTailM][D1 + 1], then h2 [kTailM][D2 + 1] (after layer
                  // 1: the rows' and the W1 chunk's space)
  float *h2 = zs + kTailM * (D1 + 1);
  const int q0 = blockIdx.x * kTailM, t = threadIdx.x, lane = t & 31,
            warp = t >> 5;
  const int nq = min(kTailM, n - q0);
  for (int i = t; i < kTailM * 2 * C; i += 128) {
    const int r = i / (2 * C), c = i % (2 * C);
    zs[r * LZ + c] = r < nq ? z[(size_t)(q0 + r) * 2 * C + c] : 0.f;
  }
  for (int i = t; i < kTailM * F; i += 128) {
    const int r = i / F, k = i % F;
    float v = w[o.fp_b + k];
    if (r < nq) {
#pragma unroll
      for (int j = 0; j < NF; ++j)
        v = fmaf(w[o.fp_w + k * NF + j], fv[(size_t)(q0 + r) * NF + j], v);
    }
    zs[r * LZ + 2 * C + k] = fmaxf(v, 0.f);
  }
  __syncthreads();
  for (int r = warp; r < kTailM; r += 4) { // LayerNorm, one warp per row
    float *x = zs + r * LZ;
    float s = 0.f;
    for (int k = lane; k < Z; k += 32)
      s += x[k];
#pragma unroll
    for (int d = 16; d > 0; d >>= 1)
      s += __shfl_xor_sync(0xffffffffu, s, d);
    const float mean = s / Z;
    float v = 0.f;
    for (int k = lane; k < Z; k += 32) {
      const float d = x[k] - mean;
      v = fmaf(d, d, v);
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1)
      v += __shfl_xor_sync(0xffffffffu, v, d);
    const float rstd = 1.f / sqrtf(v / Z + 1e-5f);
    for (int k = lane; k < Z; k += 32)
      x[k] = (x[k] - mean) * rstd * w[o.ln_g + k] + w[o.ln_b + k];
  }
  // layer 1: 8 rows x 3 cols per thread, W1 through shared memory in chunks
  const int rg1 = warp * 8, cg1 = lane;
  float acc[8][3];
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const float b = w[o.b1 + cg1 + 32 * j];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      acc[i][j] = b;
  }
  for (int k0 = 0; k0 < Z; k0 += kTailK) {
    __syncthreads(); // (the LayerNorm / the previous chunk's reads are done)
    const int ke = min(kTailK, Z - k0);
    for (int i = t; i < ke * D1; i += 128)
      ws[i] = w[o.w1 + (size_t)k0 * D1 + i];
    __syncthreads();
    for (int kk = 0; kk < ke; ++kk) {
      const float *wk = ws + kk * D1 + cg1;
      const float w0 = wk[0], w1 = wk[32], w2 = wk[64];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float a = zs[(rg1 + i) * LZ + k0 + kk];
        acc[i][0] = fmaf(a, w0, acc[i][0]);
        acc[i][1] = fmaf(a, w1, acc[i][1]);
        acc[i][2] = fmaf(a, w2, acc[i][2]);
      }
    }
  }
  __syncthreads(); // every thread is done with zs: h1 / h2 take its space
#pragma unroll
  for (int i = 0; i < 8; ++i)
#pragma unroll
    for (int j = 0; j < 3; ++j)
      h1[(rg1 + i) * (D1 + 1) + cg1 + 32 * j] = fmaxf(acc[i][j], 0.f);
  __syncthreads();
  { // layer 2: 4 rows x 3 cols per thread
    const int rg = (t >> 4) * 4, cg = t & 15;
    float acc2[4][3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const float b = w[o.b2 + cg + 16 * j];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        acc2[i][j] = b;
    }
    for (int k = 0; k < D1; ++k) {
      const float *wk = w + o.w2 + (size_t)k * D2 + cg;
      const float w0 = wk[0], w1 = wk[16], w2 = wk[32];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float a = h1[(rg + i) * (D1 + 1) + k];
        acc2[i][0] = fmaf(a, w0, acc2[i][0]);
        acc2[i][1] = fmaf(a, w1, acc2[i][1]);
        acc2[i][2] = fmaf(a, w2, acc2[i][2]);
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < 3; ++j)
        h2[(rg + i) * (D2 + 1) + cg + 16 * j] = fmaxf(acc2[i][j], 0.f);
  }
  __syncthreads();
  if (t < 2 * kTailM) { // layer 3
    const int r = t >> 1, c = t & 1;
    float v = w[o.b3 + c];
    for (int k = 0; k < D2; ++k)
      v = fmaf(h2[r * (D2 + 1) + k], w[o.w3 + k * 2 + c], v);
    if (r < nq)
      logits[2 * (size_t)(q0 + r) + c] = v;
  }
}

} // namespace

bool supported(int C, int H, int head_bp) {
  return (C == 32 || C == 48 || C == 64 || C == 96 || C == 128) &&
         startpool::supported(C, H, head_bp);
}

namespace {
template <int N, int WR, int WC, int WMF, int WNF> bool proj_fits() {
  constexpr size_t smem =
      (2 * kTileM * 40 + 2 * N * 40) * sizeof(__half) + 16 * N * sizeof(float);
  return detail::smem_fits(proj_kernel<N, WR, WC, WMF, WNF>, smem);
}
} // namespace

bool device_fits(int C, int H, int head_bp) {
  if (!supported(C, H, head_bp))
    return false;
  const size_t tail =
      sizeof(float) * (kTailM * (2 * C + F + 1) + (size_t)kTailK * D1);
  if (!detail::smem_fits(tail_kernel, tail))
    return false;
  switch (C) { // as launch()
  case 128:
    return proj_fits<128, 2, 4, 2, 2>();
  case 96:
    return proj_fits<96, 2, 2, 2, 3>();
  case 64:
    return proj_fits<64, 2, 2, 2, 2>();
  case 48:
    return proj_fits<48, 4, 1, 1, 3>();
  default: // 32
    return proj_fits<32, 4, 1, 1, 2>();
  }
}

size_t f32_count(int C, int H, int head_bp) {
  return offsets(C, H, head_bp).total;
}

size_t f16_count(int C, int H) { return 2 * (size_t)C * H * C; }

size_t z_rows(int n) { return (size_t)(n + kTileM - 1) / kTileM * kTileM; }

bool launch(int C, int H, int head_bp, const __half *up, const int64_t *xs,
            const float *fv, int n, const float *w32, const __half *w16,
            __half *start_preproj, float *z, float *logits,
            cudaStream_t stream) {
  if (!supported(C, H, head_bp))
    return false;
  if (n <= 0)
    return true;
  const Off o = offsets(C, H, head_bp);
  if (!startpool::launch(C, H, head_bp, xs, n, w32, start_preproj, stream))
    return false;
  const int K = H * C;
  const __half *HU_W = w16, *HS_W = w16 + (size_t)C * K;
  const float *bu = w32 + o.hu_b, *bs = w32 + o.hs_b;
  switch (C) {
  case 128:
    launch_proj<128, 2, 4, 2, 2>(up, start_preproj, n, K, HU_W, HS_W, bu, bs, z,
                                 stream);
    break;
  case 96:
    launch_proj<96, 2, 2, 2, 3>(up, start_preproj, n, K, HU_W, HS_W, bu, bs, z,
                                stream);
    break;
  case 64:
    launch_proj<64, 2, 2, 2, 2>(up, start_preproj, n, K, HU_W, HS_W, bu, bs, z,
                                stream);
    break;
  case 48:
    launch_proj<48, 4, 1, 1, 3>(up, start_preproj, n, K, HU_W, HS_W, bu, bs, z,
                                stream);
    break;
  default: // 32
    launch_proj<32, 4, 1, 1, 2>(up, start_preproj, n, K, HU_W, HS_W, bu, bs, z,
                                stream);
    break;
  }
  // (after layer 1, h1 / h2 take the rows' and the W1 chunk's space)
  const size_t smem =
      sizeof(float) * (kTailM * (2 * C + F + 1) + (size_t)kTailK * D1);
  static_assert(kTailM * (2 * 32 + F + 1) + kTailK * D1 >=
                    kTailM * (D1 + D2 + 2),
                "h1 / h2 space (C >= 32, supported())");
  cudaFuncSetAttribute(tail_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                       static_cast<int>(smem));
  tail_kernel<<<(n + kTailM - 1) / kTailM, 128, smem, stream>>>(z, fv, n, C,
                                                                w32, o, logits);
  return true;
}

} // namespace fusedheadw
} // namespace dgf
