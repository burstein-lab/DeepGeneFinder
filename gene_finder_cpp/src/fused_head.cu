#include "fused_head.hpp"
#include "smem_fit.cuh"

#include <cmath>
// The single-pass fusion network of a concat-head (up + start + codon
// features) model as one kernel, one thread per candidate, fp32 (weights
// layout: export_single_pass.write_fused_head).

namespace dgf {
namespace fusedhead {

constexpr int F = 32, D1 = 96, D2 = 48, NF = 4;

template <int C, int H, int S> struct Dims {
  static constexpr int HC = H * C, Z = 2 * C + F;
  // float offsets of the weight blocks (file order)
  static constexpr int HU_W = 0, HU_B = HU_W + C * HC, SW = HU_B + C,
                       POS = SW + 8 * 3 * C, AT_W = POS + S * C,
                       AT_B = AT_W + H * C, HS_W = AT_B + H,
                       HS_B = HS_W + C * HC, FP_W = HS_B + C,
                       FP_B = FP_W + F * NF, LN_G = FP_B + F, LN_B = LN_G + Z,
                       W1 = LN_B + Z, B1 = W1 + D1 * Z, W2 = B1 + D1,
                       B2 = W2 + D2 * D1, W3 = B2 + D2, B3 = W3 + 2 * D2,
                       TOTAL = B3 + 2;
};

// Shared-memory layout (floats): the MLP and head_proj weights re-laid out so
// every warp reads them as broadcast float4 (one 16 B load per 4 FMAs instead
// of one load per FMA): W1 [D1][Z] (rows 16 B aligned, Z % 4 == 0), W2
// transposed to [D1][D2], HU_W / HS_W transposed to [HC][C]; then the file's
// blocks before W1 at their file offsets, then B1, B2, W3, B3. Same fma
// chains in the same order as reading the file layout (identical output).
template <int C, int H, int S> struct Smem {
  using Dm = Dims<C, H, S>;
  static constexpr int a4(int x) { return (x + 3) / 4 * 4; }
  static constexpr int W1 = 0, W2T = W1 + D1 * Dm::Z, HUT = W2T + D1 * D2,
                       HST = a4(HUT + Dm::HC * C), REST = a4(HST + Dm::HC * C),
                       B1 = REST + Dm::W1, B2 = B1 + D1, W3 = B2 + D2,
                       B3 = W3 + 2 * D2, TOTAL = B3 + 2;
  static_assert(Dm::Z % 4 == 0 && D2 % 4 == 0, "float4 rows");
};

// up [n][H*C] fp16, xs [n][HB] int64 tokens (0 = pad), fv [n][NF] fp32 ->
// logits [n][2] fp32
template <int C, int H, int S, int HB>
__global__ void __launch_bounds__(256)
    fused_head_kernel(const __half *__restrict__ up,
                      const int64_t *__restrict__ xs,
                      const float *__restrict__ fv, int n,
                      const float *__restrict__ gw,
                      float *__restrict__ logits) {
  using Dm = Dims<C, H, S>;
  using Sm = Smem<C, H, S>;
  constexpr int HC = Dm::HC, Z = Dm::Z;
  extern __shared__ __align__(16) float sm[];
  float *w = sm + Sm::REST; // the file's blocks before W1, file offsets
  for (int i = threadIdx.x; i < Dm::W1; i += blockDim.x)
    w[i] = gw[i];
  for (int i = threadIdx.x; i < D1 * Z; i += blockDim.x)
    sm[Sm::W1 + i] = gw[Dm::W1 + i];
  for (int i = threadIdx.x; i < D1 * D2; i += blockDim.x)
    sm[Sm::W2T + i] = gw[Dm::W2 + (i % D2) * D1 + i / D2];
  for (int i = threadIdx.x; i < HC * C; i += blockDim.x) {
    sm[Sm::HUT + i] = gw[Dm::HU_W + (i % C) * HC + i / C];
    sm[Sm::HST + i] = gw[Dm::HS_W + (i % C) * HC + i / C];
  }
  for (int i = threadIdx.x; i < D1 + D2 + 2 * D2 + 2; i += blockDim.x)
    sm[Sm::B1 + i] = gw[Dm::B1 + (i < D1 ? i : D1 * D2 + i)];
  __syncthreads();
  for (int q = blockIdx.x * blockDim.x + threadIdx.x; q < n;
       q += gridDim.x * blockDim.x) {
    float z[Z];
    // up: head_proj(up_preproj)
#pragma unroll
    for (int c = 0; c < C; ++c)
      z[c] = w[Dm::HU_B + c];
    const __half *u = up + static_cast<size_t>(q) * HC;
#pragma unroll
    for (int j = 0; j < HC; ++j) {
      const float uj = __half2float(u[j]);
#pragma unroll
      for (int c = 0; c < C; ++c)
        z[c] = fmaf(sm[Sm::HUT + j * C + c], uj, z[c]);
    }
    // start tower: folded k3 s3 conv + ReLU, positional add
    int tok[3 * S];
#pragma unroll
    for (int p = 0; p < 3 * S; ++p)
      tok[p] =
          p < HB ? static_cast<int>(xs[static_cast<size_t>(q) * HB + p]) : 0;
    float fs[S][C];
#pragma unroll
    for (int s = 0; s < S; ++s) {
#pragma unroll
      for (int o = 0; o < C; ++o)
        fs[s][o] = 0.f;
#pragma unroll
      for (int t = 0; t < 3; ++t) {
        const float *sw = w + Dm::SW + (tok[3 * s + t] * 3 + t) * C;
#pragma unroll
        for (int o = 0; o < C; ++o)
          fs[s][o] += sw[o];
      }
#pragma unroll
      for (int o = 0; o < C; ++o)
        fs[s][o] = fmaxf(fs[s][o], 0.f) + w[Dm::POS + s * C + o];
    }
    // start attention pool (mask: the codon's first base is not the pad token)
    // + head_proj
#pragma unroll
    for (int c = 0; c < C; ++c)
      z[C + c] = w[Dm::HS_B + c];
#pragma unroll
    for (int h = 0; h < H; ++h) {
      float a[S], mx = -INFINITY;
#pragma unroll
      for (int s = 0; s < S; ++s) {
        float v = w[Dm::AT_B + h];
#pragma unroll
        for (int o = 0; o < C; ++o)
          v = fmaf(w[Dm::AT_W + h * C + o], fs[s][o], v);
        a[s] = v;
        if (tok[3 * s] != 0)
          mx = fmaxf(mx, v);
      }
      float sum = 0.f;
#pragma unroll
      for (int s = 0; s < S; ++s) {
        a[s] = tok[3 * s] != 0 ? expf(a[s] - mx) : 0.f;
        sum += a[s];
      }
      const float inv =
          sum > 0.f ? 1.f / sum : 0.f; // all masked: weights 0 (nan_to_num)
#pragma unroll
      for (int o = 0; o < C; ++o) {
        float pv = 0.f;
#pragma unroll
        for (int s = 0; s < S; ++s)
          pv = fmaf(a[s] * inv, fs[s][o], pv);
#pragma unroll
        for (int c = 0; c < C; ++c)
          z[C + c] = fmaf(sm[Sm::HST + (h * C + o) * C + c], pv, z[C + c]);
      }
    }
    // codon features
    const float *f = fv + static_cast<size_t>(q) * NF;
    float fvv[NF];
#pragma unroll
    for (int i = 0; i < NF; ++i)
      fvv[i] = f[i];
#pragma unroll
    for (int k = 0; k < F; ++k) {
      float v = w[Dm::FP_B + k];
#pragma unroll
      for (int i = 0; i < NF; ++i)
        v = fmaf(w[Dm::FP_W + k * NF + i], fvv[i], v);
      z[2 * C + k] = fmaxf(v, 0.f);
    }
    // LayerNorm
    float mean = 0.f;
#pragma unroll
    for (int k = 0; k < Z; ++k)
      mean += z[k];
    mean *= 1.f / Z;
    float var = 0.f;
#pragma unroll
    for (int k = 0; k < Z; ++k) {
      const float d = z[k] - mean;
      var = fmaf(d, d, var);
    }
    const float rstd = 1.f / sqrtf(var * (1.f / Z) + 1e-5f);
#pragma unroll
    for (int k = 0; k < Z; ++k)
      z[k] = (z[k] - mean) * rstd * w[Dm::LN_G + k] + w[Dm::LN_B + k];
    // MLP Z -> D1 -> D2 -> 2 (layer 2 accumulated as layer 1's outputs appear)
    float h2[D2];
#pragma unroll
    for (int m = 0; m < D2; ++m)
      h2[m] = sm[Sm::B2 + m];
#pragma unroll 1
    for (int j = 0; j < D1; ++j) {
      float v = sm[Sm::B1 + j];
      const float4 *w1 = reinterpret_cast<const float4 *>(sm + Sm::W1 + j * Z);
#pragma unroll
      for (int k = 0; k < Z / 4; ++k) {
        const float4 q4 = w1[k];
        v = fmaf(q4.x, z[4 * k], v);
        v = fmaf(q4.y, z[4 * k + 1], v);
        v = fmaf(q4.z, z[4 * k + 2], v);
        v = fmaf(q4.w, z[4 * k + 3], v);
      }
      v = fmaxf(v, 0.f);
      const float4 *w2 =
          reinterpret_cast<const float4 *>(sm + Sm::W2T + j * D2);
#pragma unroll
      for (int m = 0; m < D2 / 4; ++m) {
        const float4 q4 = w2[m];
        h2[4 * m] = fmaf(q4.x, v, h2[4 * m]);
        h2[4 * m + 1] = fmaf(q4.y, v, h2[4 * m + 1]);
        h2[4 * m + 2] = fmaf(q4.z, v, h2[4 * m + 2]);
        h2[4 * m + 3] = fmaf(q4.w, v, h2[4 * m + 3]);
      }
    }
    float l0 = sm[Sm::B3], l1 = sm[Sm::B3 + 1];
#pragma unroll
    for (int m = 0; m < D2; ++m) {
      const float v = fmaxf(h2[m], 0.f);
      l0 = fmaf(sm[Sm::W3 + m], v, l0);
      l1 = fmaf(sm[Sm::W3 + D2 + m], v, l1);
    }
    logits[2 * static_cast<size_t>(q)] = l0;
    logits[2 * static_cast<size_t>(q) + 1] = l1;
  }
}

template <int C, int H, int S, int HB>
void launch_t(const __half *up, const int64_t *xs, const float *fv, int n,
              const float *w, float *logits, cudaStream_t stream) {
  constexpr size_t smem = sizeof(float) * Smem<C, H, S>::TOTAL;
  auto k = fused_head_kernel<C, H, S, HB>;
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize,
                       static_cast<int>(smem));
  int sms = 0;
  int dev = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  const int need = (n + 255) / 256;
  const int grid = need < 4 * sms ? need : 4 * sms;
  k<<<grid, 256, smem, stream>>>(up, xs, fv, n, w, logits);
}

// (C, H, head_bp) of the supported presets; false otherwise
bool launch(int C, int H, int head_bp, const __half *up, const int64_t *xs,
            const float *fv, int n, const float *w, float *logits,
            cudaStream_t stream) {
  if (n <= 0)
    return true;
  if (C == 4 && H == 4 && head_bp == 8)
    launch_t<4, 4, 3, 8>(up, xs, fv, n, w, logits, stream);
  else if (C == 8 && H == 8 && head_bp == 8)
    launch_t<8, 8, 3, 8>(up, xs, fv, n, w, logits, stream);
  else if (C == 8 && H == 8 && head_bp == 16)
    launch_t<8, 8, 6, 16>(up, xs, fv, n, w, logits, stream);
  else if (C == 16 && H == 8 && head_bp == 16)
    launch_t<16, 8, 6, 16>(up, xs, fv, n, w, logits, stream);
  else
    return false;
  return true;
}

size_t weight_count(int C, int H, int head_bp) {
  const int S = (head_bp + 2) / 3, HC = H * C, Z = 2 * C + F;
  return static_cast<size_t>(C * HC + C + 8 * 3 * C + S * C + H * C + H +
                             C * HC + C + F * NF + F + 2 * Z + D1 * Z + D1 +
                             D2 * D1 + D2 + 2 * D2 + 2);
}

namespace {
template <int C, int H, int S, int HB> bool fits_t() {
  return detail::smem_fits(fused_head_kernel<C, H, S, HB>,
                           sizeof(float) * Smem<C, H, S>::TOTAL);
}
} // namespace

bool device_fits(int C, int H, int head_bp) {
  if (C == 4 && H == 4 && head_bp == 8)
    return fits_t<4, 4, 3, 8>();
  if (C == 8 && H == 8 && head_bp == 8)
    return fits_t<8, 8, 3, 8>();
  if (C == 8 && H == 8 && head_bp == 16)
    return fits_t<8, 8, 6, 16>();
  if (C == 16 && H == 8 && head_bp == 16)
    return fits_t<16, 8, 6, 16>();
  return false;
}

bool supported(int C, int H, int head_bp) {
  return (C == 4 && H == 4 && head_bp == 8) ||
         (C == 8 && H == 8 && (head_bp == 8 || head_bp == 16)) ||
         (C == 16 && H == 8 && head_bp == 16);
}

} // namespace fusedhead
} // namespace dgf
