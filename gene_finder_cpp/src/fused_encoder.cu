#include "fused_encoder.hpp"
#include "smem_fit.cuh"
// The narrow upstream encoder (3 dilated k=7 conv blocks,
// ReLU + residual, no bias / norm; the embedding folded into block 0) as one
// kernel, with MaskedFoldedContigEncoder's semantics: zero padding outside the
// buffer, block 0 / 1 outputs zeroed at sentinel tokens. fp32 arithmetic, fp16
// output rows [L][C].

namespace dgf {
namespace fusedenc {

constexpr int K = 7;
constexpr int D0 = 1, D1 = 4, D2 = 16;
constexpr int R0 = 3 * D0, R1 = 3 * D1, R2 = 3 * D2;

template <int C> struct Tile;
template <> struct Tile<4> {
  static constexpr int value = 1024;
};
template <> struct Tile<8> {
  static constexpr int value = 512;
};
template <> struct Tile<16> {
  static constexpr int value = 384;
};

template <int C> __host__ __device__ constexpr int h1n() {
  return Tile<C>::value + 2 * R2;
}
template <int C> __host__ __device__ constexpr int h0n() {
  return h1n<C>() + 2 * R1;
}
template <int C> __host__ __device__ constexpr int tn() {
  return h0n<C>() + 2 * R0;
}
// Dynamic shared memory (both modes; the packed mode's window table is a
// small static array, not dynamic memory).
template <int C> constexpr size_t smem_bytes() {
  return sizeof(float) *
             (8 * K * C + 8 * C + 2 * K * C * C + C * h0n<C>() + C * h1n<C>()) +
         sizeof(int) * tn<C>();
}

// Packed mode: the windows that intersect a tile (usually a few) are staged
// in shared memory once per block; more than kWinMax -> the global table.
constexpr int kWinMax = 16;
struct WinTab {
  int first, count; // windows [first, first + count) of the global table
  int dst[kWinMax], len[kWinMax], src[kWinMax], dst2[kWinMax], len2[kWinMax],
      row2[kWinMax];
};

// last k with dst[k] <= p, or -1 (dst ascending)
__device__ __forceinline__ int find_window(const int *__restrict__ dst,
                                           int nwin, int p) {
  int lo = 0, hi = nwin;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (dst[mid] <= p)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo - 1;
}

// Window of packed position p (index into the staged rows when staged, else
// into the global table; -1: before the first window).
__device__ __forceinline__ int window_of(const WinTab &t, const Packed &pk,
                                         int p) {
  return t.count <= kWinMax ? find_window(t.dst, t.count, p)
                            : find_window(pk.dst, pk.nwin, p);
}

// Map row of packed position p (inside its window's valid rows), else -1.
__device__ __forceinline__ int row_of(const WinTab &t, const Packed &pk,
                                      int p) {
  const int i = window_of(t, pk, p);
  if (i < 0)
    return -1;
  const bool st = t.count <= kWinMax;
  const int r2 = p - (st ? t.dst2[i] : pk.dst2[i]);
  return r2 >= 0 && r2 < (st ? t.len2[i] : pk.len2[i])
             ? (st ? t.row2[i] : pk.row2[i]) + r2
             : -1;
}

// One output row: plain mode -> out[q]; packed mode -> map row `row` (none
// when -1) and its projection sum_c x_c W[h][c] over the fp16 values x (the
// ascending chain of masked_unpack_project) into `a` (H floats).
template <int C, int H>
__device__ __forceinline__ void store_row(const __half *v, long long q, int row,
                                          __half *out, const Packed &pk,
                                          float *a) {
  __half *dst;
  if constexpr (H == 0) {
    dst = out + q * C;
  } else {
    if (row < 0)
      return;
    dst = pk.map + static_cast<long long>(row) * C;
  }
  if constexpr (C % 8 == 0) {
#pragma unroll
    for (int o = 0; o < C; o += 8)
      *reinterpret_cast<uint4 *>(dst + o) =
          *reinterpret_cast<const uint4 *>(v + o);
  } else {
    *reinterpret_cast<uint2 *>(dst) = *reinterpret_cast<const uint2 *>(v);
  }
  if constexpr (H > 0) {
    __align__(16) float acc[H];
#pragma unroll
    for (int h = 0; h < H; ++h)
      acc[h] = 0.0f;
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const float x = __half2float(v[c]);
#pragma unroll
      for (int h = 0; h < H; ++h)
        acc[h] += x * pk.W_attn[h * C + c];
    }
#pragma unroll
    for (int h4 = 0; h4 < H / 4; ++h4)
      reinterpret_cast<float4 *>(a)[h4] =
          *reinterpret_cast<const float4 *>(acc + 4 * h4);
  }
}

// W0 [8][K][C], P0 [8][C], W1 / W2 [K][Cin][Cout] (fp32, device)
template <int C, int H>
__global__ void __launch_bounds__(256)
    fused_encoder_kernel(const int32_t *__restrict__ tok, long long total,
                         int sentinel, const float *__restrict__ gW0,
                         const float *__restrict__ gP0,
                         const float *__restrict__ gW1,
                         const float *__restrict__ gW2,
                         __half *__restrict__ out, Packed pk) {
  constexpr int TILE = Tile<C>::value, H1N = h1n<C>(), H0N = h0n<C>(),
                TN = tn<C>();
  extern __shared__ float sm[];
  float *sW0 = sm, *sP0 = sW0 + 8 * K * C, *sW1 = sP0 + 8 * C,
        *sW2 = sW1 + K * C * C;
  float *h0 = sW2 + K * C * C; // [C][H0N]
  float *h1 = h0 + C * H0N;    // [C][H1N]
  int *st = reinterpret_cast<int *>(h1 + C * H1N);
  const long long base = static_cast<long long>(blockIdx.x) * TILE;
  const long long t0 = base - (R2 + R1 + R0);
  for (int i = threadIdx.x; i < 8 * K * C; i += blockDim.x)
    sW0[i] = gW0[i];
  for (int i = threadIdx.x; i < 8 * C; i += blockDim.x)
    sP0[i] = gP0[i];
  for (int i = threadIdx.x; i < K * C * C; i += blockDim.x) {
    sW1[i] = gW1[i];
    sW2[i] = gW2[i];
  }
  // packed: the windows that intersect this tile's positions [t0, t0 + TN),
  // found once and staged (a search of the global table per position stalled
  // every block before its compute)
  __shared__ WinTab wt;
  if constexpr (H > 0) {
    if (threadIdx.x == 0) {
      const long long last = total - 1;
      const int qa = static_cast<int>(t0 < 0 ? 0 : (t0 > last ? last : t0));
      const long long tb = t0 + TN - 1;
      const int qb = static_cast<int>(tb < 0 ? 0 : (tb > last ? last : tb));
      const int ka = find_window(pk.dst, pk.nwin, qa);
      const int kb = find_window(pk.dst, pk.nwin, qb);
      wt.first = ka < 0 ? 0 : ka;
      wt.count = kb - wt.first + 1; // 0 when no window starts by qb
    }
    __syncthreads();
    if (wt.count <= kWinMax)
      for (int i = threadIdx.x; i < wt.count; i += blockDim.x) {
        const int k = wt.first + i;
        wt.dst[i] = pk.dst[k];
        wt.len[i] = pk.len[k];
        wt.src[i] = pk.src[k];
        wt.dst2[i] = pk.dst2[k];
        wt.len2[i] = pk.len2[k];
        wt.row2[i] = pk.row2[k];
      }
    __syncthreads();
  }
  for (int j = threadIdx.x; j < TN; j += blockDim.x) {
    const long long q = t0 + j;
    int v = -1; // -1: outside the buffer (zero padding)
    if (q >= 0 && q < total) {
      if constexpr (H == 0) {
        v = tok[q];
      } else { // the window's token, else the sentinel
        const int p = static_cast<int>(q);
        const int i = window_of(wt, pk, p);
        v = sentinel;
        if (i >= 0) {
          const bool sg = wt.count <= kWinMax;
          const int r = p - (sg ? wt.dst[i] : pk.dst[i]);
          if (r < (sg ? wt.len[i] : pk.len[i]))
            v = pk.tok[(sg ? wt.src[i] : pk.src[i]) + r];
        }
      }
    }
    st[j] = v;
  }
  __syncthreads();
  // block 0 at positions base - R2 - R1 + j
  for (int j = threadIdx.x; j < H0N; j += blockDim.x) {
    const int c0 = st[j + R0];
    if (c0 < 0 || c0 == sentinel) {
#pragma unroll
      for (int o = 0; o < C; ++o)
        h0[o * H0N + j] = 0.f;
      continue;
    }
    float acc[C];
#pragma unroll
    for (int o = 0; o < C; ++o)
      acc[o] = 0.f;
#pragma unroll
    for (int k = 0; k < K; ++k) {
      const int ck = st[j + k * D0];
      if (ck >= 0) {
        const float *w = sW0 + (ck * K + k) * C;
#pragma unroll
        for (int o = 0; o < C; ++o)
          acc[o] += w[o];
      }
    }
#pragma unroll
    for (int o = 0; o < C; ++o)
      h0[o * H0N + j] = fmaxf(acc[o], 0.f) + sP0[c0 * C + o];
  }
  __syncthreads();
  if constexpr (C <=
                8) { // 4 positions per thread: each weight read feeds 4 FMAs
    // block 1 at positions base - R2 + j, 4 consecutive positions per thread
    // (16-byte aligned float4 rows)
    for (int j = 4 * threadIdx.x; j < H1N; j += 4 * blockDim.x) {
      float acc[4][C];
#pragma unroll
      for (int p = 0; p < 4; ++p)
#pragma unroll
        for (int o = 0; o < C; ++o)
          acc[p][o] = 0.f;
#pragma unroll
      for (int k = 0; k < K; ++k)
#pragma unroll
        for (int i = 0; i < C; ++i) {
          const float4 x =
              *reinterpret_cast<const float4 *>(h0 + i * H0N + j + k * D1);
          const float *w = sW1 + (k * C + i) * C;
#pragma unroll
          for (int o = 0; o < C; ++o) {
            const float wo = w[o];
            acc[0][o] = fmaf(x.x, wo, acc[0][o]);
            acc[1][o] = fmaf(x.y, wo, acc[1][o]);
            acc[2][o] = fmaf(x.z, wo, acc[2][o]);
            acc[3][o] = fmaf(x.w, wo, acc[3][o]);
          }
        }
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int jp = j + p;
        const int cq = st[jp + R1 + R0];
        const bool live = !(cq < 0 || cq == sentinel);
#pragma unroll
        for (int o = 0; o < C; ++o)
          h1[o * H1N + jp] =
              live ? fmaxf(acc[p][o], 0.f) + h0[o * H0N + jp + R1] : 0.f;
      }
    }
  } else { // C = 16: one position per thread (4 would spill registers)
    // block 1 at positions base - R2 + j
    for (int j = threadIdx.x; j < H1N; j += blockDim.x) {
      const int cq = st[j + R1 + R0];
      if (cq < 0 || cq == sentinel) {
#pragma unroll
        for (int o = 0; o < C; ++o)
          h1[o * H1N + j] = 0.f;
        continue;
      }
      float acc[C];
#pragma unroll
      for (int o = 0; o < C; ++o)
        acc[o] = 0.f;
#pragma unroll
      for (int k = 0; k < K; ++k)
#pragma unroll
        for (int i = 0; i < C; ++i) {
          const float x = h0[i * H0N + j + k * D1];
          const float *w = sW1 + (k * C + i) * C;
#pragma unroll
          for (int o = 0; o < C; ++o)
            acc[o] = fmaf(x, w[o], acc[o]);
        }
#pragma unroll
      for (int o = 0; o < C; ++o)
        h1[o * H1N + j] = fmaxf(acc[o], 0.f) + h0[o * H0N + j + R1];
    }
  }
  __syncthreads();
  // packed: the tile's A rows are staged in h0 (dead in block 2; one pass of
  // the 4-position loop per thread) and written out coalesced below, when
  // they fit
  constexpr bool kStageA =
      H > 0 && C <= 8 && TILE <= 4 * 256 && TILE * H <= C * H0N;
  if constexpr (C <= 8) {
    // block 2 at positions base + j, 4 per thread
    for (int j = 4 * threadIdx.x; j < TILE; j += 4 * blockDim.x) {
      if (base + j >= total)
        break;
      float acc[4][C];
#pragma unroll
      for (int p = 0; p < 4; ++p)
#pragma unroll
        for (int o = 0; o < C; ++o)
          acc[p][o] = 0.f;
#pragma unroll
      for (int k = 0; k < K; ++k)
#pragma unroll
        for (int i = 0; i < C; ++i) {
          const float4 x =
              *reinterpret_cast<const float4 *>(h1 + i * H1N + j + k * D2);
          const float *w = sW2 + (k * C + i) * C;
#pragma unroll
          for (int o = 0; o < C; ++o) {
            const float wo = w[o];
            acc[0][o] = fmaf(x.x, wo, acc[0][o]);
            acc[1][o] = fmaf(x.y, wo, acc[1][o]);
            acc[2][o] = fmaf(x.z, wo, acc[2][o]);
            acc[3][o] = fmaf(x.w, wo, acc[3][o]);
          }
        }
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const long long q = base + j + p;
        if (q >= total)
          break;
        __align__(16) __half v[C];
#pragma unroll
        for (int o = 0; o < C; ++o)
          v[o] =
              __float2half_rn(fmaxf(acc[p][o], 0.f) + h1[o * H1N + j + p + R2]);
        if constexpr (H == 0) {
          store_row<C, H>(v, q, -1, out, pk, nullptr);
        } else {
          const int row = row_of(wt, pk, static_cast<int>(q));
          store_row<C, H>(v, q, row, out, pk,
                          kStageA ? h0 + (j + p) * H
                                  : pk.A + static_cast<long long>(row) * H);
        }
      }
    }
    if constexpr (kStageA) { // one float4 per thread, consecutive addresses
      __syncthreads();
      for (int e = threadIdx.x; e < TILE * (H / 4); e += blockDim.x) {
        const int jo = e / (H / 4), h4 = e % (H / 4);
        const long long q = base + jo;
        const int row = q < total ? row_of(wt, pk, static_cast<int>(q)) : -1;
        if (row >= 0)
          reinterpret_cast<float4 *>(pk.A +
                                     static_cast<long long>(row) * H)[h4] =
              reinterpret_cast<const float4 *>(h0 + jo * H)[h4];
      }
    }
  } else {
    // block 2 at positions base + j
    for (int j = threadIdx.x; j < TILE; j += blockDim.x) {
      const long long q = base + j;
      if (q >= total)
        break;
      float acc[C];
#pragma unroll
      for (int o = 0; o < C; ++o)
        acc[o] = 0.f;
#pragma unroll
      for (int k = 0; k < K; ++k)
#pragma unroll
        for (int i = 0; i < C; ++i) {
          const float x = h1[i * H1N + j + k * D2];
          const float *w = sW2 + (k * C + i) * C;
#pragma unroll
          for (int o = 0; o < C; ++o)
            acc[o] = fmaf(x, w[o], acc[o]);
        }
      // one 8 / 16-byte store per 4 channels / 8 channels (rows are C * 2
      // bytes, so aligned)
      __align__(16) __half v[C];
#pragma unroll
      for (int o = 0; o < C; ++o)
        v[o] = __float2half_rn(fmaxf(acc[o], 0.f) + h1[o * H1N + j + R2]);
      if constexpr (H == 0) {
        store_row<C, H>(v, q, -1, out, pk, nullptr);
      } else {
        const int row = row_of(wt, pk, static_cast<int>(q));
        store_row<C, H>(v, q, row, out, pk,
                        pk.A + static_cast<long long>(row) * H);
      }
    }
  }
}

size_t weight_count(int C) {
  return static_cast<size_t>(8 * K * C + 8 * C + 2 * K * C * C);
}

namespace {

template <int C, int H>
void go(const int32_t *tok, long long total, int sentinel, const float *weights,
        __half *out, const Packed &pk, cudaStream_t stream) {
  const float *W0 = weights, *P0 = W0 + 8 * K * C, *W1 = P0 + 8 * C,
              *W2 = W1 + K * C * C;
  constexpr size_t smem = smem_bytes<C>();
  constexpr int tile = Tile<C>::value;
  auto kernel = fused_encoder_kernel<C, H>;
  cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                       static_cast<int>(smem));
  const unsigned grid = static_cast<unsigned>((total + tile - 1) / tile);
  kernel<<<grid, 256, smem, stream>>>(tok, total, sentinel, W0, P0, W1, W2, out,
                                      pk);
}

template <int H>
bool go_c(int C, const int32_t *tok, long long total, int sentinel,
          const float *weights, __half *out, const Packed &pk,
          cudaStream_t stream) {
  switch (C) {
  case 4:
    go<4, H>(tok, total, sentinel, weights, out, pk, stream);
    return true;
  case 8:
    go<8, H>(tok, total, sentinel, weights, out, pk, stream);
    return true;
  case 16:
    go<16, H>(tok, total, sentinel, weights, out, pk, stream);
    return true;
  default:
    return false;
  }
}

} // namespace

bool launch(int C, const int32_t *tok, long long total, int sentinel,
            const float *weights, __half *out, cudaStream_t stream) {
  if (C != 4 && C != 8 && C != 16)
    return false;
  if (total <= 0)
    return true;
  return go_c<0>(C, tok, total, sentinel, weights, out, Packed{}, stream);
}

bool launch_packed(int C, int H, const Packed &pk, long long total,
                   int sentinel, const float *weights, cudaStream_t stream) {
  if ((C != 4 && C != 8 && C != 16) || (H != 4 && H != 8) ||
      C * H > static_cast<int>(sizeof(pk.W_attn) / sizeof(float)))
    return false;
  if (total <= 0 || pk.nwin <= 0)
    return true;
  return H == 4 ? go_c<4>(C, nullptr, total, sentinel, weights, nullptr, pk,
                          stream)
                : go_c<8>(C, nullptr, total, sentinel, weights, nullptr, pk,
                          stream);
}

namespace {
template <int C> bool fits_c(int H) {
  constexpr size_t smem = smem_bytes<C>();
  return detail::smem_fits(fused_encoder_kernel<C, 0>, smem) &&
         (H == 4   ? detail::smem_fits(fused_encoder_kernel<C, 4>, smem)
          : H == 8 ? detail::smem_fits(fused_encoder_kernel<C, 8>, smem)
                   : true);
}
} // namespace

bool device_fits(int C, int H) {
  switch (C) {
  case 4:
    return fits_c<4>(H);
  case 8:
    return fits_c<8>(H);
  case 16:
    return fits_c<16>(H);
  default:
    return false;
  }
}

} // namespace fusedenc
} // namespace dgf
