// Fused narrow upstream encoder: the three k=7 dilated conv
// blocks of a C = 4 / 8 / 16 tower in one kernel, with the segment-masked
// encoder's semantics (sentinel tokens and the buffer ends are zero padding;
// block 0 / 1 outputs zeroed at sentinels). fp32 arithmetic, fp16 rows [L][C].
// Weights: W0 [8][7][C] | P0 [8][C] | W1 [7][C][C] | W2 [7][C][C] back to back
// (float32, device).
#ifndef DGF_SRC_FUSED_ENCODER_HPP
#define DGF_SRC_FUSED_ENCODER_HPP
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
namespace dgf {
namespace fusedenc {
size_t weight_count(int C);
/// Whether the current device has the shared memory the kernels need (plain
/// and packed with H pool heads); false: keep the encoder engines.
bool device_fits(int C, int H);
bool launch(int C, const int32_t *tok, long long total, int sentinel,
            const float *weights, __half *out, cudaStream_t stream);

// The masked path's batch in one pass (no int32 copy, no gapped token buffer,
// no output buffer + unpack): window k occupies [dst[k], dst[k] + len[k]) of
// a virtual gapped buffer of `total` positions and reads its tokens from
// tok[src[k] ...] (int8); every other position is the sentinel. Position q
// with 0 <= q - dst2[k] < len2[k] writes map row row2[k] + (q - dst2[k])
// (fp16 [C]) and A[row][h] = sum_c x_c W_attn[h][c] (H * C <= 128) -- the
// rows and A that masked_pack_tokens + launch + masked_unpack_project write,
// bit for bit.
struct Packed {
  const signed char *tok = nullptr;
  const int *src = nullptr, *dst = nullptr, *len = nullptr, *dst2 = nullptr,
            *len2 = nullptr, *row2 = nullptr;
  int nwin = 0;
  float W_attn[128] = {}; // [H][C] pool projection (by value: the kernel
                          // reads it from its parameter bank)
  __half *map = nullptr;
  float *A = nullptr; // [rows][H]
};
bool launch_packed(int C, int H, const Packed &pk, long long total,
                   int sentinel, const float *weights, cudaStream_t stream);
} // namespace fusedenc
} // namespace dgf
#endif
