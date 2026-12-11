// Wide fused fusion network (sidecar "head_fused", file magic DGFW): the
// fusion step of a concat-head up + start model with C = 32 / 48 / 64 / 96 /
// 128 towers in three CUDA kernels instead of the fusion engine:
//   1. the start tower + its attention pool (fused_start_pool.cu) ->
//      start_preproj [n][H*C] fp16;
//   2. both head_proj layers on tensor cores (fp16 inputs and weights, fp32
//      accumulation) -> z [n][2C] fp32 (up, start);
//   3. feature_proj + ReLU, LayerNorm and the 96 -> 48 -> 2 MLP in fp32 ->
//      logits [n][2].
// Weights: export_single_pass.write_fused_head (file layout there).
#ifndef DGF_SRC_FUSED_HEAD_WIDE_HPP
#define DGF_SRC_FUSED_HEAD_WIDE_HPP
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
namespace dgf {
namespace fusedheadw {
bool supported(int C, int H, int head_bp);
/// Whether the current device has the kernels' shared memory; false: keep
/// the fusion engine.
bool device_fits(int C, int H, int head_bp);
// float32 / float16 parts of the weights file
size_t f32_count(int C, int H, int head_bp);
size_t f16_count(int C, int H);
// rows of the z buffer for n candidates (a multiple of the GEMM tile)
size_t z_rows(int n);
// up [n][H*C] fp16, xs [n][head_bp] int64, fv [n][4] -> logits [n][2];
// start_preproj [n][H*C] and z [z_rows(n)][2C] are scratch
bool launch(int C, int H, int head_bp, const __half *up, const int64_t *xs,
            const float *fv, int n, const float *w32, const __half *w16,
            __half *start_preproj, float *z, float *logits,
            cudaStream_t stream);
} // namespace fusedheadw
} // namespace dgf
#endif
