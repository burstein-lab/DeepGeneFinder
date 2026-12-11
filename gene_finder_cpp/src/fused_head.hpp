// Fused single-pass fusion network (concat head over the up + start towers + 4
// codon features, 96 -> 48 -> 2 classifier): one CUDA kernel, one thread per
// candidate, fp32, instead of the fusion engine. Inputs are the fusion engine's
// (up_preproj [n][H*C] fp16, x_start [n][head_bp] int64, fv [n][4]); output
// logits [n][2] fp32. Weights: export_single_pass.write_fused_head (file layout
// there).
#ifndef DGF_SRC_FUSED_HEAD_HPP
#define DGF_SRC_FUSED_HEAD_HPP
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
namespace dgf {
namespace fusedhead {
size_t weight_count(int C, int H, int head_bp);
bool supported(int C, int H, int head_bp);
/// Whether the current device has the kernel's shared memory (e.g. C = 16:
/// ~80 KB, more than sm_75's 64 KB); false: keep the fusion engine.
bool device_fits(int C, int H, int head_bp);
bool launch(int C, int H, int head_bp, const __half *up, const int64_t *xs,
            const float *fv, int n, const float *w, float *logits,
            cudaStream_t stream);
} // namespace fusedhead
} // namespace dgf
#endif
