// Fused start-tower attention pool (part of the wide fused head,
// fused_head_wide.cu): the start tower (1 block, k3 s3 conv + ReLU), its
// positional add and the masked multi-head attention pool in one CUDA kernel,
// one warp per candidate, fp32, emitting start_preproj [n][H*C] fp16 (the
// pre-head_proj pooled vector, head-major) -- the start counterpart of the
// fused up pool's up_preproj. Tables: export_single_pass.start_pool_tables.
#ifndef DGF_SRC_FUSED_START_POOL_HPP
#define DGF_SRC_FUSED_START_POOL_HPP
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
namespace dgf {
namespace startpool {
// float count of the tables (R [512][C], POS [S][C], T1 [512][H], T2 [S][H])
size_t weight_count(int C, int H, int S);
// C <= 128 channels, H = 4 or 8 heads, S = ceil(head_bp / 3) <= 32 codons
bool supported(int C, int H, int head_bp);
// xs [n][head_bp] int64 tokens (0 = pad) -> out [n][H*C] fp16
bool launch(int C, int H, int head_bp, const int64_t *xs, int n, const float *w,
            __half *out, cudaStream_t stream);
} // namespace startpool
} // namespace dgf
#endif
