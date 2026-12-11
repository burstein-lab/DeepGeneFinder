// Canonical candidate sort on the GPU (pipeline_candidates.cpp canonicalize):
// the ORF finder's rows, still on the device, sorted by (seq, strand bit,
// uint32 stop, uint32 start, row index) -- the order of the host bucket sort
// (canon_sort_staged) -- with the N-filter's dropped rows removed.
#ifndef DGF_SRC_CANON_SORT_GPU_HPP
#define DGF_SRC_CANON_SORT_GPU_HPP

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace dgf {

/// Device scratch canon_sort_gpu needs for n rows of nseq contigs (0 when it
/// would not run: n == 0, n > INT32_MAX, nseq == 0, or a CUB query fails).
size_t canon_sort_gpu_bytes(size_t n, uint32_t nseq);

/// Writes the kept rows (all n when keep is null; else those with keep[i] !=
/// 0), sorted, over [0, *m) of the five device arrays ([*m, n) is left
/// unspecified) and sets *m to the number of kept rows. Two stable CUB radix
/// passes over the row index (start, then seq | strand | stop), so
/// exact-duplicate rows keep their index order.
/// `scratch` (device, `scratch_bytes`): used when large enough
/// (canon_sort_gpu_bytes), else scratch is allocated (stream-ordered) for the
/// call. Returns false with the arrays untouched when a seq id is >= nseq, n
/// does not fit int32, or an allocation / CUDA call fails (cudaGetLastError
/// is cleared); the caller then sorts on the host. Throws if the copy of the
/// sorted rows back over the inputs fails (they are no longer intact).
/// Synchronizes `stream`.
bool canon_sort_gpu(int32_t *starts, int32_t *stops, int32_t *seq_ids,
                    int8_t *strands, int8_t *frames, const uint8_t *keep,
                    size_t n, uint32_t nseq, void *scratch,
                    size_t scratch_bytes, size_t *m, cudaStream_t stream);

} // namespace dgf

#endif // DGF_SRC_CANON_SORT_GPU_HPP
