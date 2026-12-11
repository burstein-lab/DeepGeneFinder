#ifndef DGF_OPEN3_GPU_HPP
#define DGF_OPEN3_GPU_HPP

// --partial-genes: 3'-open candidate enumeration on the GPU, from the same
// packed 2-bit sequence + N-mask the ORF finder reads (no host pass over the
// contigs).
//
// Exactly partial::enumerate_open3 (partial_genes_assets.cpp) per contig,
// emitted in the same order (contig ascending; strand +1 then -1; frame 0..2;
// nearest-the-edge start first) and with the same int32 global-coordinate skip
// as InferencePipeline::append_open3_candidates. One warp per (contig, strand,
// frame) walks 32 codons per step back from the frame-aligned 3' edge; a
// ballot finds the first in-frame stop. Pure integer work, so bit-exact.
//
// The packed encoding maps every non-ACGT byte to A and the N-mask flags only
// N/n, so a contig holding any other byte (IUPAC, U, ...: the encoder's
// `exotic` flag) is enumerated on the host instead (the module treats those
// bytes as invalid, never as a codon) and spliced in at its contig position.
//
// Use per batch: host_exotic(n) -> encoder fills it -> launch_count (after the
// sequence H2D on `stream`) -> launch_emit (any time later) -> append.

#include <cstdint>
#include <cuda_runtime.h>
#include <string>
#include <vector>

#include "dgf/device_buffer.hpp"
#include "dgf/types.hpp"

namespace dgf {

class Open3Gpu {
public:
  Open3Gpu() = default;
  ~Open3Gpu();
  Open3Gpu(const Open3Gpu &) = delete;
  Open3Gpu &operator=(const Open3Gpu &) = delete;

  /// Pinned [num_sequences] buffer for SequenceEncoder's exotic_out.
  uint8_t *host_exotic(size_t num_sequences);

  /// Enqueue the per-(contig, strand, frame) count + scan. Work runs on an
  /// internal stream that waits for everything already queued on `after`
  /// (the sequence / offsets / N-mask H2D). start_mask / stop_mask: bit c set
  /// for codon index c = b0<<4 | b1<<2 | b2.
  void launch_count(const uint8_t *d_seq2bit, const uint8_t *d_n_mask,
                    const int64_t *d_offsets, int num_sequences,
                    uint64_t start_mask, uint64_t stop_mask,
                    cudaStream_t after);

  /// Wait for the count, then enqueue the emission + D2H into pinned staging.
  void launch_emit();

  /// GPU candidate count (valid after launch_emit; excludes exotic contigs).
  /// Only a capacity hint for the caller.
  int64_t gpu_total() const { return total_; }
  /// The 3'-open candidate count of the batch launched by launch_count():
  /// waits for the count's D2H (callable from another thread, before
  /// launch_emit; the caller sets the device). 0 if nothing was launched.
  int64_t count() const;
  /// Wait for the D2H and append the candidates to `orfs` (exotic contigs
  /// enumerated on the host from `sequences` with partial::enumerate_open3).
  /// Returns the number appended.
  size_t append(const std::vector<std::string> &sequences,
                const std::vector<int64_t> &offsets, int table, ORFBatch &orfs);

private:
  void ensure_stream();
  // Buffers replaced by a larger one are released in the destructor, not
  // mid-run: cudaFree / cudaFreeHost synchronize the whole device (a regrowth
  // would wait for the in-flight sequence upload). Every regrowth at least
  // doubles the capacity, so the retired buffers of each kind together stay
  // smaller than the live one (retired memory < live memory). They are freed
  // with the object (the pipeline's lifetime), not between genomes: a free
  // there would also stall the other pipelines' work on the device.
  Graveyard retired_;

  CudaStream stream_;
  CudaEvent ev_after_, ev_total_, ev_done_;

  // inputs of the current batch
  const uint8_t *d_seq2bit_ = nullptr, *d_n_mask_ = nullptr;
  const int64_t *d_offsets_ = nullptr;
  int num_seqs_ = 0;
  uint64_t start_mask_ = 0, stop_mask_ = 0;
  bool any_exotic_ = false;

  PinnedBuffer<uint8_t> h_exotic_;
  DeviceBuffer<uint8_t> d_exotic_;

  DeviceBuffer<int64_t> d_task_off_; // [T + 1], exclusive scan of the counts
  // [T] per-task counts, int64 so the scan into d_task_off_ accumulates in
  // int64 (CUB's InclusiveSum accumulates in the input type)
  DeviceBuffer<int64_t> d_count_;
  DeviceBuffer<char> d_cub_;
  PinnedBuffer<int64_t> h_total_;    // 1
  PinnedBuffer<int64_t> h_task_off_; // [T + 1], only with exotic contigs

  // device output + pinned staging, SoA
  int64_t total_ = 0;
  DeviceBuffer<int32_t> d_start_, d_stop_, d_sid_;
  DeviceBuffer<int8_t> d_strand_, d_frame_;
  PinnedBuffer<int32_t> h_start_, h_stop_, h_sid_;
  PinnedBuffer<int8_t> h_strand_, h_frame_;
};

} // namespace dgf

#endif // DGF_OPEN3_GPU_HPP
