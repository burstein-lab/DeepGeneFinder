#ifndef DGF_ORF_FINDER_CUH
#define DGF_ORF_FINDER_CUH

#include <cstdint>
#include <cuda_runtime.h>
#include <memory>
#include <vector>

#include "dgf/config.hpp"
#include "dgf/device_buffer.hpp"
#include "dgf/types.hpp"

namespace dgf {

struct NextStopPlan; // plan_chunks (below)

/**
 * GPU-accelerated ORF finder (next-stop table).
 *
 * Every start codon is paired with its first in-frame stop in O(1): a
 * reverse min-scan over per-frame stop keys gives each codon slot the next
 * in-frame stop, and the start/stop pairs that pass the length window and
 * the N mask are emitted. Default: one fused scan + emit kernel per chunk;
 * DGF_ORF_FUSED=0: a keys kernel, a CUB scan and a start kernel. Both
 * strands; (sequence, strand) segments are launched in chunks.
 */
class ORFFinder {
public:
  /**
   * Result structure containing ORFs on GPU (a view of the finder's buffers,
   * valid until the next find() / reserve()).
   */
  struct GPUResult {
    int32_t *starts;           // [num_orfs]
    int32_t *stops;            // [num_orfs]
    int32_t *seq_ids;          // [num_orfs]
    int8_t *strands;           // [num_orfs]
    int8_t *frames;            // [num_orfs]
    unsigned long long *count; // Atomic counter (counts past capacity)
    int max_orfs;              // Allocated capacity
    int actual_count =
        0; // Host-side count set by find(), avoids extra D2H sync

    // Copy results to host
    ORFBatch to_host(cudaStream_t stream = nullptr) const;
  };

  explicit ORFFinder(const ORFFinderConfig &config = ORFFinderConfig());
  ~ORFFinder();

  // Neither copyable nor movable (owned through a unique_ptr)
  ORFFinder(const ORFFinder &) = delete;
  ORFFinder &operator=(const ORFFinder &) = delete;
  ORFFinder(ORFFinder &&) = delete;
  ORFFinder &operator=(ORFFinder &&) = delete;

  /**
   * Find all ORFs in the given sequences.
   *
   * @param seq2bit_gpu     2-bit encoded sequences [total_bases / 4] packed
   * @param seq_offsets_gpu Sequence start offsets [num_sequences + 1]
   * @param num_sequences   Number of sequences
   * @param stream          CUDA stream for async execution
   * @return GPU result with ORF data
   */
  const GPUResult &
  find(const uint8_t *seq2bit_gpu, const int64_t *seq_offsets_gpu,
       int num_sequences, cudaStream_t stream = nullptr,
       const uint8_t *n_mask_gpu = nullptr,
       // Host copy of seq_offsets_gpu: if non-null, avoids a D2H + sync of
       // the offsets. Must point to at least (num_sequences+1) entries.
       const int64_t *host_offsets = nullptr, int host_offsets_count = 0);

  /**
   * Find ORFs and copy results to host synchronously.
   */
  ORFBatch find_sync(const uint8_t *seq2bit_gpu, const int64_t *seq_offsets_gpu,
                     int num_sequences);

  // Access configuration
  const ORFFinderConfig &config() const { return config_; }

  // Get maximum allocated ORFs
  int max_orfs() const { return max_orfs_; }
  // Reserve the result rows for a batch of `total_bases` bases (an estimate;
  // find() regrows to the exact count when a batch has more). Grow-only;
  // synchronizes `stream` when it reallocates.
  void presize(int64_t total_bases, cudaStream_t stream);

  // Resize internal buffers
  void reserve(int max_orfs);

  // Switch the stop-codon set in place (re-uploads the 64-byte codon LUT on
  // `stream` and synchronizes it); the result rows and scratch are kept.
  void set_stop_codons(bool use_taa, bool use_tag, bool use_tga,
                       cudaStream_t stream);

  // Rows reserved for a batch of `total_bases` bases.
  static int64_t estimate_rows(int64_t total_bases);

private:
  ORFFinderConfig config_;
  int max_orfs_ = 0;

  // GPU buffers: the result rows (result_ views them) and the row counter
  struct Rows {
    DeviceBuffer<int32_t> starts, stops, seq_ids;
    DeviceBuffer<int8_t> strands, frames;
  } rows_;
  DeviceBuffer<unsigned long long> count_;
  GPUResult result_{};

  // Codon lookup table on GPU (64 entries)
  DeviceBuffer<uint8_t> codon_lut_gpu_;

  // Initialize codon LUT
  void init_codon_lut();
  void free_rows();
  // Row ceiling: config_.max_total_orfs, at most INT32_MAX.
  int64_t max_rows_limit() const;
  // One scan over every sequence (both strands) into result_.
  void launch_scan(const uint8_t *seq2bit_gpu, const int64_t *seq_offsets_gpu,
                   const int64_t *h_offsets, int num_sequences,
                   const uint8_t *n_mask_gpu, cudaStream_t stream);

  // Scratch for the next-stop-table ORF path (lazily allocated).
  struct NextStopScratch;
  std::shared_ptr<NextStopScratch> ns_;
  // All sequences in segmented launches (chunks of (sequence, strand) pairs).
  void launch_next_stop_batched(const uint8_t *seq2bit_gpu,
                                const int64_t *seq_offsets_gpu,
                                const int64_t *h_offsets, int num_sequences,
                                const uint8_t *n_mask_gpu, cudaStream_t stream);
  void ensure_next_stop_scratch(size_t n, cudaStream_t stream);
  // Upload the plan's segment tables (slot / position offsets, segment
  // codes); `keys`: also grow the key + scan scratch for its largest chunk
  // (the unfused path).
  void upload_tables(const NextStopPlan &plan, cudaStream_t stream, bool keys);
};

// The batched next-stop path's launch plan: consecutive (sequence, strand)
// segments (sequences of >= 3 bases, forward then reverse) grouped into
// chunks of <= budget slots (3 per codon position; a longer single segment
// gets a chunk of its own) and < max_segs segments. slot_off / pos_off hold
// each chunk's nseg + 1 running slot / position offsets back to back (chunk c
// from tab0); `code` (an output parameter: the caller's persistent table)
// gets seq_idx * 2 + strand_bit per segment (chunk c from seg0). Pure host
// function (CPU-tested); throws for a sequence whose slots overflow int.
struct NextStopChunk {
  size_t seg0, nseg, tab0;
  int64_t slots, positions;
};
struct NextStopPlan {
  std::vector<NextStopChunk> chunks;
  std::vector<int64_t> slot_off, pos_off;
  int64_t max_slots = 0;
};
NextStopPlan plan_chunks(const int64_t *h_offsets, int num_sequences,
                         int64_t budget, int max_segs,
                         std::vector<int32_t> &code);

// ============================================================================
// Utility Functions
// ============================================================================

/**
 * Build codon lookup table.
 * Returns 64-byte array where index = (base0 << 4) | (base1 << 2) | base2
 * Values: 0 = none, 1 = start codon, 2 = stop codon
 */
void build_codon_lut(uint8_t *lut, bool use_atg = true, bool use_gtg = true,
                     bool use_ttg = true, bool use_taa = true,
                     bool use_tag = true, bool use_tga = true);

} // namespace dgf

#endif // DGF_ORF_FINDER_CUH
