#include "dgf/env.hpp"
#include "orf_finder.cuh"

#include <cub/cub.cuh>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

#include "codon_index.cuh"
#include "dgf/cuda_utils.hpp"
#include "profiling.hpp"

namespace dgf {

namespace {
// The per-(contig, strand) next-stop scratch holds 3 * ceil(L / 3) int slots,
// indexed with int: the padded length, not L, must fit in an int
// (L = 2^31 - 1 itself pads to 2^31 + 1).
inline bool slots_fit_int(int64_t seq_len) {
  return 3 * ((seq_len + 2) / 3) <= static_cast<int64_t>(INT_MAX);
}
inline void check_slot_range(int64_t seq_len) {
  if (!slots_fit_int(seq_len))
    throw std::runtime_error("sequence of " + std::to_string(seq_len) +
                             " bases: too long (at most " +
                             std::to_string(INT_MAX - 1) + ")");
}

constexpr uint8_t CODON_NONE = 0;
constexpr uint8_t CODON_START = 1;
constexpr uint8_t CODON_STOP = 2;
} // namespace

// 6-bit codon index = (base0 << 4) | (base1 << 2) | base2, with A=0 C=1 G=2
// T=3.
void build_codon_lut(uint8_t *lut, bool use_atg, bool use_gtg, bool use_ttg,
                     bool use_taa, bool use_tag, bool use_tga) {
  for (int i = 0; i < 64; i++) {
    lut[i] = CODON_NONE;
  }

  if (use_atg)
    lut[detail::kATG] = CODON_START;
  if (use_gtg)
    lut[detail::kGTG] = CODON_START;
  if (use_ttg)
    lut[detail::kTTG] = CODON_START;

  // Stops are configurable so callers can drive the scan with set-B {TAA,
  // TAG} for tables 4/25 (TGA is sense there) vs the default table-11 set
  // {TAA, TAG, TGA}.
  if (use_taa)
    lut[detail::kTAA] = CODON_STOP;
  if (use_tag)
    lut[detail::kTAG] = CODON_STOP;
  if (use_tga)
    lut[detail::kTGA] = CODON_STOP;
}

// --- next-stop-table ORF path ----------------------------------------------
// Every start is paired with its first in-frame stop (the usual length /
// N-mask / coordinate rules) in O(1) per start: a reverse min-scan gives each
// position its first in-frame stop. Layout: frame
// f's codon slots k (p = f + 3k) at index f*M + (M-1-k), so an inclusive
// min-scan over the array yields min over k' >= k within frame f. Keys carry a
// descending region rank in the high bits (see the segmented launches below),
// so values carried over from earlier frames always lose (and are detected as
// "no stop").
//
// Keys are 32-bit when the chunk allows it (3 * nseg ranks above the bits of
// its longest segment's positions fit in 32 bits): half the key + scan memory
// traffic of the 64-bit keys (rank << 40 | p), which the other chunks keep.
// Same scan, same pairing: identical ORFs.
namespace {
constexpr int NS_SHIFT = 40; // 64-bit keys: rank << 40 | p
template <typename K> struct NsInf;
template <> struct NsInf<uint32_t> {
  static constexpr uint32_t value = 0xFFFFFFFFu;
};
template <> struct NsInf<int64_t> {
  static constexpr int64_t value = INT64_MAX;
};
struct NsMin {
  template <typename K>
  __device__ __forceinline__ K operator()(K a, K b) const {
    return a < b ? a : b;
  }
};
__device__ __forceinline__ uint8_t
ns_codon_type(const uint8_t *seq2bit, const uint8_t *lut, const uint8_t *n_mask,
              int64_t seq_start, int64_t seq_end, int64_t p, int8_t strand) {
  const int ci = strand == 1 ? detail::codon_at(seq2bit, seq_start + p)
                             : detail::rc_codon_at(seq2bit, seq_end - 3 - p);
  uint8_t ty = lut[ci];
  if (n_mask && ty != CODON_NONE) {
    int64_t b = strand == 1 ? seq_start + p : seq_end - 3 - p;
    if (n_mask[b] | n_mask[b + 1] | n_mask[b + 2])
      ty = CODON_NONE;
  }
  return ty;
}
// Segmented launches: one launch covers a chunk of (sequence, strand)
// segments. Segment s owns slots [slot_off[s], slot_off[s+1]) laid out as
// above (frame f's slot k at slot_off[s] + f*M + (M-1-k)) and
// start positions [pos_off[s], pos_off[s+1]). The key's high bits hold the
// descending region rank G-1-(3s+f) (G = 3 * segments in the chunk), so one
// chunk-wide inclusive min-scan equals the per-(sequence, strand) scans:
// values carried in from earlier regions (other frames or other segments)
// always lose to the region's own stops and are detected as "no stop".
// seg_code = seq_idx * 2 + (strand == -1).
__device__ __forceinline__ int ns_find_segment(const int64_t *__restrict__ off,
                                               int nseg, int64_t t) {
  // last s with off[s] <= t (off[0] == 0 <= t < off[nseg])
  int lo = 0, hi = nseg - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (off[mid] <= t)
      lo = mid;
    else
      hi = mid - 1;
  }
  return lo;
}
// Segment of thread t: thread 0 of the block binary-searches the block's first
// index, every thread then walks forward (segments are >= 3 slots/positions
// long, so a walk crosses at most blockDim.x / 3 boundaries).
__device__ __forceinline__ int ns_block_segment(const int64_t *__restrict__ off,
                                                int nseg, int64_t t0,
                                                int64_t t) {
  __shared__ int s_first;
  if (threadIdx.x == 0)
    s_first = ns_find_segment(off, nseg, t0);
  __syncthreads();
  int s = s_first;
  while (s + 1 < nseg && off[s + 1] <= t)
    ++s;
  return s;
}
// The (sequence, strand) of segment s (seg_code = seq_idx * 2 + (strand ==
// -1)), its bounds and M = ceil(len / 3) codon slots per frame: the common
// head of the two segmented kernels.
struct NsSegment {
  int seq_idx;
  int8_t strand;
  int64_t seq_start, seq_end, seq_len, M;
};
__device__ __forceinline__ NsSegment
ns_segment(const int32_t *__restrict__ seg_code,
           const int64_t *__restrict__ seq_offsets, int s) {
  NsSegment g;
  const int32_t code = seg_code[s];
  g.seq_idx = code >> 1;
  g.strand = (code & 1) ? -1 : 1;
  g.seq_start = seq_offsets[g.seq_idx];
  g.seq_end = seq_offsets[g.seq_idx + 1];
  g.seq_len = g.seq_end - g.seq_start;
  g.M = (g.seq_len + 2) / 3;
  return g;
}
template <typename K>
__global__ void ns_keys_seg_kernel(const uint8_t *__restrict__ seq2bit,
                                   const int64_t *__restrict__ seq_offsets,
                                   const uint8_t *__restrict__ lut,
                                   const int64_t *__restrict__ slot_off,
                                   const int32_t *__restrict__ seg_code,
                                   int nseg, const uint8_t *__restrict__ n_mask,
                                   int shift, K *__restrict__ keys) {
  const int64_t t0 = (int64_t)blockIdx.x * blockDim.x;
  const int64_t t = t0 + threadIdx.x;
  const int64_t n = slot_off[nseg];
  const int s = ns_block_segment(slot_off, nseg, t0, t < n ? t : n - 1);
  if (t >= n)
    return;
  const NsSegment g = ns_segment(seg_code, seq_offsets, s);
  const int64_t local = t - slot_off[s];
  const int f = (int)(local / g.M);
  const int64_t k = g.M - 1 - (local % g.M);
  const int64_t p = f + 3 * k;
  K key = NsInf<K>::value;
  if (p + 2 < g.seq_len && ns_codon_type(seq2bit, lut, n_mask, g.seq_start,
                                         g.seq_end, p, g.strand) == CODON_STOP)
    key = ((K)(3 * nseg - 1 - (3 * s + f)) << shift) | (K)p;
  keys[t] = key;
}
template <typename K>
__global__ void ns_starts_seg_kernel(
    const uint8_t *__restrict__ seq2bit,
    const int64_t *__restrict__ seq_offsets, const uint8_t *__restrict__ lut,
    const int64_t *__restrict__ slot_off, const int64_t *__restrict__ pos_off,
    const int32_t *__restrict__ seg_code, int nseg, int min_len, int max_len,
    int shift, const K *__restrict__ scan, int32_t *orf_starts,
    int32_t *orf_stops, int32_t *orf_seq_ids, int8_t *orf_strands,
    int8_t *orf_frames, unsigned long long *orf_count, int max_orfs,
    const uint8_t *__restrict__ n_mask) {
  const int64_t t0 = (int64_t)blockIdx.x * blockDim.x;
  const int64_t t = t0 + threadIdx.x;
  const int64_t n = pos_off[nseg];
  const int s = ns_block_segment(pos_off, nseg, t0, t < n ? t : n - 1);
  if (t >= n)
    return;
  const NsSegment g = ns_segment(seg_code, seq_offsets, s);
  const int seq_idx = g.seq_idx;
  const int8_t strand = g.strand;
  const int64_t seq_start = g.seq_start, seq_end = g.seq_end,
                seq_len = g.seq_len, M = g.M;
  const int64_t pos = t - pos_off[s];
  if (pos + 2 >= seq_len)
    return;
  if (ns_codon_type(seq2bit, lut, n_mask, seq_start, seq_end, pos, strand) !=
      CODON_START)
    return;
  const int f = (int)(pos % 3);
  const int64_t k1 = pos / 3 + 1; // first candidate stop slot: j = pos + 3
  if (k1 > M - 1)
    return;
  const K v = scan[slot_off[s] + (int64_t)f * M + (M - 1 - k1)];
  if (v == NsInf<K>::value || (v >> shift) != (K)(3 * nseg - 1 - (3 * s + f)))
    return; // no in-frame stop downstream
  const int64_t j = (int64_t)(v & (((K)1 << shift) - 1));
  const int64_t orf_len64 = j - pos + 3;
  if (orf_len64 > INT32_MAX)
    return;
  const int32_t orf_len = (int32_t)orf_len64;
  if (orf_len < min_len || orf_len > max_len)
    return;
  int64_t out_start, out_stop;
  if (strand == 1) {
    out_start = seq_start + pos;
    out_stop = seq_start + j + 3;
  } else {
    out_start = seq_end - j - 3;
    out_stop = seq_end - pos;
  }
  if (out_start < 0 || out_stop > INT32_MAX)
    return;
  // 64-bit counter: it keeps counting past the capacity (find() regrows and
  // reruns on overflow) and cannot wrap (at most 2 candidates per base).
  const unsigned long long out_idx = atomicAdd(orf_count, 1ull);
  if (out_idx < static_cast<unsigned long long>(max_orfs)) {
    orf_starts[out_idx] = (int32_t)out_start;
    orf_stops[out_idx] = (int32_t)out_stop;
    orf_seq_ids[out_idx] = seq_idx;
    orf_strands[out_idx] = strand;
    orf_frames[out_idx] = (int8_t)f;
  }
}

// Fused next-stop pass (default; DGF_ORF_FUSED=0: the three launches above).
// A start at slot t needs the inclusive scan at slot t - 1 (k + 1), i.e. the
// exclusive min-scan at t: one pass per chunk computes it in registers. A
// block takes kFusedTile consecutive slots, kFusedIpt per thread (blocked):
// the thread walks its slots (segment, frame f, k counting down), keeps stop
// keys and start flags, the block scans the thread minima with the earlier
// tiles' prefix (decoupled look-back, as cub::DeviceScan does), and each
// start takes the running exclusive minimum -- the value ns_starts_seg_kernel
// read, so the same rows (the canonical sort orders them). No key array, no
// per-slot division or segment search, one row-counter atomic per block.
constexpr int kFusedTpb = 256, kFusedIpt = 8;
constexpr int64_t kFusedTile = int64_t(kFusedTpb) * kFusedIpt;

template <typename K>
__global__ void ns_tiles_init_kernel(cub::ScanTileState<K> tiles,
                                     int num_tiles) {
  tiles.InitializeStatus(num_tiles);
}

// One slot on: k counts down within frame f's M slots, then the next frame,
// then the next segment.
__device__ __forceinline__ void ns_next_slot(int &s, int &f, int64_t &k,
                                             NsSegment &g, int nseg,
                                             const int32_t *seg_code,
                                             const int64_t *seq_offsets) {
  if (--k < 0) {
    if (++f == 3) {
      f = 0;
      if (s + 1 < nseg)
        g = ns_segment(seg_code, seq_offsets, ++s);
    }
    k = g.M - 1;
  }
}

template <typename K>
__global__ void __launch_bounds__(kFusedTpb) ns_fused_seg_kernel(
    const uint8_t *__restrict__ seq2bit,
    const int64_t *__restrict__ seq_offsets, const uint8_t *__restrict__ lut,
    const int64_t *__restrict__ slot_off, const int32_t *__restrict__ seg_code,
    int nseg, int min_len, int max_len, int shift, cub::ScanTileState<K> tiles,
    int32_t *orf_starts, int32_t *orf_stops, int32_t *orf_seq_ids,
    int8_t *orf_strands, int8_t *orf_frames, unsigned long long *orf_count,
    int max_orfs, const uint8_t *__restrict__ n_mask) {
  using BlockScanK = cub::BlockScan<K, kFusedTpb>;
  using BlockScanI = cub::BlockScan<int, kFusedTpb>;
  using PrefixOp = cub::TilePrefixCallbackOp<K, NsMin, cub::ScanTileState<K>>;
  __shared__ union {
    typename BlockScanK::TempStorage k;
    typename BlockScanI::TempStorage i;
  } scan_tmp;
  __shared__ typename PrefixOp::TempStorage prefix_tmp;
  __shared__ unsigned long long s_base;

  const int tile = blockIdx.x;
  const int64_t n = slot_off[nseg];
  const int64_t t0 =
      (int64_t)tile * kFusedTile + (int64_t)threadIdx.x * kFusedIpt;
  const int64_t tc = t0 < n ? t0 : n - 1;
  const int s0 = ns_find_segment(slot_off, nseg, tc);
  const NsSegment g0 = ns_segment(seg_code, seq_offsets, s0);
  const int64_t local0 = tc - slot_off[s0];
  const int f0 = (int)(local0 / g0.M);
  const int64_t k0 = g0.M - 1 - (local0 % g0.M);

  // this thread's slots: stop keys, start flags
  K keys[kFusedIpt];
  unsigned starts_m = 0;
  {
    int s = s0, f = f0;
    int64_t k = k0;
    NsSegment g = g0;
#pragma unroll
    for (int j = 0; j < kFusedIpt; ++j) {
      K key = NsInf<K>::value;
      if (t0 + j < n) {
        const int64_t p = f + 3 * k;
        if (p + 2 < g.seq_len) {
          const uint8_t ty = ns_codon_type(seq2bit, lut, n_mask, g.seq_start,
                                           g.seq_end, p, g.strand);
          if (ty == CODON_STOP)
            key = ((K)(3 * nseg - 1 - (3 * s + f)) << shift) | (K)p;
          else if (ty == CODON_START)
            starts_m |= 1u << j;
        }
        ns_next_slot(s, f, k, g, nseg, seg_code, seq_offsets);
      }
      keys[j] = key;
    }
  }
  // exclusive minimum over the chunk's slots before this thread's first
  K agg = keys[0];
#pragma unroll
  for (int j = 1; j < kFusedIpt; ++j)
    agg = keys[j] < agg ? keys[j] : agg;
  K run;
  if (tile == 0) {
    K block_agg;
    BlockScanK(scan_tmp.k)
        .ExclusiveScan(agg, run, NsInf<K>::value, NsMin(), block_agg);
    if (threadIdx.x == 0)
      tiles.SetInclusive(0, block_agg);
  } else {
    PrefixOp prefix_op(tiles, prefix_tmp, NsMin(), tile);
    BlockScanK(scan_tmp.k).ExclusiveScan(agg, run, NsMin(), prefix_op);
  }
  __syncthreads(); // scan_tmp is reused below

  // the starts' rows: the checks of ns_starts_seg_kernel, v = the exclusive
  // minimum at the start's slot
  auto for_each_row = [&](auto &&emit) {
    int s = s0, f = f0;
    int64_t k = k0;
    NsSegment g = g0;
    K r = run;
#pragma unroll
    for (int j = 0; j < kFusedIpt; ++j) {
      if (t0 + j < n) {
        const K v = r;
        if ((starts_m >> j) & 1u && v != NsInf<K>::value &&
            (v >> shift) == (K)(3 * nseg - 1 - (3 * s + f))) {
          const int64_t pos = f + 3 * k;
          const int64_t js = (int64_t)(v & (((K)1 << shift) - 1));
          const int64_t len64 = js - pos + 3;
          if (len64 <= INT32_MAX && (int32_t)len64 >= min_len &&
              (int32_t)len64 <= max_len) {
            int64_t out_start, out_stop;
            if (g.strand == 1) {
              out_start = g.seq_start + pos;
              out_stop = g.seq_start + js + 3;
            } else {
              out_start = g.seq_end - js - 3;
              out_stop = g.seq_end - pos;
            }
            if (out_start >= 0 && out_stop <= INT32_MAX)
              emit(out_start, out_stop, g.seq_idx, g.strand, f);
          }
        }
        r = keys[j] < r ? keys[j] : r;
        ns_next_slot(s, f, k, g, nseg, seg_code, seq_offsets);
      }
    }
  };
  int cnt = 0;
  if (starts_m)
    for_each_row([&](int64_t, int64_t, int, int8_t, int) { ++cnt; });
  int off, total;
  BlockScanI(scan_tmp.i).ExclusiveSum(cnt, off, total);
  if (threadIdx.x == 0)
    s_base = total > 0 ? atomicAdd(orf_count, (unsigned long long)total) : 0ull;
  __syncthreads();
  if (cnt) {
    unsigned long long idx = s_base + (unsigned long long)off;
    for_each_row([&](int64_t a, int64_t b, int q, int8_t strand, int f) {
      if (idx < static_cast<unsigned long long>(max_orfs)) {
        orf_starts[idx] = (int32_t)a;
        orf_stops[idx] = (int32_t)b;
        orf_seq_ids[idx] = q;
        orf_strands[idx] = strand;
        orf_frames[idx] = (int8_t)f;
      }
      ++idx;
    });
  }
}
} // namespace

struct ORFFinder::NextStopScratch {
  DeviceBuffer<int64_t> keys; // scanned in place (as uint32_t: 32-bit chunks)
  DeviceBuffer<char> temp;    // CUB scan scratch for `cap` keys (either width)
  size_t cap = 0, temp_bytes = 0;
  // Segment tables of the batched path (all chunks, one upload):
  // [slot_off (nseg + nchunk) | pos_off (nseg + nchunk)] int64, seg_code int32.
  DeviceBuffer<int64_t> d_tab;
  DeviceBuffer<int32_t> d_code;
  DeviceBuffer<char> tiles; // the fused pass's tile states (either width)
  std::vector<int64_t> h_tab;
  std::vector<int32_t> h_code;
};

void ORFFinder::ensure_next_stop_scratch(size_t n, cudaStream_t stream) {
  if (!ns_)
    ns_ = std::make_shared<NextStopScratch>();
  NextStopScratch &S = *ns_;
  if (n <= S.cap)
    return;
  CHECK_CUDA(cudaStreamSynchronize(stream)); // old scratch may be in use
  S.cap = 0; // a failed allocation below must not leave a stale capacity
  S.keys.reset();
  S.temp.reset();
  S.keys.allocate(n);
  size_t tb64 = 0, tb32 = 0;
  CHECK_CUDA(cub::DeviceScan::InclusiveScan(nullptr, tb64, S.keys.data(),
                                            S.keys.data(), NsMin(), (int)n));
  uint32_t *k32 = reinterpret_cast<uint32_t *>(S.keys.data());
  CHECK_CUDA(
      cub::DeviceScan::InclusiveScan(nullptr, tb32, k32, k32, NsMin(), (int)n));
  S.temp_bytes = std::max(tb64, tb32);
  S.temp.allocate(S.temp_bytes);
  S.cap = n;
}

NextStopPlan plan_chunks(const int64_t *h_offsets, int num_sequences,
                         int64_t budget, int max_segs,
                         std::vector<int32_t> &code) {
  NextStopPlan plan;
  std::vector<NextStopChunk> &chunks = plan.chunks;
  std::vector<int64_t> &slot_off = plan.slot_off, &pos_off = plan.pos_off;
  code.clear();
  int64_t &max_slots = plan.max_slots;
  auto close_chunk = [&](NextStopChunk &c) {
    if (c.nseg == 0)
      return;
    max_slots = std::max(max_slots, c.slots);
    chunks.push_back(c);
  };
  NextStopChunk cur{0, 0, 0, 0, 0};
  for (int seq_idx = 0; seq_idx < num_sequences; seq_idx++) {
    const int64_t seq_len = h_offsets[seq_idx + 1] - h_offsets[seq_idx];
    if (seq_len < 3)
      continue;
    check_slot_range(seq_len);
    const int64_t slots = 3 * ((seq_len + 2) / 3);
    for (int strand_bit = 0; strand_bit < 2; ++strand_bit) {
      if (cur.nseg > 0 &&
          (cur.slots + slots > budget || (int)cur.nseg + 1 > max_segs)) {
        slot_off.push_back(cur.slots);
        pos_off.push_back(cur.positions);
        close_chunk(cur);
        cur = NextStopChunk{code.size(), 0, slot_off.size(), 0, 0};
      }
      slot_off.push_back(cur.slots);
      pos_off.push_back(cur.positions);
      code.push_back(seq_idx * 2 + strand_bit);
      cur.nseg++;
      cur.slots += slots;
      cur.positions += seq_len;
    }
  }
  if (cur.nseg == 0)
    return plan;
  slot_off.push_back(cur.slots);
  pos_off.push_back(cur.positions);
  close_chunk(cur);
  return plan;
}

void ORFFinder::upload_tables(const NextStopPlan &plan, cudaStream_t stream,
                              bool keys) {
  NextStopScratch &S = *ns_;
  if (keys)
    ensure_next_stop_scratch(static_cast<size_t>(plan.max_slots), stream);
  const size_t ntab = plan.slot_off.size(); // = nseg_total + nchunks
  const size_t ncode = S.h_code.size();
  if (2 * ntab > S.d_tab.capacity() || ncode > S.d_code.capacity()) {
    CHECK_CUDA(cudaStreamSynchronize(stream));
    S.d_tab.grow(2 * ntab, growth::request_plus_quarter);
    S.d_code.grow(ncode, growth::request_plus_half);
  }
  // The previous batch's kernels may still read the tables: the pageable
  // copies below are stream-ordered after them.
  S.h_tab.resize(2 * ntab);
  std::copy(plan.slot_off.begin(), plan.slot_off.end(), S.h_tab.begin());
  std::copy(plan.pos_off.begin(), plan.pos_off.end(), S.h_tab.begin() + ntab);
  CHECK_CUDA(cudaMemcpyAsync(S.d_tab.data(), S.h_tab.data(),
                             2 * ntab * sizeof(int64_t), cudaMemcpyHostToDevice,
                             stream));
  CHECK_CUDA(cudaMemcpyAsync(S.d_code.data(), S.h_code.data(),
                             ncode * sizeof(int32_t), cudaMemcpyHostToDevice,
                             stream));
}

void ORFFinder::launch_next_stop_batched(const uint8_t *seq2bit_gpu,
                                         const int64_t *seq_offsets_gpu,
                                         const int64_t *h_offsets,
                                         int num_sequences,
                                         const uint8_t *n_mask_gpu,
                                         cudaStream_t stream) {
  // Chunk = consecutive (sequence, strand) segments with <= budget slots in
  // total (a longer single segment gets a chunk of its own) and fewer than
  // 2^21 segments (the region rank must fit the 23 key bits above NS_SHIFT).
  const int64_t budget = std::max<int64_t>(
      3, env_int64("DGF_ORF_CHUNK_SLOTS", int64_t(1) << 23, 0, INT64_MAX));
  constexpr int kMaxSegs = 1 << 21;
  if (!ns_)
    ns_ = std::make_shared<NextStopScratch>();
  NextStopScratch &S = *ns_;
  const NextStopPlan plan =
      plan_chunks(h_offsets, num_sequences, budget, kMaxSegs, S.h_code);
  if (plan.chunks.empty())
    return;
  static const bool fused = !env_off("DGF_ORF_FUSED");
  upload_tables(plan, stream, /*keys=*/!fused);
  const size_t ntab = plan.slot_off.size();
  if (fused) {
    const int max_tiles =
        static_cast<int>((plan.max_slots + kFusedTile - 1) / kFusedTile);
    size_t tb = 0;
    CHECK_CUDA(cub::ScanTileState<int64_t>::AllocationSize(max_tiles, tb));
    if (tb > S.tiles.capacity()) {
      CHECK_CUDA(cudaStreamSynchronize(stream)); // the old states may be in use
      S.tiles.grow(tb, growth::exact);
    }
  }
  auto launch_fused = [&](const NextStopChunk &c, auto key_tag, int shift) {
    using K = decltype(key_tag);
    const int num_tiles =
        static_cast<int>((c.slots + kFusedTile - 1) / kFusedTile);
    cub::ScanTileState<K> tiles;
    size_t tb = 0;
    CHECK_CUDA(cub::ScanTileState<K>::AllocationSize(num_tiles, tb));
    CHECK_CUDA(tiles.Init(num_tiles, S.tiles.data(), tb));
    ns_tiles_init_kernel<K>
        <<<(num_tiles + 127) / 128, 128, 0, stream>>>(tiles, num_tiles);
    CHECK_CUDA_KERNEL();
    ns_fused_seg_kernel<K><<<num_tiles, kFusedTpb, 0, stream>>>(
        seq2bit_gpu, seq_offsets_gpu, codon_lut_gpu_.data(),
        S.d_tab.data() + c.tab0, S.d_code.data() + c.seg0,
        static_cast<int>(c.nseg), config_.min_len, config_.max_len, shift,
        tiles, result_.starts, result_.stops, result_.seq_ids, result_.strands,
        result_.frames, result_.count, max_orfs_, n_mask_gpu);
    CHECK_CUDA_KERNEL();
  };
  auto launch = [&](const NextStopChunk &c, auto *keys, int shift) {
    const int64_t *d_slot = S.d_tab.data() + c.tab0;
    const int64_t *d_pos = S.d_tab.data() + ntab + c.tab0;
    const int32_t *d_code = S.d_code.data() + c.seg0;
    const int nseg = static_cast<int>(c.nseg);
    ns_keys_seg_kernel<<<grid_blocks(c.slots), kTpb, 0, stream>>>(
        seq2bit_gpu, seq_offsets_gpu, codon_lut_gpu_.data(), d_slot, d_code,
        nseg, n_mask_gpu, shift, keys);
    CHECK_CUDA_KERNEL();
    size_t tb = S.temp_bytes;
    CHECK_CUDA(cub::DeviceScan::InclusiveScan(S.temp.data(), tb, keys, keys,
                                              NsMin(), (int)c.slots, stream));
    ns_starts_seg_kernel<<<grid_blocks(c.positions), kTpb, 0, stream>>>(
        seq2bit_gpu, seq_offsets_gpu, codon_lut_gpu_.data(), d_slot, d_pos,
        d_code, nseg, config_.min_len, config_.max_len, shift, keys,
        result_.starts, result_.stops, result_.seq_ids, result_.strands,
        result_.frames, result_.count, max_orfs_, n_mask_gpu);
    CHECK_CUDA_KERNEL();
  };
  for (const NextStopChunk &c : plan.chunks) {
    // 32-bit keys: positions p < 2^shift (p <= longest segment - 3) and the
    // largest key ((3 * nseg - 1) << shift | p) below the 0xFFFFFFFF "no stop"
    int64_t longest = 0;
    for (size_t g = c.seg0; g < c.seg0 + c.nseg; ++g) {
      const int q = S.h_code[g] >> 1;
      longest = std::max(longest, h_offsets[q + 1] - h_offsets[q]);
    }
    int shift = 1;
    while ((int64_t(1) << shift) < longest)
      ++shift;
    const bool k32 = (uint64_t(3) * c.nseg << shift) <= 0xFFFFFFFFull;
    if (fused && k32)
      launch_fused(c, uint32_t{}, shift);
    else if (fused)
      launch_fused(c, int64_t{}, NS_SHIFT);
    else if (k32)
      launch(c, reinterpret_cast<uint32_t *>(S.keys.data()), shift);
    else
      launch(c, S.keys.data(), NS_SHIFT);
  }
}

// --- ORFFinder implementation ----------------------------------------------

ORFBatch ORFFinder::GPUResult::to_host(cudaStream_t stream) const {
  ORFBatch batch;
  int n = actual_count;
  if (n == 0)
    return batch;

  batch.starts.resize(n);
  batch.stops.resize(n);
  batch.seq_ids.resize(n);
  batch.strands.resize(n);
  batch.frames.resize(n);

  CHECK_CUDA(cudaMemcpyAsync(batch.starts.data(), starts, n * sizeof(int32_t),
                             cudaMemcpyDeviceToHost, stream));
  CHECK_CUDA(cudaMemcpyAsync(batch.stops.data(), stops, n * sizeof(int32_t),
                             cudaMemcpyDeviceToHost, stream));
  CHECK_CUDA(cudaMemcpyAsync(batch.seq_ids.data(), seq_ids, n * sizeof(int32_t),
                             cudaMemcpyDeviceToHost, stream));
  CHECK_CUDA(cudaMemcpyAsync(batch.strands.data(), strands, n * sizeof(int8_t),
                             cudaMemcpyDeviceToHost, stream));
  CHECK_CUDA(cudaMemcpyAsync(batch.frames.data(), frames, n * sizeof(int8_t),
                             cudaMemcpyDeviceToHost, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));

  return batch;
}

ORFFinder::ORFFinder(const ORFFinderConfig &config) : config_(config) {
  // The result rows are allocated lazily: presize() / find() reserve an
  // estimate from the batch's bases and find() regrows to the exact count
  // when a batch overflows it (no fixed up-front reservation).
  count_.allocate(1);
  result_.count = count_.data();
  init_codon_lut();
}

void ORFFinder::free_rows() {
  rows_ = Rows{};
  max_orfs_ = 0;
  result_.starts = result_.stops = result_.seq_ids = nullptr;
  result_.strands = result_.frames = nullptr;
  result_.max_orfs = 0;
}

ORFFinder::~ORFFinder() = default;

void ORFFinder::init_codon_lut() {
  uint8_t h_lut[64];
  build_codon_lut(h_lut, config_.use_atg, config_.use_gtg, config_.use_ttg,
                  config_.use_taa, config_.use_tag, config_.use_tga);
  codon_lut_gpu_.allocate(64);
  CHECK_CUDA(
      cudaMemcpy(codon_lut_gpu_.data(), h_lut, 64, cudaMemcpyHostToDevice));
}

void ORFFinder::set_stop_codons(bool use_taa, bool use_tag, bool use_tga,
                                cudaStream_t stream) {
  if (use_taa == config_.use_taa && use_tag == config_.use_tag &&
      use_tga == config_.use_tga)
    return;
  config_.use_taa = use_taa;
  config_.use_tag = use_tag;
  config_.use_tga = use_tga;
  uint8_t h_lut[64];
  build_codon_lut(h_lut, config_.use_atg, config_.use_gtg, config_.use_ttg,
                  config_.use_taa, config_.use_tag, config_.use_tga);
  // Stream-ordered after the previous find() (which synchronized its stream
  // anyway); the sync keeps h_lut alive until the copy has run.
  CHECK_CUDA(cudaMemcpyAsync(codon_lut_gpu_.data(), h_lut, 64,
                             cudaMemcpyHostToDevice, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));
}

int64_t ORFFinder::estimate_rows(int64_t total_bases) {
  // ORF candidates per base (both strands): ~0.03 on bacterial genomes, more
  // on GC-rich ones (long shadow-frame ORFs); 1/16 leaves headroom so the scan
  // is rarely rerun (find() regrows to the exact count when a batch has more;
  // ~0.9 B of device memory per base).
  // DGF_ORF_ROWS_EST (test knob): a fixed estimate, to exercise the regrowth.
  if (const int64_t est = env_int64("DGF_ORF_ROWS_EST", -1, 0, INT64_MAX);
      est >= 0)
    return std::max<int64_t>(1, est);
  return std::max<int64_t>(total_bases, 0) / 16 + 1024;
}

void ORFFinder::presize(int64_t total_bases, cudaStream_t stream) {
  const int64_t want =
      std::min<int64_t>(estimate_rows(total_bases), max_rows_limit());
  if (want > max_orfs_) {
    CHECK_CUDA(cudaStreamSynchronize(stream));
    reserve(static_cast<int>(want));
  }
}

int64_t ORFFinder::max_rows_limit() const {
  // Rows are indexed with int32 downstream.
  return std::max<int64_t>(
      1, std::min<int64_t>(config_.max_total_orfs, INT32_MAX));
}

void ORFFinder::reserve(int max_orfs) {
  if (max_orfs <= max_orfs_ && result_.starts != nullptr)
    return;

  free_rows(); // a failed allocation below leaves no stale capacity

  rows_.starts.allocate(max_orfs);
  rows_.stops.allocate(max_orfs);
  rows_.seq_ids.allocate(max_orfs);
  rows_.strands.allocate(max_orfs);
  rows_.frames.allocate(max_orfs);

  // Only update max after all allocations succeed
  max_orfs_ = max_orfs;
  result_.starts = rows_.starts.data();
  result_.stops = rows_.stops.data();
  result_.seq_ids = rows_.seq_ids.data();
  result_.strands = rows_.strands.data();
  result_.frames = rows_.frames.data();
  result_.max_orfs = max_orfs;
}

void ORFFinder::launch_scan(const uint8_t *seq2bit_gpu,
                            const int64_t *seq_offsets_gpu,
                            const int64_t *h_offsets, int num_sequences,
                            const uint8_t *n_mask_gpu, cudaStream_t stream) {
  // Segmented launches over chunks of contigs (a fragmented assembly would
  // otherwise cost 4 tiny launches per contig and strand).
  launch_next_stop_batched(seq2bit_gpu, seq_offsets_gpu, h_offsets,
                           num_sequences, n_mask_gpu, stream);
}

const ORFFinder::GPUResult &
ORFFinder::find(const uint8_t *seq2bit_gpu, const int64_t *seq_offsets_gpu,
                int num_sequences, cudaStream_t stream,
                const uint8_t *n_mask_gpu, const int64_t *host_offsets,
                int host_offsets_count) {
  DGF_NVTX_RANGE("orf_next_stop_all");
  // Prefer caller-supplied host offsets to skip a redundant D2H + sync.
  std::vector<int64_t> h_offsets_fallback;
  const int64_t *h_offsets = nullptr;
  if (host_offsets != nullptr && host_offsets_count >= num_sequences + 1) {
    h_offsets = host_offsets;
  } else {
    h_offsets_fallback.resize(num_sequences + 1);
    CHECK_CUDA(cudaMemcpyAsync(h_offsets_fallback.data(), seq_offsets_gpu,
                               (num_sequences + 1) * sizeof(int64_t),
                               cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    h_offsets = h_offsets_fallback.data();
  }

  // Result rows: an estimate from the batch's bases (grow-only). A batch with
  // more candidates is rerun below with the buffer grown to its exact count,
  // so no candidate is ever dropped and the emitted set never depends on the
  // order in which GPU threads claim rows.
  const int64_t total_bases =
      num_sequences > 0 ? h_offsets[num_sequences] - h_offsets[0] : 0;
  presize(total_bases, stream);
  if (result_.starts == nullptr)
    reserve(static_cast<int>(
        std::min<int64_t>(estimate_rows(0), max_rows_limit())));

  unsigned long long h_count = 0;
  for (int pass = 0;; ++pass) {
    CHECK_CUDA(
        cudaMemsetAsync(result_.count, 0, sizeof(unsigned long long), stream));
    launch_scan(seq2bit_gpu, seq_offsets_gpu, h_offsets, num_sequences,
                n_mask_gpu, stream);
    CHECK_CUDA(cudaMemcpyAsync(&h_count, result_.count, sizeof(h_count),
                               cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    if (h_count <= static_cast<unsigned long long>(max_orfs_))
      break;
    if (pass > 0) // the candidate set is deterministic: a rerun always fits
      throw std::logic_error("ORF finder: candidate count changed on rerun");
    const int64_t limit = max_rows_limit();
    if (h_count > static_cast<unsigned long long>(limit))
      throw std::runtime_error(
          "ORF finder: " + std::to_string(h_count) +
          " ORF candidates in one batch exceed the row limit (" +
          std::to_string(limit) +
          "); split the input into smaller batches (e.g. --pipelines with "
          "contig sharding, or several FASTA files)");
    const int64_t want =
        std::min<int64_t>(limit, static_cast<int64_t>(h_count + h_count / 16));
    reserve(static_cast<int>(want));
  }
  result_.actual_count = static_cast<int>(h_count);

  return result_;
}

ORFBatch ORFFinder::find_sync(const uint8_t *seq2bit_gpu,
                              const int64_t *seq_offsets_gpu,
                              int num_sequences) {
  find(seq2bit_gpu, seq_offsets_gpu, num_sequences, nullptr);
  CHECK_CUDA(cudaDeviceSynchronize());
  return result_.to_host(nullptr);
}

} // namespace dgf
