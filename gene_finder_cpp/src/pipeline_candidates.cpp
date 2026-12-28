// InferencePipeline ORF / candidate stage: process_batch (encode, GPU ORF scan,
// N filter, canonical sort, scoring dispatch), the canonical sort and the
// partial-gene 3'-open candidates.
#include "candidate_rows.hpp"
#include "canon_sort_gpu.hpp"
#include "codon_index.cuh"
#include "pipeline_internal.hpp"

#include <cassert>
#include <cstring>
#include <tuple>
#include <unordered_map>
#ifdef DGF_WITH_OPENMP
#include <parallel/algorithm>
#endif

namespace dgf {

namespace {
// Per-contig 3'-open enumeration, parallel over contigs (each contig's list is
// independent; append_open3_candidates concatenates them in contig order, so
// the candidate order is exactly the serial one). Runs on a helper thread that
// overlaps the GPU ORF scan (process_batch).
std::vector<std::vector<partial::Open3Candidate>>
enumerate_open3_all(const std::vector<std::string> &sequences, int table) {
  std::vector<std::vector<partial::Open3Candidate>> per(sequences.size());
  const partial::CodonSets codons = partial::CodonSets::for_table(table);
  const long n = static_cast<long>(sequences.size());
#ifdef DGF_WITH_OPENMP
  const int nt = std::max(1, std::min(8, omp_get_max_threads() / 2));
#pragma omp parallel for schedule(dynamic, 64) num_threads(nt)
#endif
  for (long sid = 0; sid < n; ++sid)
    partial::enumerate_open3(sequences[sid], codons, per[sid]);
  return per;
}

// Keep the rows with keep(i) true, in order (stable in-place compaction of the
// five arrays). Returns the number of rows removed.
template <class Keep> size_t compact_rows(ORFBatch &orfs, Keep keep) {
  const size_t pre = orfs.size();
  size_t w = 0;
  for (size_t i = 0; i < pre; i++) {
    if (keep(i)) {
      if (w != i) {
        orfs.starts[w] = orfs.starts[i];
        orfs.stops[w] = orfs.stops[i];
        orfs.seq_ids[w] = orfs.seq_ids[i];
        orfs.strands[w] = orfs.strands[i];
        orfs.frames[w] = orfs.frames[i];
      }
      w++;
    }
  }
  if (w < pre) {
    orfs.starts.resize(w);
    orfs.stops.resize(w);
    orfs.seq_ids.resize(w);
    orfs.strands.resize(w);
    orfs.frames.resize(w);
  }
  return pre - w;
}

// Host N-fraction filter (the fallback of the device filter: > 2 GB inputs or
// a device / CUB error): drop the rows whose N fraction exceeds
// max_n_fraction. `n_mask` holds n_total bytes (bit 0: N); `cs` is reused
// scratch for the N-count prefix sum. Returns the number of rows removed.
size_t n_filter_host(ORFBatch &orfs, const uint8_t *n_mask, int64_t n_total,
                     float max_n_fraction, std::vector<int64_t> &cs_scratch) {
  // Build N-count prefix sum (cs[i] = #Ns in [0,i)) via a parallel block-wise
  // inclusive scan; bit-identical to the serial scan. .resize (not .assign)
  // reuses the persistent buffer without re-zeroing it. int64: total Ns
  // can exceed INT32_MAX on very large concatenated inputs.
  cs_scratch.resize(static_cast<size_t>(n_total + 1));
  int64_t *cs = cs_scratch.data();
  cs[0] = 0;
#ifdef DGF_WITH_OPENMP
  const int nthreads = omp_get_max_threads();
  if (nthreads > 1 && n_total > (1 << 16)) {
    const size_t blk = (static_cast<size_t>(n_total) + nthreads - 1) / nthreads;
    std::vector<int64_t> bsum(nthreads, 0);
#pragma omp parallel num_threads(nthreads)
    {
      const int t = omp_get_thread_num();
      const size_t lo = static_cast<size_t>(t) * blk;
      const size_t hi = std::min(lo + blk, static_cast<size_t>(n_total));
      int64_t acc = 0;
      for (size_t i = lo; i < hi; i++) {
        acc += n_mask[i] & 1; // N only (2 = other masked byte)
        cs[i + 1] = acc;
      }
      bsum[t] = acc;
    }
    std::vector<int64_t> boff(nthreads, 0);
    for (int t = 1; t < nthreads; t++)
      boff[t] = boff[t - 1] + bsum[t - 1];
#pragma omp parallel num_threads(nthreads)
    {
      const int t = omp_get_thread_num();
      const int64_t off = boff[t];
      if (off != 0) {
        const size_t lo = static_cast<size_t>(t) * blk;
        const size_t hi = std::min(lo + blk, static_cast<size_t>(n_total));
        for (size_t i = lo; i < hi; i++)
          cs[i + 1] += off;
      }
    }
  } else
#endif
  {
    int64_t acc = 0;
    for (int64_t i = 0; i < n_total; i++) {
      acc += n_mask[i] & 1; // N only (2 = other masked byte)
      cs[i + 1] = acc;
    }
  }

  // Filter ORFs: O(1) per ORF via prefix sum
  return compact_rows(orfs, [&](size_t i) {
    const size_t stop_idx = static_cast<size_t>(orfs.stops[i]);
    const size_t start_idx = static_cast<size_t>(orfs.starts[i]);
    if (orfs.starts[i] < 0 || stop_idx >= cs_scratch.size() ||
        start_idx > stop_idx) {
      // Defensive: malformed ORF, drop it.
      return false;
    }
    int64_t n_count = cs_scratch[stop_idx] - cs_scratch[start_idx];
    int32_t length = orfs.stops[i] - orfs.starts[i];
    bool too_many_n = static_cast<float>(n_count) >
                      max_n_fraction * static_cast<float>(length);
    return !too_many_n;
  });
}

// Pre-scoring top-K-longest filter: group by (seq, strand, frame, bio_stop),
// keep only the K longest per group (ties: the lower start). Returns the
// number of rows removed.
size_t topk_longest_per_stop(ORFBatch &orfs, int K) {
  const size_t pre = orfs.size();
  std::unordered_map<StopKey, std::vector<int>, StopKeyHash, StopKeyEq> groups;
  groups.reserve(pre);
  for (size_t i = 0; i < pre; i++) {
    int32_t bio_stop = (orfs.strands[i] == 1) ? orfs.stops[i] : orfs.starts[i];
    StopKey k{orfs.seq_ids[i], bio_stop, orfs.strands[i], orfs.frames[i]};
    groups[k].push_back(static_cast<int>(i));
  }

  std::vector<uint8_t> keep(pre, 0);
  for (auto &kv : groups) {
    auto &indices = kv.second;
    if (static_cast<int>(indices.size()) <= K) {
      for (int idx : indices)
        keep[idx] = 1;
      continue;
    }
    // Sort by length desc, ties broken by lower start asc (deterministic).
    std::sort(indices.begin(), indices.end(), [&](int a, int b) {
      int32_t la = orfs.stops[a] - orfs.starts[a];
      int32_t lb = orfs.stops[b] - orfs.starts[b];
      if (la != lb)
        return la > lb;
      return orfs.starts[a] < orfs.starts[b];
    });
    for (int j = 0; j < K; j++)
      keep[indices[j]] = 1;
  }
  return compact_rows(orfs, [&](size_t i) { return keep[i] != 0; });
}

// The host canonical sort on `orfs` itself (the host N-filter fallback, or a
// staged sort that found an out-of-range seq id):
// packed keys (seq, strand, stop | start, index) sorted in parallel -- the
// same total order as the 4-field comparator (seq ids, stops and starts are
// non-negative; strand -1 sorts before +1). Each output array gets room for
// `open3_extra` appended rows.
void canon_sort_host(ORFBatch &orfs, size_t open3_extra) {
  const size_t m = orfs.size();
  struct CK {
    uint64_t hi;
    uint32_t start, idx;
    bool operator<(const CK &o) const {
      return hi != o.hi ? hi < o.hi : start < o.start;
    }
  };
  std::vector<CK> keys(m);
#ifdef DGF_WITH_OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (size_t i = 0; i < m; ++i)
    keys[i] = {
        (static_cast<uint64_t>(static_cast<uint32_t>(orfs.seq_ids[i])) << 33) |
            (static_cast<uint64_t>(orfs.strands[i] < 0 ? 0u : 1u) << 32) |
            static_cast<uint32_t>(orfs.stops[i]),
        static_cast<uint32_t>(orfs.starts[i]), static_cast<uint32_t>(i)};
#ifdef DGF_WITH_OPENMP
  __gnu_parallel::sort(keys.begin(), keys.end());
#else
  std::sort(keys.begin(), keys.end());
#endif
  auto apply = [&](auto &v) {
    std::remove_reference_t<decltype(v)> out;
    out.reserve(m + open3_extra);
    out.resize(m);
#ifdef DGF_WITH_OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (size_t i = 0; i < m; ++i)
      out[i] = v[keys[i].idx];
    v.swap(out);
  };
  apply(orfs.starts);
  apply(orfs.stops);
  apply(orfs.seq_ids);
  apply(orfs.strands);
  apply(orfs.frames);
}

} // namespace

std::vector<std::pair<size_t, size_t>>
split_batch_runs(const std::vector<size_t> &lengths, int64_t max_bases) {
  std::vector<std::pair<size_t, size_t>> runs;
  size_t first = 0;
  int64_t run_bases = 0;
  for (size_t i = 0; i < lengths.size(); ++i) {
    const int64_t len = static_cast<int64_t>(lengths[i]);
    if (len > max_bases)
      throw std::length_error(
          "a contig of " + std::to_string(len) +
          " bp; the C++ engine handles contigs of at most " +
          std::to_string(max_bases) + " bp");
    if (run_bases + len > max_bases) {
      runs.emplace_back(first, i);
      first = i;
      run_bases = 0;
    }
    run_bases += len;
  }
  if (first < lengths.size() || runs.empty())
    runs.emplace_back(first, lengths.size());
  return runs;
}

std::vector<GenePrediction> InferencePipeline::Impl::process_batch(
    const std::vector<std::string> &sequences,
    const std::vector<int32_t> &seq_indices) {
  // ORF coordinates are int32 over the whole batch (GPU ORF finder, canonical
  // sort, 3'-open append): a batch over INT32_MAX bases is scored in runs.
  // DGF_MAX_BATCH_BP (diagnostic) lowers the run size to test the split.
  static const int64_t max_bases = [] {
    const int64_t x = env_int64("DGF_MAX_BATCH_BP", 0, 0, INT64_MAX);
    return x > 0 && x < INT32_MAX ? x : int64_t{INT32_MAX};
  }();
  int64_t total = 0;
  for (const auto &s : sequences)
    total += static_cast<int64_t>(s.size());
  if (total <= max_bases)
    return process_batch_one(sequences, seq_indices);

  std::vector<size_t> lengths;
  lengths.reserve(sequences.size());
  for (const auto &s : sequences)
    lengths.push_back(s.size());
  const auto runs = split_batch_runs(lengths, max_bases);
  // The streamed post-processing / partial-gene paths hand one result over per
  // predict(); a split batch returns plain rows instead (same output: the
  // caller's post-processing tail).
  const bool pps_was = pps_allow_, pgs_was = pgs_allow_;
  pps_allow_ = false;
  pgs_allow_ = false;
  std::vector<GenePrediction> out;
  try {
    for (const auto &[first, last] : runs) {
      std::vector<std::string> seqs(sequences.begin() + first,
                                    sequences.begin() + last);
      std::vector<int32_t> idx(seq_indices.begin() + first,
                               seq_indices.begin() + last);
      auto part = process_batch_one(seqs, idx);
      if (out.empty())
        out = std::move(part);
      else
        out.insert(out.end(), std::make_move_iterator(part.begin()),
                   std::make_move_iterator(part.end()));
    }
  } catch (...) {
    pps_allow_ = pps_was;
    pgs_allow_ = pgs_was;
    throw;
  }
  pps_allow_ = pps_was;
  pgs_allow_ = pgs_was;
  return out;
}

// process_batch_one's state shared by its stages: the 3'-open helper, the
// staged ORF rows and the canonical-sort arena. Member order fixes the
// destruction order (futures joined, canon_orfs_ swapped back) on every
// exit path.
struct InferencePipeline::Impl::BatchCtx {
  const std::vector<std::string> &sequences;
  bool open3_on_gpu = false;
  std::future<std::vector<std::vector<partial::Open3Candidate>>> open3_future;
  size_t n_mask_size = 0;
  // false: no base outside ACGTUacgtu, so the N mask is all zero -- it is
  // neither uploaded nor scanned (the ORF finder and the 3'-open scan take
  // no mask, and nothing can fail the N-fraction filter)
  bool masked = true;
  // masked, and the device mask was built from the encoder's runs
  // (mask_runs_): the N filter counts from them too
  bool mask_sparse = false;
  // the host mask holds only the runs' chunks (the encoder's lazy mask):
  // complete_host_mask() before it is read
  bool mask_lazy = false;
  ORFBatch orfs;
  // The canonical-sort output arrays are the persistent canon_orfs_ vectors,
  // swapped into `orfs` for the batch and handed back (capacity + touched
  // pages kept) on every exit path.
  struct OrfsReturn {
    ORFBatch &batch, &arena;
    bool armed = false;
    ~OrfsReturn() {
      if (!armed)
        return;
      batch.starts.swap(arena.starts);
      batch.stops.swap(arena.stops);
      batch.seq_ids.swap(arena.seq_ids);
      batch.strands.swap(arena.strands);
      batch.frames.swap(arena.frames);
    }
  } orfs_return;
  // Raw GPU ORF rows staged in pinned h_orf_stage_* (canon_n rows) instead of
  // `orfs`; the canonical sort reads them there (canon_sort_staged).
  bool canon_staged = false;
  size_t canon_n = 0;
  size_t canon_found = 0; // the scan's rows (before the N filter's drops)
  // the staged rows are already sorted and N-filtered (canon_sort_gpu); their
  // D2H copies are in flight (canon_d2h_ev_)
  bool canon_gpu = false;
  // helper sizing canon_orfs_; declared after orfs_return so every exit path
  // joins it (future destructor) before canon_orfs_ is swapped back.
  std::future<void> canon_sized;
  // helper reserving the pinned ORF-row staging under the GPU scan (joined
  // before the rows are copied, and by its destructor on every exit path)
  std::future<void> stage_reserved;
  // device scratch of the GPU canonical sort, allocated (stream-ordered) on a
  // helper under the GPU scan; freed after the sort, or here on an early exit
  struct CanonScratch {
    std::future<std::pair<void *, size_t>> fut;
    void *ptr = nullptr;
    size_t bytes = 0;
    void take() {
      if (fut.valid())
        std::tie(ptr, bytes) = fut.get();
    }
    ~CanonScratch() {
      try {
        take();
      } catch (...) {
      }
      if (ptr)
        cudaFree(ptr);
    }
  } canon_scratch;
  bool dev_n_filter =
      false; // set true when the device N-filter produced scratch_orf_keep_
  // The ORF finder's result (a view of its buffers) for the current scan.
  const ORFFinder::GPUResult *gpu = nullptr;
  std::vector<std::vector<partial::Open3Candidate>> open3_per;
  bool open3_have = false;
  size_t open3_extra = 0;

  BatchCtx(const std::vector<std::string> &seqs, ORFBatch &arena)
      : sequences(seqs), orfs_return{orfs, arena} {}
};

// --partial-genes: enumerate the 3'-open candidates on a helper thread while
// the encoder + GPU ORF scan run (they need only the cleaned contigs and the
// resolved table); joined right before they are appended.
// GPU backend (default): enumerated by Open3Gpu from the packed sequence
// right after its H2D, overlapping the ORF scan; the host path below is
// kept for --partial-param open3_backend=cpu (cross-checking).
void InferencePipeline::Impl::start_open3_enum(BatchCtx &b) {
  const std::vector<std::string> &sequences = b.sequences;
  b.open3_on_gpu =
      config_.partial_enabled && config_.partial_open3_backend != 0;
  if (b.open3_on_gpu && !open3_gpu_)
    open3_gpu_ = std::make_unique<Open3Gpu>();
  if (config_.partial_enabled && !b.open3_on_gpu)
    b.open3_future = std::async(
        std::launch::async,
        [&sequences, table = resolved_genetic_code_, budget = omp_budget()] {
          omp_adopt(budget);
          return enumerate_open3_all(sequences, table);
        });
}

// The whole host N mask from the runs, when the encoder wrote only theirs.
void InferencePipeline::Impl::complete_host_mask(BatchCtx &b) {
  if (!b.mask_lazy)
    return;
  SequenceEncoder::fill_mask_from_runs(mask_runs_, h_n_mask_.get(),
                                       b.n_mask_size);
  b.mask_lazy = false;
}

// 2-bit encode into the pinned staging, then the async H2D of the sequence,
// offsets and N mask on stream 0 (and the GPU 3'-open count).
void InferencePipeline::Impl::encode_and_upload(BatchCtx &b) {
  const std::vector<std::string> &sequences = b.sequences;
  // Build seq_views into reusable scratch (capacity retained across batches).
  scratch_seq_views_.clear();
  scratch_seq_views_.reserve(sequences.size());
  for (const auto &s : sequences) {
    scratch_seq_views_.emplace_back(s);
  }

  // Compute total bases up front so we can size pinned buffers before the
  // encoder writes directly into them.
  const int64_t total_bases = SequenceEncoder::total_bases(scratch_seq_views_);
  const size_t packed_data_size =
      SequenceEncoder::packed_size(static_cast<size_t>(total_bases));
  const size_t n_mask_size = static_cast<size_t>(total_bases);
  b.n_mask_size = n_mask_size;
  const size_t offsets_size = (sequences.size() + 1) * sizeof(int64_t);

  // (syncs stream 0 before a reallocation: no async op may still use the
  // old buffers)
  reserve_seq_staging(packed_data_size, offsets_size);
  reserve_host_mask(n_mask_size);

  // Encode directly into pinned buffers - no pageable intermediate, no
  // secondary memcpy. Offsets go into scratch_offsets_ so downstream callers
  // can keep their const-vector-ref interface.
  double _wr_seq2bit_encode = now_ms();
  scratch_offsets_.resize(sequences.size() + 1);
  int64_t encoded_total_bases = 0;
  // Few masked bytes (the usual assembly: a few N gaps): their runs go up
  // and the device writes the mask (a byte-per-base mask would be a genome-
  // sized upload on the critical path). With the runs the host mask is
  // written only where they are (lazy).
  {
    DGF_NVTX_RANGE("encode_seq2bit");
    seq_encoder_->encode_batch_into(
        scratch_seq_views_, h_seq2bit_pinned_.data(), scratch_offsets_.data(),
        h_n_mask_.get(), encoded_total_bases,
        b.open3_on_gpu ? open3_gpu_->host_exotic(sequences.size()) : nullptr,
        &b.masked, &mask_runs_, static_cast<size_t>(total_bases / 64),
        /*lazy_mask=*/true);
  }
  b.mask_lazy = mask_runs_.valid;
  if (!b.masked)
    b.n_mask_size = 0;
  else
    reserve_dev_mask(n_mask_size);
  // scratch_offsets_ and h_seq_offsets_pinned_ must match for GPU consumers.
  std::memcpy(h_seq_offsets_pinned_.data(), scratch_offsets_.data(),
              offsets_size);
  wr_stage("seq2bit_encode", _wr_seq2bit_encode);

  // Async transfer to GPU using stream 0
  {
    DGF_NVTX_RANGE("seq2bit_h2d");
    CHECK_CUDA(cudaMemcpyAsync(d_seq2bit_.data(), h_seq2bit_pinned_.data(),
                               packed_data_size, cudaMemcpyHostToDevice,
                               streams_[0]));
    CHECK_CUDA(cudaMemcpyAsync(d_seq_offsets_.data(),
                               h_seq_offsets_pinned_.data(), offsets_size,
                               cudaMemcpyHostToDevice, streams_[0]));
    if (b.masked && mask_runs_.valid) {
      const size_t nr = mask_runs_.start.size();
      if (nr > 0) {
        d_run_start_.grow(nr, growth::doubling);
        d_run_len_.grow(nr, growth::doubling);
        d_run_cls_.grow(nr, growth::doubling);
        // (pageable: staged before each call returns)
        CHECK_CUDA(cudaMemcpyAsync(d_run_start_.data(), mask_runs_.start.data(),
                                   nr * sizeof(int64_t), cudaMemcpyHostToDevice,
                                   streams_[0]));
        CHECK_CUDA(cudaMemcpyAsync(d_run_len_.data(), mask_runs_.len.data(),
                                   nr * sizeof(int32_t), cudaMemcpyHostToDevice,
                                   streams_[0]));
        CHECK_CUDA(cudaMemcpyAsync(d_run_cls_.data(), mask_runs_.cls.data(), nr,
                                   cudaMemcpyHostToDevice, streams_[0]));
      }
      b.mask_sparse = expand_mask_runs(
          d_n_mask_.data(), static_cast<int64_t>(n_mask_size),
          d_run_start_.data(), d_run_len_.data(), d_run_cls_.data(),
          static_cast<int>(nr), streams_[0]);
      if (!b.mask_sparse)
        (void)cudaGetLastError();
    }
    if (b.masked && !b.mask_sparse) {
      complete_host_mask(b);
      // (pageable: staged before the call returns)
      CHECK_CUDA(cudaMemcpyAsync(d_n_mask_.data(), h_n_mask_.get(), n_mask_size,
                                 cudaMemcpyHostToDevice, streams_[0]));
    }
    if (!seq_h2d_ev_)
      seq_h2d_ev_.create(cudaEventDisableTiming);
    CHECK_CUDA(cudaEventRecord(seq_h2d_ev_, streams_[0]));
    seq_dev_seqs_ = &sequences;
    seq_dev_masked_ = b.masked;
  }
  if (b.open3_on_gpu) {
    DGF_NVTX_RANGE("partial_open3_gpu_count");
    // (the resolved table is 11, 4, 15 or 25: the partial-gene tables)
    const detail::CodonMasks cm = detail::codon_masks(resolved_genetic_code_);
    open3_gpu_->launch_count(
        d_seq2bit_.data(), b.masked ? d_n_mask_.data() : nullptr,
        d_seq_offsets_.data(), static_cast<int>(sequences.size()), cm.start,
        cm.stop, streams_[0]);
  }
}

// Size the canonical-sort output arena now: resize() zero-fills (and on
// growth page-faults) serially, so it runs on a helper thread under the
// device N-filter, the D2H and the sort passes. Slack (1/8 of the complete
// rows) for the 3'-open append when --partial-genes is on. GPU 3'-open
// enumeration: its exact count (ready long before the decode) replaces the
// slack, so the decode's reserve() never reallocates the five arrays.
void InferencePipeline::Impl::start_canon_sizing(BatchCtx &b, int n_orfs_gpu) {
  const size_t base = static_cast<size_t>(n_orfs_gpu);
  const size_t slack = config_.partial_enabled ? base / 8 : 0;
  Open3Gpu *o3 = b.open3_on_gpu ? open3_gpu_.get() : nullptr;
  const int dev = config_.device_id;
  b.canon_sized =
      std::async(std::launch::async, [this, base, slack, o3, dev]() {
        size_t want = base + slack;
        if (o3) {
          CHECK_CUDA(cudaSetDevice(dev));
          want = base + static_cast<size_t>(o3->count());
        }
        // the five arrays zero-filled (and page-faulted) concurrently: one
        // after the other can take longer than the GPU sort it has to hide
        // under
        ORFBatch &o = canon_orfs_;
        auto f0 = std::async(std::launch::async,
                             [&o, want] { o.starts.resize(want); });
        auto f1 = std::async(std::launch::async,
                             [&o, want] { o.stops.resize(want); });
        auto f2 = std::async(std::launch::async, [&o, want] {
          o.strands.resize(want);
          o.frames.resize(want);
        });
        o.seq_ids.resize(want);
        f0.get();
        f1.get();
        f2.get();
      });
}

// Device N-fraction filter: compute per-ORF keep flags on-device (CUB scan
// of d_n_mask_ + kernel over the still-on-device ORF arrays); only the
// small keep mask is copied to host. dev_n_filter=false falls back to the
// host scan (apply_n_filter: >2 GB inputs or any CUDA/CUB error). The
// per-base prefix sum never touches host.
void InferencePipeline::Impl::run_device_n_filter(BatchCtx &b, int n_orfs_gpu) {
  const ORFFinder::GPUResult &gpu_result = *b.gpu;
  const size_t n_mask_size = b.n_mask_size;
  if (config_.max_n_fraction < 1.0f && n_mask_size > 0 && n_orfs_gpu > 0 &&
      static_cast<int64_t>(n_mask_size) <= INT32_MAX) {
    const int n_total = static_cast<int>(n_mask_size);
    if (b.mask_sparse &&
        d_orf_keep_.try_grow(static_cast<size_t>(n_orfs_gpu), growth::exact)) {
      // the N runs + the N bases before each (no per-base prefix sum)
      std::vector<int64_t> rs, rc;
      std::vector<int32_t> rl;
      int64_t cum = 0;
      for (size_t k = 0; k < mask_runs_.start.size(); ++k)
        if (mask_runs_.cls[k] == 1) {
          rs.push_back(mask_runs_.start[k]);
          rl.push_back(mask_runs_.len[k]);
          rc.push_back(cum);
          cum += mask_runs_.len[k];
        }
      const size_t nr = rs.size();
      bool ok = true;
      if (nr > 0) {
        ok =
            d_nrun_start_.try_grow(nr, growth::doubling) &&
            d_nrun_len_.try_grow(nr, growth::doubling) &&
            d_nrun_cum_.try_grow(nr, growth::doubling) &&
            cudaMemcpyAsync(d_nrun_start_.data(), rs.data(), nr * 8,
                            cudaMemcpyHostToDevice,
                            streams_[0]) == cudaSuccess &&
            cudaMemcpyAsync(d_nrun_len_.data(), rl.data(), nr * 4,
                            cudaMemcpyHostToDevice,
                            streams_[0]) == cudaSuccess &&
            cudaMemcpyAsync(d_nrun_cum_.data(), rc.data(), nr * 8,
                            cudaMemcpyHostToDevice, streams_[0]) == cudaSuccess;
      }
      if (ok) {
        scratch_orf_keep_.resize(n_orfs_gpu);
        b.dev_n_filter = n_filter_keep_runs_gpu(
            gpu_result.starts, gpu_result.stops, n_orfs_gpu,
            d_nrun_start_.data(), d_nrun_len_.data(), d_nrun_cum_.data(),
            static_cast<int>(nr), static_cast<int64_t>(n_total),
            config_.max_n_fraction, d_orf_keep_.data(),
            scratch_orf_keep_.data(), streams_[0]);
      }
    } else if (reserve_n_filter(static_cast<size_t>(n_total) + 1,
                                static_cast<size_t>(n_orfs_gpu))) {
      scratch_orf_keep_.resize(n_orfs_gpu);
      b.dev_n_filter = n_filter_keep_gpu(
          gpu_result.starts, gpu_result.stops, n_orfs_gpu, d_n_mask_.data(),
          n_total, config_.max_n_fraction, d_n_count_cs_dev_.data(),
          d_orf_keep_.data(), cub_temp_, scratch_orf_keep_.data(), streams_[0]);
    }
    // A failed scratch cudaMalloc (or CUB call) falls back to the host scan
    // below; drop its error from cudaGetLastError, as presize() does, so the
    // next kernel-launch check does not report it.
    if (!b.dev_n_filter)
      (void)cudaGetLastError();
  }
}

// ORF rows D2H: into the pinned h_orf_stage_* (the staged canonical sort)
// unless the host N-filter fallback must run on `orfs` (device filter
// unavailable while the filter is active).
void InferencePipeline::Impl::stage_orf_rows(BatchCtx &b, int n_orfs_gpu) {
  const ORFFinder::GPUResult &gpu_result = *b.gpu;
  DGF_NVTX_RANGE("orf_results_d2h");
  const bool host_n_filter =
      !b.dev_n_filter && config_.max_n_fraction < 1.0f && b.n_mask_size > 0;
  if (n_orfs_gpu > 1 && !host_n_filter) {
    size_t n = static_cast<size_t>(n_orfs_gpu);
    const size_t n_rows = n;
    // Large batches: the canonical sort (+ the N-filter's drops) on the GPU,
    // so only the sorted kept rows come back. Small ones keep the host sort
    // (no device scratch).
    if (n >= (size_t{1} << 20)) {
      const double t0 = now_ms();
      size_t m = 0;
      b.canon_scratch.take();
      b.canon_gpu = canon_sort_gpu(
          gpu_result.starts, gpu_result.stops, gpu_result.seq_ids,
          gpu_result.strands, gpu_result.frames,
          b.dev_n_filter ? d_orf_keep_.data() : nullptr, n,
          static_cast<uint32_t>(b.sequences.size()), b.canon_scratch.ptr,
          b.canon_scratch.bytes, &m, streams_[0]);
      if (b.canon_scratch.ptr) { // (stream-ordered: after the sort)
        CHECK_CUDA(cudaFreeAsync(b.canon_scratch.ptr, streams_[0]));
        b.canon_scratch.ptr = nullptr;
      }
      if (b.canon_gpu)
        n = m;
      if (DGF_ENV_ON_CACHED("DGF_STAGE_PROFILE"))
        detail::prof_line("stage+", "canon.gpu_sort", now_ms() - t0);
    }
    if (b.stage_reserved.valid()) {
      try {
        b.stage_reserved.get();
      } catch (const std::exception &) {
        // the estimate (+25 %) did not fit: the exact reservation below
        // decides (a failed one leaves no stale capacity)
        (void)cudaGetLastError();
      }
    }
    reserve_orf_stage(n);
    const size_t cap = h_orf_stage_cap_;
    if (b.canon_gpu)
      stats_.num_orfs_n_filtered += n_rows - n;
    const void *src[5] = {gpu_result.starts, gpu_result.stops,
                          gpu_result.seq_ids, gpu_result.strands,
                          gpu_result.frames};
    void *dst[5] = {h_orf_stage_i32_.data(), h_orf_stage_i32_.data() + cap,
                    h_orf_stage_i32_.data() + 2 * cap, h_orf_stage_i8_.data(),
                    h_orf_stage_i8_.data() + cap};
    for (int k = 0; k < 5; ++k) {
      CHECK_CUDA(cudaMemcpyAsync(dst[k], src[k],
                                 n * (k < 3 ? sizeof(int32_t) : 1),
                                 cudaMemcpyDeviceToHost, streams_[0]));
      if (b.canon_gpu) { // canon_take_sorted waits per array
        if (!canon_d2h_ev_[k])
          canon_d2h_ev_[k].create(cudaEventDisableTiming);
        CHECK_CUDA(cudaEventRecord(canon_d2h_ev_[k], streams_[0]));
      }
    }
    if (!b.canon_gpu)
      CHECK_CUDA(cudaStreamSynchronize(streams_[0]));
    b.canon_staged = true;
    b.canon_n = n;
    b.canon_found = n_rows; // as the host sort path counts them
  } else {
    b.orfs = gpu_result.to_host(streams_[0]);
  }
}

// GPU ORF scan (waits for the H2D via stream ordering), the canonical-sort
// arena sizing, the device N-filter and the ORF rows D2H; then the GPU
// 3'-open emission.
void InferencePipeline::Impl::scan_orfs(BatchCtx &b) {
  // Launch ORF finding asynchronously (waits for H2D via stream ordering)
  double _wr_orf_find_upload_d2h = now_ms();
  auto orf_start = std::chrono::high_resolution_clock::now();
  {
    DGF_NVTX_RANGE("orf_finder_find");
    // The pinned ORF-row staging (mapped, first-touched and registered: off
    // the critical path) is reserved from an estimate (~0.04 rows per base)
    // on a helper thread while the GPU scans; stage_orf_rows joins it and
    // regrows in place if the batch has more rows.
    if (!scratch_offsets_.empty()) {
      const int64_t bases = scratch_offsets_.back();
      const size_t est = static_cast<size_t>(std::max<int64_t>(bases, 0)) / 25;
      if (est > h_orf_stage_cap_ && est >= (size_t{1} << 20)) {
        const int dev = config_.device_id;
        b.stage_reserved = std::async(std::launch::async, [this, est, dev] {
          CHECK_CUDA(cudaSetDevice(dev));
          reserve_orf_stage(est);
        });
      }
      // the GPU canonical sort's scratch for est (+25 %) rows (a larger
      // batch allocates its own, on the critical path)
      if (est >= (size_t{1} << 20)) {
        const size_t bytes = canon_sort_gpu_bytes(
            est + est / 4, static_cast<uint32_t>(b.sequences.size()));
        const int dev = config_.device_id;
        if (bytes > 0)
          b.canon_scratch.fut = std::async(std::launch::async, [bytes, dev] {
            std::pair<void *, size_t> r{nullptr, 0};
            cudaStream_t s = nullptr;
            if (cudaSetDevice(dev) == cudaSuccess &&
                cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) ==
                    cudaSuccess) {
              if (cudaMallocAsync(&r.first, bytes, s) == cudaSuccess &&
                  cudaStreamSynchronize(s) == cudaSuccess)
                r.second = bytes;
              else
                r.first = nullptr; // (the sort then allocates its own)
              cudaStreamDestroy(s);
            }
            (void)cudaGetLastError();
            return r;
          });
      }
    }
    b.gpu = &orf_finder_->find(
        d_seq2bit_.data(), d_seq_offsets_.data(),
        static_cast<int>(b.sequences.size()), streams_[0],
        b.masked ? d_n_mask_.data() : nullptr, scratch_offsets_.data(),
        static_cast<int>(scratch_offsets_.size()));

    const int n_orfs_gpu = b.gpu->actual_count;
    if (n_orfs_gpu > 1)
      start_canon_sizing(b, n_orfs_gpu);
    run_device_n_filter(b, n_orfs_gpu);
    stage_orf_rows(b, n_orfs_gpu);
  }
  if (b.open3_on_gpu) {
    // Count finished alongside the ORF scan; the emission + D2H overlap the
    // host N-filter compaction and canonical sort below.
    ScopedTimer t_enum(stats_.partial_open3_enum_ms);
    open3_gpu_->launch_emit();
  }
  auto orf_end = std::chrono::high_resolution_clock::now();
  stats_.orf_find_time_ms +=
      std::chrono::duration<double, std::milli>(orf_end - orf_start).count();

  stats_.num_orfs_found += b.canon_staged ? b.canon_found : b.orfs.size();
  wr_stage("orf_find_upload_d2h", _wr_orf_find_upload_d2h);
}

// Post-filter: drop ORFs where N-fraction exceeds max_n_fraction
void InferencePipeline::Impl::apply_n_filter(BatchCtx &b) {
  ORFBatch &orfs = b.orfs;
  const bool stage_prof2 = DGF_ENV_ON_CACHED("DGF_STAGE_PROFILE");
  auto stage_pf0 = std::chrono::high_resolution_clock::now();
  if (b.canon_staged) {
    // the device keep mask is applied inside the staged canonical sort
  } else if (b.dev_n_filter) {
    // Stream-compaction by the device-computed keep mask (the scan + per-ORF
    // check already ran on the GPU).
    stats_.num_orfs_n_filtered +=
        compact_rows(orfs, [&](size_t i) { return scratch_orf_keep_[i] != 0; });
  } else if (config_.max_n_fraction < 1.0f && orfs.size() > 0 &&
             b.n_mask_size > 0) {
    // Host fallback (>2 GB inputs or a device/CUB error): the same filter on
    // the CPU.
    complete_host_mask(b);
    stats_.num_orfs_n_filtered += n_filter_host(
        orfs, h_n_mask_.get(), static_cast<int64_t>(b.n_mask_size),
        config_.max_n_fraction, scratch_n_count_cs_);
  }
  if (stage_prof2)
    detail::prof_line("stage", "n_filter",
                      std::chrono::duration<double, std::milli>(
                          std::chrono::high_resolution_clock::now() - stage_pf0)
                          .count());
}

// canonical candidate order. The GPU ORF finder emits in
// a nondeterministic order and downstream exact-score ties (per-stop argmax,
// WIS) are broken by position in this list, so identical runs could differ
// by a few calls. Sort by (seq, strand, stop, start) -> reproducible output.
// --partial-genes: if the 3'-open enumeration has already finished (usual: it
// overlaps the encoder + GPU ORF scan), take it now so the sorted ORF arrays
// below are built with room for the appended candidates -- otherwise the
// append reallocates + copies (and page-faults) all the complete rows.
void InferencePipeline::Impl::canonicalize(BatchCtx &b) {
  ORFBatch &orfs = b.orfs;
  double _wr_canon = now_ms();
  if (config_.partial_enabled && b.open3_future.valid() &&
      b.open3_future.wait_for(std::chrono::seconds(0)) ==
          std::future_status::ready) {
    b.open3_per = b.open3_future.get();
    b.open3_have = true;
    for (const auto &v : b.open3_per)
      b.open3_extra += v.size();
  }
  if (b.open3_on_gpu) // capacity hint only (count already read back)
    b.open3_extra = static_cast<size_t>(open3_gpu_->gpu_total());
  if (b.canon_gpu) {
    canon_take_sorted(b.canon_n, b.open3_extra, orfs, b.canon_sized);
    b.orfs_return.armed = true;
  } else if (b.canon_staged) {
    if (canon_sort_staged(scratch_offsets_,
                          b.dev_n_filter ? scratch_orf_keep_.data() : nullptr,
                          b.canon_n, b.open3_extra, orfs, b.canon_sized)) {
      b.orfs_return.armed = true;
    } else {
      // unexpected rows (seq id out of range): materialize + host sort
      orfs.clear();
      orfs.reserve(b.canon_n);
      const size_t cap = h_orf_stage_cap_;
      for (size_t i = 0; i < b.canon_n; ++i) {
        if (b.dev_n_filter && !scratch_orf_keep_[i]) {
          stats_.num_orfs_n_filtered++;
          continue;
        }
        orfs.starts.push_back(h_orf_stage_i32_.data()[i]);
        orfs.stops.push_back(h_orf_stage_i32_.data()[cap + i]);
        orfs.seq_ids.push_back(h_orf_stage_i32_.data()[2 * cap + i]);
        orfs.strands.push_back(h_orf_stage_i8_.data()[i]);
        orfs.frames.push_back(h_orf_stage_i8_.data()[cap + i]);
      }
      b.canon_staged = false;
    }
  }
  if (!b.canon_staged && orfs.size() > 1)
    canon_sort_host(orfs, b.open3_extra);

  wr_stage("canonical_sort", _wr_canon);
}

// --partial-genes: 3'-open candidates go through the same scorer, appended
// after the (canonically sorted, filtered) complete candidates.
void InferencePipeline::Impl::append_open3(BatchCtx &b) {
  const std::vector<std::string> &sequences = b.sequences;
  const std::vector<int64_t> &offsets = scratch_offsets_;
  ORFBatch &orfs = b.orfs;
  // partial_open3_enum_ms = the exposed (non-overlapped) part: join + append.
  ScopedTimer t_enum(stats_.partial_open3_enum_ms);
  if (b.open3_on_gpu) {
    DGF_NVTX_RANGE("partial_open3_gpu_append");
    stats_.num_open3_candidates +=
        open3_gpu_->append(sequences, offsets, resolved_genetic_code_, orfs);
  } else {
    if (!b.open3_have)
      b.open3_per = b.open3_future.get();
    append_open3_candidates(b.open3_per, offsets, orfs);
  }
}

// Score the candidates: the partial-gene / post-processing streams when they
// apply, else single-pass scoring, then scores_to_predictions.
std::vector<GenePrediction> InferencePipeline::Impl::dispatch_scoring(
    BatchCtx &b, const std::vector<int32_t> &seq_indices, size_t num_complete) {
  const std::vector<std::string> &sequences = b.sequences;
  const std::vector<int64_t> &offsets = scratch_offsets_;
  const ORFBatch &orfs = b.orfs;
  auto infer_start = std::chrono::high_resolution_clock::now();
  DGF_NVTX_RANGE("inference_total");

  // One score per candidate (scratch_all_scores_ is reused across batches).
  scratch_all_scores_.assign(orfs.size(), 0.0f);

  // partial-gene streaming: scoring + per-contig argmax + partial genes in one
  // overlapped step; the output is handed over through
  // take_partial_processor().
  if (config_.partial_enabled && pgs_bundle_ && pgs_allow_) {
    if (score_and_stream_partial(sequences, seq_indices, offsets, orfs,
                                 num_complete)) {
      stats_.num_orfs_scored += orfs.size();
      stats_.inference_time_ms +=
          std::chrono::duration<double, std::milli>(
              std::chrono::high_resolution_clock::now() - infer_start)
              .count();
      return {};
    }
  }

  // streaming without --partial-genes: scoring + per-contig argmax +
  // post-processing in one overlapped step; the rows come back already
  // post-processed (take_pp_streamed()).
  if (!config_.partial_enabled && pps_on_ && pps_allow_) {
    std::vector<GenePrediction> out;
    if (score_and_stream_pp(sequences, seq_indices, offsets, orfs, out)) {
      stats_.num_orfs_scored += orfs.size();
      stats_.inference_time_ms +=
          std::chrono::duration<double, std::milli>(
              std::chrono::high_resolution_clock::now() - infer_start)
              .count();
      pp_applied_ = true;
      return out;
    }
  }

  // Single-pass: encode each contig's non-coding maps once and slice per
  // ORF.
  {
    double _wr_sp = now_ms();
    score_single_pass(sequences, offsets, orfs, scratch_all_scores_);
    wr_stage("score_single_pass_total", _wr_sp);
  }

  stats_.num_orfs_scored += orfs.size();

  auto infer_end = std::chrono::high_resolution_clock::now();
  stats_.inference_time_ms +=
      std::chrono::duration<double, std::milli>(infer_end - infer_start)
          .count();

  // Convert to predictions (remap seq_ids and convert global coords to local)
  const bool stage_prof = DGF_ENV_ON_CACHED("DGF_STAGE_PROFILE");
  auto stage_pred0 = std::chrono::high_resolution_clock::now();
  auto preds =
      scores_to_predictions(orfs, scratch_all_scores_.data(), orfs.size(),
                            seq_indices, offsets, sequences, num_complete);
  if (stage_prof)
    std::cerr << "[stage] scores_to_predictions "
              << std::chrono::duration<double, std::milli>(
                     std::chrono::high_resolution_clock::now() - stage_pred0)
                     .count()
              << " ms  (" << preds.size() << " preds / " << orfs.size()
              << " cand)\n";
  return preds;
}

std::vector<GenePrediction> InferencePipeline::Impl::process_batch_one(
    const std::vector<std::string> &sequences,
    const std::vector<int32_t> &seq_indices) {
  partial_proc_.reset(); // partial-gene streaming: none until streamed
  if (sequences.empty())
    return {};

  BatchCtx b(sequences, canon_orfs_);
  // the early strand token build reads `sequences`: never left running past
  // this batch
  struct EarlyTokGuard {
    Impl &im;
    ~EarlyTokGuard() { im.drop_early_tokens(); }
  } early_guard{*this};
  start_open3_enum(b);
  encode_and_upload(b);
  start_early_tokens(sequences);
  scan_orfs(b);
  apply_n_filter(b);
  canonicalize(b);

  // Pre-scoring top-K-longest filter: group by (seq,strand,frame,bio_stop),
  // keep only the K longest per group. Cuts neural work for users who accept
  // a recall tradeoff.
  if (config_.top_k_per_stop_frame > 0 && b.orfs.size() > 0)
    stats_.num_orfs_prefiltered +=
        topk_longest_per_stop(b.orfs, config_.top_k_per_stop_frame);

  const size_t num_complete = b.orfs.size();
  if (config_.partial_enabled)
    append_open3(b);

  if (b.orfs.size() == 0)
    return {};
  return dispatch_scoring(b, seq_indices, num_complete);
}

namespace {
struct CanonKey {
  uint64_t hi; // seq << 33 | strand bit << 32 | stop
  uint32_t start, idx;
};
static_assert(sizeof(CanonKey) == 16, "CanonKey layout");
} // namespace

bool InferencePipeline::Impl::canon_sort_staged(
    const std::vector<int64_t> &offsets, const uint8_t *keep, size_t n,
    size_t extra, ORFBatch &orfs, std::future<void> &sized) {
  static const bool prof = dgf::env_on("DGF_STAGE_PROFILE");
  double t0 = now_ms();
  const size_t cap = h_orf_stage_cap_;
  const int32_t *s_start = h_orf_stage_i32_.data();
  const int32_t *s_stop = h_orf_stage_i32_.data() + cap;
  const int32_t *s_seq = h_orf_stage_i32_.data() + 2 * cap;
  const int8_t *s_strand = h_orf_stage_i8_.data();
  const int8_t *s_frame = h_orf_stage_i8_.data() + cap;
  const size_t nseq = offsets.size() - 1;
  if (offsets.size() < 2 || static_cast<uint32_t>(nseq) != nseq)
    return false;

  // Bucket = (seq, strand bit, (stop - seq offset) >> 12), numbered so the
  // bucket id is non-decreasing in the packed key (seq, strand<0?0:1,
  // uint32 stop) of canon_sort_host. Out-of-contig stops clamp to the first /
  // last bin, which keeps that monotonicity.
  constexpr int kBinShift = 12;
  canon_seq_base_.resize(nseq + 1);
  int64_t *base = canon_seq_base_.data();
  base[0] = 0;
  for (size_t s = 0; s < nseq; ++s)
    base[s + 1] =
        base[s] + 2 * (((offsets[s + 1] - offsets[s]) >> kBinShift) + 1);
  const size_t nbk = static_cast<size_t>(base[nseq]);
  if (nbk >= (size_t(1) << 32) || n >= (size_t(1) << 32))
    return false; // (unreachable in practice: int32 row counts)
  const int64_t *off = offsets.data();
  auto bucket_of = [&](size_t i) -> size_t {
    const uint32_t sq = static_cast<uint32_t>(s_seq[i]);
    const int64_t o = off[sq];
    const int64_t nb = ((off[sq + 1] - o) >> kBinShift) + 1;
    const int64_t rel =
        static_cast<int64_t>(static_cast<uint32_t>(s_stop[i])) - o;
    const int64_t bin = rel < 0 ? 0 : std::min(rel >> kBinShift, nb - 1);
    return static_cast<size_t>(base[sq] + (s_strand[i] < 0 ? 0 : nb) + bin);
  };

  // Pass 1: bucket counts (relaxed atomics) + seq-id range check.
  canon_bucket_.assign(nbk + 1, 0u);
  uint32_t *cnt = canon_bucket_.data();
  int bad = 0;
  const int64_t nn = static_cast<int64_t>(n);
#ifdef DGF_WITH_OPENMP
#pragma omp parallel for schedule(static) reduction(| : bad)
#endif
  for (int64_t i = 0; i < nn; ++i) {
    if (keep && !keep[i])
      continue;
    if (static_cast<uint32_t>(s_seq[i]) >= nseq) {
      bad = 1;
      continue;
    }
    __atomic_fetch_add(&cnt[bucket_of(static_cast<size_t>(i))], 1u,
                       __ATOMIC_RELAXED);
  }
  if (bad)
    return false;
  // Exclusive scan -> each bucket's first slot.
  uint32_t m = 0;
  for (size_t b = 0; b < nbk; ++b) {
    const uint32_t c = cnt[b];
    cnt[b] = m;
    m += c;
  }
  cnt[nbk] = m;
  if (prof)
    detail::prof_line("stage+", "canon.count", now_ms() - t0);
  t0 = now_ms();

  // Persistent key block (16 B/row): grown only, first-touched by the scatter
  // below, page-resident for every later batch. (No MADV_HUGEPAGE: with
  // defrag=madvise the huge-page faults stall in direct compaction.)
  if (m > canon_keys_cap_) {
    canon_keys_.reset();
    canon_keys_cap_ = 0;
    const size_t rows = static_cast<size_t>(m) + m / 4;
    canon_keys_.reset(std::malloc(rows * sizeof(CanonKey)));
    if (!canon_keys_)
      throw std::bad_alloc();
    canon_keys_cap_ = rows;
  }
  CanonKey *keys = static_cast<CanonKey *>(canon_keys_.get());

  // Pass 2: scatter keys into their buckets (cnt[b] advances to the bucket's
  // end, i.e. the next bucket's first slot).
#ifdef DGF_WITH_OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int64_t i = 0; i < nn; ++i) {
    if (keep && !keep[i])
      continue;
    const uint32_t p = __atomic_fetch_add(
        &cnt[bucket_of(static_cast<size_t>(i))], 1u, __ATOMIC_RELAXED);
    keys[p] = {(static_cast<uint64_t>(static_cast<uint32_t>(s_seq[i])) << 33) |
                   (static_cast<uint64_t>(s_strand[i] < 0 ? 0u : 1u) << 32) |
                   static_cast<uint32_t>(s_stop[i]),
               static_cast<uint32_t>(s_start[i]), static_cast<uint32_t>(i)};
  }
  if (prof)
    detail::prof_line("stage+", "canon.scatter", now_ms() - t0);
  t0 = now_ms();

  // Pass 3: sort each bucket by (hi, start); idx breaks exact-duplicate rows
  // (never seen; canon_sort_host leaves their order unspecified).
  const int64_t nb64 = static_cast<int64_t>(nbk);
#ifdef DGF_WITH_OPENMP
#pragma omp parallel for schedule(dynamic, 64)
#endif
  for (int64_t b = 0; b < nb64; ++b) {
    const uint32_t lo = b ? cnt[b - 1] : 0u, hi = cnt[b];
    if (hi - lo > 1)
      std::sort(keys + lo, keys + hi, [](const CanonKey &x, const CanonKey &y) {
        if (x.hi != y.hi)
          return x.hi < y.hi;
        if (x.start != y.start)
          return x.start < y.start;
        return x.idx < y.idx;
      });
  }
  if (prof)
    detail::prof_line("stage+", "canon.bucket_sort", now_ms() - t0);
  t0 = now_ms();

  // Pass 4: decode into the persistent output arrays (swapped into `orfs`;
  // pre-sized by start_canon_sizing, started after the ORF scan).
  if (sized.valid())
    sized.get();
  orfs.starts.swap(canon_orfs_.starts);
  orfs.stops.swap(canon_orfs_.stops);
  orfs.seq_ids.swap(canon_orfs_.seq_ids);
  orfs.strands.swap(canon_orfs_.strands);
  orfs.frames.swap(canon_orfs_.frames);
  orfs.reserve(static_cast<size_t>(m) +
               extra); // no-op unless the hint was short
  orfs.starts.resize(m);
  orfs.stops.resize(m);
  orfs.seq_ids.resize(m);
  orfs.strands.resize(m);
  orfs.frames.resize(m);
  int32_t *o_start = orfs.starts.data(), *o_stop = orfs.stops.data(),
          *o_seq = orfs.seq_ids.data();
  int8_t *o_strand = orfs.strands.data(), *o_frame = orfs.frames.data();
  const int64_t mm = static_cast<int64_t>(m);
#ifdef DGF_WITH_OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int64_t r = 0; r < mm; ++r) {
    const CanonKey k = keys[r];
    o_start[r] = static_cast<int32_t>(k.start);
    o_stop[r] = static_cast<int32_t>(static_cast<uint32_t>(k.hi));
    o_seq[r] = static_cast<int32_t>(static_cast<uint32_t>(k.hi >> 33));
    o_strand[r] = s_strand[k.idx];
    o_frame[r] = s_frame[k.idx];
  }
  stats_.num_orfs_n_filtered += n - m;
  if (prof)
    detail::prof_line("stage+", "canon.decode", now_ms() - t0);
  return true;
}

void InferencePipeline::Impl::canon_take_sorted(size_t m, size_t extra,
                                                ORFBatch &orfs,
                                                std::future<void> &sized) {
  static const bool prof = dgf::env_on("DGF_STAGE_PROFILE");
  const double t0 = now_ms();
  const size_t cap = h_orf_stage_cap_;
  if (sized.valid())
    sized.get();
  orfs.starts.swap(canon_orfs_.starts);
  orfs.stops.swap(canon_orfs_.stops);
  orfs.seq_ids.swap(canon_orfs_.seq_ids);
  orfs.strands.swap(canon_orfs_.strands);
  orfs.frames.swap(canon_orfs_.frames);
  orfs.reserve(m + extra); // no-op unless the hint was short
  orfs.starts.resize(m);
  orfs.stops.resize(m);
  orfs.seq_ids.resize(m);
  orfs.strands.resize(m);
  orfs.frames.resize(m);
  // the five pinned -> arena copies, each as soon as its D2H has landed
  // (the later arrays' D2H overlap the earlier copies), in 1 MB pieces over
  // the team
  void *to[5] = {orfs.starts.data(), orfs.stops.data(), orfs.seq_ids.data(),
                 orfs.strands.data(), orfs.frames.data()};
  const void *from[5] = {h_orf_stage_i32_.data(), h_orf_stage_i32_.data() + cap,
                         h_orf_stage_i32_.data() + 2 * cap,
                         h_orf_stage_i8_.data(), h_orf_stage_i8_.data() + cap};
  for (int a = 0; a < 5; ++a) {
    CHECK_CUDA(cudaEventSynchronize(canon_d2h_ev_[a]));
    const size_t bytes = m * (a < 3 ? sizeof(int32_t) : 1);
    constexpr size_t kPiece = size_t{1} << 20;
    const int64_t np = static_cast<int64_t>((bytes + kPiece - 1) / kPiece);
#ifdef DGF_WITH_OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (int64_t k = 0; k < np; ++k) {
      const size_t o = static_cast<size_t>(k) * kPiece;
      std::memcpy(static_cast<char *>(to[a]) + o,
                  static_cast<const char *>(from[a]) + o,
                  std::min(kPiece, bytes - o));
    }
  }
  if (prof)
    detail::prof_line("stage+", "canon.copy", now_ms() - t0);
}

void InferencePipeline::Impl::append_open3_candidates(
    const std::vector<std::vector<partial::Open3Candidate>> &per,
    const std::vector<int64_t> &offsets, ORFBatch &orfs) {
  DGF_NVTX_RANGE("partial_open3_enum");
  size_t total = 0;
  for (const auto &v : per)
    total += v.size();
  const size_t base_n = orfs.size();
  orfs.starts.reserve(base_n + total);
  orfs.stops.reserve(base_n + total);
  orfs.seq_ids.reserve(base_n + total);
  orfs.strands.reserve(base_n + total);
  orfs.frames.reserve(base_n + total);
  for (size_t sid = 0; sid < per.size(); ++sid) {
    const int64_t base = offsets[sid];
    for (const auto &c : per[sid]) {
      const int64_t gs = base + c.start, ge = base + c.stop;
      if (ge > INT32_MAX) // the ORF finder's int32 global-coordinate limit
        continue;
      orfs.starts.push_back(static_cast<int32_t>(gs));
      orfs.stops.push_back(static_cast<int32_t>(ge));
      orfs.seq_ids.push_back(static_cast<int32_t>(sid));
      orfs.strands.push_back(c.strand);
      orfs.frames.push_back(c.frame);
      stats_.num_open3_candidates++;
    }
  }
}

} // namespace dgf
