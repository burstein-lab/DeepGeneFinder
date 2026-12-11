// Private: candidate scores -> prediction rows, shared by
// InferencePipeline::scores_to_predictions and the two streamed paths
// (score_and_stream_partial / score_and_stream_pp), which must produce the
// same rows byte for byte. One definition of the score gate + coordinate
// remap (build), the per-stop argmax (first-encounter winners, ties keep the
// lower candidate index) and the 3'-open per-edge argmax.
#ifndef DGF_SRC_CANDIDATE_ROWS_HPP
#define DGF_SRC_CANDIDATE_ROWS_HPP

#include <algorithm>
#include <climits>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#include "dgf/types.hpp"

namespace dgf {

// Per-(sequence, strand, frame, biological-stop) key of the per-stop argmax.
// The biological stop codon sits at `stop` on the forward strand and at
// `start` on the reverse (ORFs are stored in forward coordinates), so
// reverse-strand competing starts share forward `start`, not forward `stop`.
struct StopKey {
  int32_t sequence_id;
  int32_t bio_stop;
  int8_t strand;
  int8_t frame;
};
struct StopKeyHash {
  size_t operator()(const StopKey &k) const noexcept {
    size_t h = std::hash<int32_t>{}(k.sequence_id);
    h ^= std::hash<int32_t>{}(k.bio_stop) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int8_t>{}(k.strand) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<int8_t>{}(k.frame) + 0x9e3779b9 + (h << 6) + (h >> 2);
    return h;
  }
};
struct StopKeyEq {
  bool operator()(const StopKey &a, const StopKey &b) const noexcept {
    return a.sequence_id == b.sequence_id && a.bio_stop == b.bio_stop &&
           a.strand == b.strand && a.frame == b.frame;
  }
};

class CandidateRows {
public:
  // `orfs` / `scores`: the batch's candidates (batch-local seq_ids, global
  // coordinates); `seq_indices`: batch-local -> FASTA index; `offsets`: each
  // batch contig's global start.
  CandidateRows(const ORFBatch &orfs, const float *scores,
                const std::vector<int32_t> &seq_indices,
                const std::vector<int64_t> &offsets, float score_gate,
                bool save_all)
      : orfs_(orfs), scores_(scores), seq_indices_(seq_indices),
        offsets_(offsets), score_gate_(score_gate), save_all_(save_all) {}

  const float *scores() const { return scores_; }

  // The prediction of candidate i, or false if it is skipped (below the score
  // gate, or local coordinates outside int32).
  bool build(size_t i, GenePrediction &pred) const {
    const float score = scores_[i];
    if (!(score >= score_gate_ || save_all_))
      return false;
    // Remap batch-local seq_id to the original FASTA index
    const int32_t local_id = orfs_.seq_ids[i];
    pred.sequence_id = fasta_id(local_id);
    // Global coordinates -> per-sequence local coordinates
    const int64_t seq_offset = offset_of(local_id);
    const int64_t local_start =
        static_cast<int64_t>(orfs_.starts[i]) - seq_offset;
    const int64_t local_stop =
        static_cast<int64_t>(orfs_.stops[i]) - seq_offset;
    if (local_start < INT32_MIN || local_start > INT32_MAX ||
        local_stop < INT32_MIN || local_stop > INT32_MAX)
      return false;
    pred.start = static_cast<int32_t>(local_start);
    pred.stop = static_cast<int32_t>(local_stop);
    pred.strand = orfs_.strands[i];
    pred.frame = orfs_.frames[i];
    pred.score = score;
    pred.raw_score = score;
    return true;
  }

  // The per-stop argmax winners among complete candidates [lo, hi), in
  // first-encounter order (ties keep the lower index; the Python mirror is
  // pandas idxmax in filter_most_probable_by_stop), appended to `winners`.
  // One pass when the range is in canonical order (argmax_winners_scan), else
  // the hash-map scan (argmax_winners_hash); the same winners either way.
  void argmax_winners(size_t lo, size_t hi,
                      std::vector<size_t> &winners) const {
    if (!argmax_winners_scan(lo, hi, winners))
      argmax_winners_hash(lo, hi, winners);
  }

  // argmax_winners over the canonical candidate order (seq, strand, stop,
  // start; process_batch): a key's candidates then come in runs -- one run on
  // the forward strand (bio stop = stop), and on the reverse strand (bio stop
  // = start) one run per frame, interleaved with the other frames' runs
  // (sorted by stop, a frame's ORFs between two of its stop codons are
  // contiguous). So one open key per (strand, frame) slot suffices: a key's
  // first candidate reserves its winner slot (first-encounter order), later
  // ones replace it on a strictly higher score. Verified as it goes: within a
  // (contig, strand) block each slot's bio stop only increases and blocks
  // only increase; otherwise returns false with `winners` as it was (the
  // caller then runs the hash-map scan).
  bool argmax_winners_scan(size_t lo, size_t hi,
                           std::vector<size_t> &winners) const {
    const size_t w0 = winners.size();
    auto fail = [&] {
      winners.resize(w0);
      return false;
    };
    struct Slot {
      int32_t bio;
      size_t pos; // the key's entry in `winners`
    };
    Slot slot[4] = {};
    unsigned open = 0; // bit f: slot f (frame f) holds a key of this block
    int64_t blk = -1, off = 0;
    int8_t blk_strand = 0;
    winners.reserve(w0 + (hi - lo) / 3 + 1);
    const int32_t *starts = orfs_.starts.data(), *stops = orfs_.stops.data(),
                  *seq_ids = orfs_.seq_ids.data();
    const int8_t *strands = orfs_.strands.data(), *frames = orfs_.frames.data();
    for (size_t i = lo; i < hi; i++) {
      // the gate, remap and overflow checks of build()
      const float sc = scores_[i];
      if (!(sc >= score_gate_ || save_all_))
        continue;
      const int32_t local_id = seq_ids[i];
      const int8_t strand = strands[i];
      const int64_t b =
          (static_cast<int64_t>(local_id) << 1) | (strand < 0 ? 0 : 1);
      if (b != blk) {
        if (b < blk || local_id < 0 ||
            static_cast<size_t>(local_id) >= seq_indices_.size() ||
            static_cast<size_t>(local_id) >= offsets_.size())
          return fail();
        blk = b;
        blk_strand = strand;
        off = offsets_[local_id];
        open = 0;
      }
      const int64_t ls = static_cast<int64_t>(starts[i]) - off;
      const int64_t le = static_cast<int64_t>(stops[i]) - off;
      if (ls < INT32_MIN || ls > INT32_MAX || le < INT32_MIN || le > INT32_MAX)
        continue;
      const unsigned f = static_cast<uint8_t>(frames[i]);
      if (f > 3 || strand != blk_strand)
        return fail();
      const int32_t bio = static_cast<int32_t>(strand == 1 ? le : ls);
      Slot &sl = slot[f];
      if ((open >> f & 1u) && sl.bio == bio) {
        if (sc > scores_[winners[sl.pos]])
          winners[sl.pos] = i;
        continue;
      }
      if ((open >> f & 1u) && bio < sl.bio)
        return fail(); // a closed key could come back: not canonical order
      sl.bio = bio;
      sl.pos = winners.size();
      open |= 1u << f;
      winners.push_back(i);
    }
    return true;
  }

  // argmax_winners by a hash map over the keys: any candidate order.
  void argmax_winners_hash(size_t lo, size_t hi,
                           std::vector<size_t> &winners) const {
    std::unordered_map<StopKey, size_t, StopKeyHash, StopKeyEq> best;
    best.reserve((hi - lo) / 3 + 1);
    winners.reserve((hi - lo) / 3 + 1);
    GenePrediction probe;
    for (size_t i = lo; i < hi; i++) {
      // the gate, remap and overflow checks of build(); probe is scratch
      if (!build(i, probe))
        continue;
      const int32_t bio_stop = (probe.strand == 1) ? probe.stop : probe.start;
      const StopKey k{probe.sequence_id, bio_stop, probe.strand, probe.frame};
      auto it = best.find(k);
      if (it == best.end()) {
        best.emplace(k, winners.size());
        winners.push_back(i);
      } else if (scores_[i] > scores_[winners[it->second]]) {
        winners[it->second] = i;
      }
    }
  }

  // argmax_winners of [lo, hi) appended to `out` as predictions.
  void argmax_append(size_t lo, size_t hi,
                     std::vector<GenePrediction> &out) const {
    if (lo >= hi)
      return;
    std::vector<size_t> winners;
    argmax_winners(lo, hi, winners);
    for (size_t w : winners) {
      GenePrediction p;
      if (build(w, p))
        out.push_back(p);
    }
  }

  // 3'-open candidates [lo, hi) (grouped per (contig, strand, frame)): the
  // best start per (contig, strand, frame-aligned 3' edge), raw score, as
  // open3_row rows; ties keep the first candidate (the one nearest the edge),
  // as the Python reference (partial_genes.predict.best_open3_rows).
  void open3_append(size_t lo, size_t hi,
                    std::vector<GenePrediction> &out) const {
    auto edge_of = [&](size_t k) {
      return orfs_.strands[k] == 1 ? orfs_.stops[k] : orfs_.starts[k];
    };
    size_t i = lo;
    while (i < hi) {
      size_t best = i, j = i + 1;
      while (j < hi && orfs_.seq_ids[j] == orfs_.seq_ids[i] &&
             orfs_.strands[j] == orfs_.strands[i] && edge_of(j) == edge_of(i)) {
        if (scores_[j] > scores_[best])
          best = j;
        j++;
      }
      GenePrediction pred;
      const int32_t local_id = orfs_.seq_ids[best];
      pred.sequence_id = fasta_id(local_id);
      const int64_t seq_offset = offset_of(local_id);
      pred.start = static_cast<int32_t>(orfs_.starts[best] - seq_offset);
      pred.stop = static_cast<int32_t>(orfs_.stops[best] - seq_offset);
      pred.strand = orfs_.strands[best];
      pred.frame = orfs_.frames[best];
      pred.score = scores_[best];
      pred.raw_score = scores_[best];
      pred.open3_row = 1;
      out.push_back(pred);
      i = j;
    }
  }

private:
  const ORFBatch &orfs_;
  const float *scores_;
  const std::vector<int32_t> &seq_indices_;
  const std::vector<int64_t> &offsets_;
  float score_gate_;
  bool save_all_;

  int32_t fasta_id(int32_t local_id) const {
    return (local_id >= 0 &&
            static_cast<size_t>(local_id) < seq_indices_.size())
               ? seq_indices_[local_id]
               : local_id;
  }
  int64_t offset_of(int32_t local_id) const {
    return (local_id >= 0 && static_cast<size_t>(local_id) < offsets_.size())
               ? offsets_[local_id]
               : 0;
  }
};

// The prologue of the streamed paths (score_and_stream_partial / _pp), per
// batch-local contig l: the complete candidates [cb[l], cb[l + 1]) of
// [0, num_complete), the 3'-open ones [ob[l], ob[l + 1]) of
// [num_complete, n), and tail[l] = 1 when the contig is re-ranked (a tail
// contig: the GBM re-ranker batches over contigs on the GPU).
struct StreamPlan {
  std::vector<size_t> cb, ob;
  std::vector<uint8_t> tail;

  // on_tail(l) for each re-ranked contig l in [lo, hi) and on_run(l, r) for
  // each maximal run [l, r) of the other contigs, in contig order.
  template <class OnTail, class OnRun>
  void for_each_run(size_t lo, size_t hi, OnTail &&on_tail,
                    OnRun &&on_run) const {
    for (size_t l = lo; l < hi;) {
      if (tail[l]) {
        on_tail(l);
        ++l;
        continue;
      }
      size_t r = l;
      while (r < hi && !tail[r])
        ++r;
      on_run(l, r);
      l = r;
    }
  }

  // The per-stop argmax rows of the re-ranked contigs in [lo, hi), appended
  // to `out` in contig order; returns how many contigs that is.
  size_t tail_argmax(const CandidateRows &rows, size_t lo, size_t hi,
                     std::vector<GenePrediction> &out) const {
    size_t n = 0;
    for (size_t l = lo; l < hi; ++l)
      if (tail[l]) {
        rows.argmax_append(cb[l], cb[l + 1], out);
        ++n;
      }
    return n;
  }
};

// The streamed workers' rows of a run of contigs [l, r) in parallel: every
// row (per-stop argmax winner, 3'-open row, WIS / length-threshold keep) is a
// function of its own contig's candidates, and each list follows the contig
// order, so cutting the run at contig boundaries, running the chunks
// concurrently and concatenating them in order gives the very rows of one
// serial pass.
// Cut points l = c0 < c1 < ... < cK = r: about equal candidate counts by
// `bounds` (per-contig candidate offsets), at most `parts` chunks, one chunk
// below `min_rows` candidates.
inline std::vector<size_t> contig_chunks(const std::vector<size_t> &bounds,
                                         size_t l, size_t r, size_t parts,
                                         size_t min_rows = 16384) {
  std::vector<size_t> cut{l};
  const size_t a = bounds[l], tot = bounds[r] - a;
  if (tot >= min_rows)
    for (size_t k = 1; k < parts; ++k) {
      const size_t want = a + tot * k / parts;
      const size_t c = static_cast<size_t>(
          std::lower_bound(bounds.begin() + l, bounds.begin() + r, want) -
          bounds.begin());
      if (c > cut.back() && c < r)
        cut.push_back(c);
    }
  cut.push_back(r);
  return cut;
}

// fn(k, cut[k], cut[k + 1]) for every chunk, on up to `nthr` threads (an
// exception is rethrown after the team joined; the first chunk's wins).
template <class Fn>
void for_each_chunk(const std::vector<size_t> &cut, int nthr, Fn &&fn) {
  const int K = static_cast<int>(cut.size()) - 1;
  std::vector<std::exception_ptr> err(K > 0 ? K : 0);
  const int team = std::max(1, std::min(nthr, K));
  (void)team;
#ifdef DGF_WITH_OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(team) if (team > 1)
#endif
  for (int k = 0; k < K; ++k) {
    try {
      fn(static_cast<size_t>(k), cut[k], cut[k + 1]);
    } catch (...) {
      err[k] = std::current_exception();
    }
  }
  for (const auto &e : err)
    if (e)
      std::rethrow_exception(e);
}

// Fills `p` for the n_seq batch contigs of `orfs` (complete candidates
// [0, num_complete), then the 3'-open ones); reranked(l) says whether contig
// l is re-ranked. False when a candidate's contig is out of range or a part is
// not contig-sorted (the streamed paths then do not apply).
// (in parallel: the check, then one binary search per contig and part --
// this runs on the critical path before scoring)
template <class Reranked>
bool plan_stream(const ORFBatch &orfs, size_t n_seq, size_t num_complete,
                 Reranked &&reranked, StreamPlan &p) {
  const int64_t num_orfs = static_cast<int64_t>(orfs.size());
  const int32_t *sid = orfs.seq_ids.data();
  const int64_t nc = static_cast<int64_t>(num_complete);
  const int64_t nseq = static_cast<int64_t>(n_seq);
  int64_t bad = 0;
#ifdef DGF_WITH_OPENMP
#pragma omp parallel for schedule(static) reduction(+ : bad)
#endif
  for (int64_t i = 0; i < num_orfs; ++i)
    bad += sid[i] < 0 || sid[i] >= nseq ||
           (i > 0 && i != nc && sid[i - 1] > sid[i]);
  if (bad)
    return false;
  p.cb.resize(n_seq + 1);
  p.ob.resize(n_seq + 1);
  const int32_t *mid = sid + std::min(nc, num_orfs), *end = sid + num_orfs;
#ifdef DGF_WITH_OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int64_t l = 0; l <= nseq; ++l) {
    const int32_t v = static_cast<int32_t>(l);
    p.cb[l] = static_cast<size_t>(std::lower_bound(sid, mid, v) - sid);
    p.ob[l] = static_cast<size_t>(std::lower_bound(mid, end, v) - sid);
  }
  p.tail.assign(n_seq, 0);
  for (size_t l = 0; l < n_seq; ++l)
    p.tail[l] = reranked(l) ? 1 : 0;
  return true;
}

// The worker of the streamed paths: the single-pass scorer finishes a growing
// prefix of the batch contigs unit by unit (advance()); the worker thread runs
// `step(lo, hi)` on each newly finished range [lo, hi) of contigs, in order,
// after `setup()`. finish() hands over the rest, joins and rethrows a worker
// error; abort() (scoring failed) joins without rethrowing.
class PrefixWorker {
public:
  PrefixWorker(std::function<void()> setup,
               std::function<void(size_t, size_t)> step)
      : setup_(std::move(setup)), step_(std::move(step)) {
    thread_ = std::thread([this] { run(); });
  }
  ~PrefixWorker() { abort(); }
  PrefixWorker(const PrefixWorker &) = delete;
  PrefixWorker &operator=(const PrefixWorker &) = delete;

  // Contigs [0, f) are scored.
  void advance(size_t f) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      frontier_ = std::max(frontier_, f);
    }
    cv_.notify_one();
  }
  // All n contigs are scored: run the rest, join, rethrow a worker error.
  void finish(size_t n) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      frontier_ = std::max(frontier_, n);
      fin_ = true;
    }
    cv_.notify_one();
    if (thread_.joinable())
      thread_.join();
    if (err_)
      std::rethrow_exception(err_);
  }
  // Stop after the ranges already handed over and join (no rethrow).
  void abort() noexcept {
    {
      std::lock_guard<std::mutex> lk(mu_);
      fin_ = true;
    }
    cv_.notify_one();
    if (thread_.joinable())
      thread_.join();
  }

private:
  std::function<void()> setup_;
  std::function<void(size_t, size_t)> step_;
  std::mutex mu_;
  std::condition_variable cv_;
  size_t frontier_ = 0;
  bool fin_ = false;
  std::exception_ptr err_;
  std::thread thread_;

  void run() {
    size_t done = 0;
    try {
      setup_();
      for (;;) {
        size_t f;
        bool last;
        {
          std::unique_lock<std::mutex> lk(mu_);
          cv_.wait(lk, [&] { return frontier_ > done || fin_; });
          f = frontier_;
          last = fin_;
        }
        if (f > done) {
          step_(done, f);
          done = f;
        }
        if (last && done >= f)
          break;
      }
    } catch (...) {
      err_ = std::current_exception();
    }
  }
};

} // namespace dgf

#endif // DGF_SRC_CANDIDATE_ROWS_HPP
