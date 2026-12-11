// InferencePipeline scores -> predictions: per-stop argmax, score gate,
// coding-potential re-ranker.
#include "candidate_rows.hpp"
#include "pipeline_internal.hpp"

#include <cassert>
#include <unordered_set>

namespace dgf {

namespace {

// --partial-genes: best start per (contig, strand, frame-aligned 3' edge)
// over the 3'-open candidates [num_complete, num_orfs), raw score, as
// open3_row rows (CandidateRows::open3_append). Chunked per contig (a key
// never spans contigs: candidates are appended contig by contig), chunks run
// in parallel on `budget` threads and are concatenated in order -> exactly
// the serial row list.
std::vector<GenePrediction> open3_rows(const CandidateRows &rows_of,
                                       const ORFBatch &orfs,
                                       size_t num_complete, size_t num_orfs,
                                       int budget) {
  DGF_NVTX_RANGE("partial_open3_argmax");
  // contig-aligned chunk bounds over [num_complete, num_orfs)
  const size_t n3 = num_orfs - num_complete;
  const size_t kMin = 4096;
  std::vector<size_t> bnd{num_complete};
  if (budget > 1 && n3 >= 2 * kMin) {
    const size_t target =
        std::max(kMin, n3 / (4 * static_cast<size_t>(budget)));
    size_t pos = num_complete + target;
    while (pos < num_orfs) {
      while (pos < num_orfs && orfs.seq_ids[pos] == orfs.seq_ids[pos - 1])
        pos++;
      if (pos >= num_orfs)
        break;
      bnd.push_back(pos);
      pos += target;
    }
  }
  bnd.push_back(num_orfs);
  const int nch = static_cast<int>(bnd.size()) - 1;
  if (nch == 1) {
    std::vector<GenePrediction> rows;
    rows_of.open3_append(bnd[0], bnd[1], rows);
    return rows;
  }
  std::vector<std::vector<GenePrediction>> part(nch);
#ifdef DGF_WITH_OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(budget)
#endif
  for (int c = 0; c < nch; c++) {
    part[c].reserve((bnd[c + 1] - bnd[c]) / 4 + 1);
    rows_of.open3_append(bnd[c], bnd[c + 1], part[c]);
  }
  size_t tot = 0;
  for (const auto &v : part)
    tot += v.size();
  std::vector<GenePrediction> rows;
  rows.reserve(tot);
  for (const auto &v : part)
    rows.insert(rows.end(), v.begin(), v.end());
  return rows;
}

constexpr size_t kMinChunk = size_t(1) << 16;

// Balanced chunk size of the per-stop argmax over n complete candidates.
size_t chunk_target(size_t n, int nthr) {
  return std::max(kMinChunk, n / (4 * static_cast<size_t>(nthr)));
}

// Contig-aligned chunk bounds of the per-stop argmax over the complete
// candidates [0, n): the candidates are canonically sorted by contig
// (process_batch) and a key never spans contigs, so each chunk's
// first-encounter winner list is exactly the serial one's slice. One chunk
// when the batch is small, single-threaded or not contig-sorted.
std::vector<size_t> chunk_bounds(const ORFBatch &orfs, size_t n) {
  std::vector<size_t> bounds{0};
  const int nthr = omp_budget();
  if (nthr > 1 && n >= 2 * kMinChunk) {
    bool sorted = true;
#ifdef DGF_WITH_OPENMP
#pragma omp parallel for schedule(static) reduction(&& : sorted)
#endif
    for (size_t i = 1; i < n; i++)
      sorted = sorted && orfs.seq_ids[i - 1] <= orfs.seq_ids[i];
    if (sorted) {
      const size_t target = chunk_target(n, nthr);
      size_t pos = target;
      while (pos < n) {
        // advance to the next contig boundary
        while (pos < n && orfs.seq_ids[pos] == orfs.seq_ids[pos - 1])
          pos++;
        if (pos >= n)
          break;
        bounds.push_back(pos);
        pos += target;
      }
    }
  }
  bounds.push_back(n);
  return bounds;
}

// The per-stop argmax winners of each chunk [bounds[c], bounds[c + 1]) of
// the n complete candidates; concatenated in chunk order they are the serial
// winner list.
std::vector<std::vector<size_t>>
collect_winners(const CandidateRows &rows_of, const std::vector<size_t> &bounds,
                size_t n) {
  const int nchunks = static_cast<int>(bounds.size()) - 1;
  std::vector<std::vector<size_t>> chunk_winners(nchunks);
#ifdef DGF_WITH_OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (nchunks > 1)
#endif
  for (int c = 0; c < nchunks; c++)
    rows_of.argmax_winners(bounds[c], bounds[c + 1], chunk_winners[c]);
  return chunk_winners;
}

// Gate + per-stop argmax: most candidates lose, so the winners are selected
// by index straight from the ORF batch (argmax key and score) and a
// GenePrediction is built only for each winner. Ties keep the lower candidate
// index, matching pandas idxmax in filter_most_probable_by_stop (the Python
// mirror). `extra`: room reserved for the rows appended later.
std::vector<GenePrediction> argmax_predictions(const CandidateRows &rows_of,
                                               const ORFBatch &orfs, size_t n,
                                               size_t extra) {
  const std::vector<size_t> bounds = chunk_bounds(orfs, n);
  const std::vector<std::vector<size_t>> chunk_winners =
      collect_winners(rows_of, bounds, n);
  const int nchunks = static_cast<int>(chunk_winners.size());
  if (nchunks == 1) {
    // one chunk: build the winners' rows in place (no staging copy)
    const std::vector<size_t> &w = chunk_winners[0];
    std::vector<GenePrediction> predictions;
    predictions.reserve(w.size() + extra);
    GenePrediction p;
    for (size_t j : w)
      if (rows_of.build(j, p))
        predictions.push_back(p);
    return predictions;
  }
  std::vector<size_t> woff(nchunks + 1, 0);
  for (int c = 0; c < nchunks; c++)
    woff[c + 1] = woff[c] + chunk_winners[c].size();
  std::vector<GenePrediction> built(woff[nchunks]);
  std::vector<uint8_t> ok(woff[nchunks], 0);
#ifdef DGF_WITH_OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (nchunks > 1)
#endif
  for (int c = 0; c < nchunks; c++)
    for (size_t j = 0; j < chunk_winners[c].size(); j++)
      ok[woff[c] + j] =
          rows_of.build(chunk_winners[c][j], built[woff[c] + j]) ? 1 : 0;
  // + room for the 3'-open rows appended at the end (upper bound: one per
  // candidate): appending them must not reallocate + copy (and page-fault)
  // the whole multi-million-row vector on the critical path.
  std::vector<GenePrediction> predictions;
  predictions.reserve(built.size() + extra);
  for (size_t j = 0; j < built.size(); j++)
    if (ok[j])
      predictions.push_back(built[j]);
  return predictions;
}

// Without the per-stop argmax: every gated complete candidate [0, n), in
// candidate order. `extra`: room reserved for the rows appended later.
std::vector<GenePrediction> gated_predictions(const CandidateRows &rows_of,
                                              size_t n, size_t num_orfs,
                                              size_t extra) {
  std::vector<GenePrediction> predictions;
  // Parallel filtering with thread-local vectors. The per-thread results are
  // concatenated in thread order (schedule(static) gives thread t the t-th
  // contiguous chunk), so the output keeps the candidate order (an
  // `omp critical` append would make the row order depend on which thread
  // finished first).
  std::vector<std::vector<GenePrediction>> per_thread;
#ifdef DGF_WITH_OPENMP
#pragma omp parallel
#endif
  {
#ifdef DGF_WITH_OPENMP
#pragma omp single
#endif
    per_thread.resize(omp_team());
    std::vector<GenePrediction> &local_preds = per_thread[omp_thread()];
    local_preds.reserve(num_orfs / (2 * omp_team()) + 1);

#ifdef DGF_WITH_OPENMP
#pragma omp for schedule(static)
#endif
    for (size_t i = 0; i < n; i++) {
      GenePrediction pred;
      if (rows_of.build(i, pred))
        local_preds.push_back(pred);
    }
  }
  size_t total = 0;
  for (const auto &v : per_thread)
    total += v.size();
  predictions.reserve(total + extra);
  for (const auto &v : per_thread)
    predictions.insert(predictions.end(), v.begin(), v.end());
  return predictions;
}

} // namespace

std::vector<GenePrediction> InferencePipeline::Impl::scores_to_predictions(
    const ORFBatch &orfs, const float *scores, size_t num_orfs,
    const std::vector<int32_t> &seq_indices,
    const std::vector<int64_t> &offsets,
    const std::vector<std::string> &sequences, size_t num_complete) {
  // Scalar score gate, bypassed under the length-conditional gate to match
  // Python. See PipelineConfig::effective_score_gate() for the rationale.
  const float score_gate = config_.effective_score_gate();

  // gate + remap, per-stop argmax, 3'-open argmax (candidate_rows.hpp: one
  // definition shared with the streamed paths)
  const CandidateRows rows_of(orfs, scores, seq_indices, offsets, score_gate,
                              config_.save_all_orfs);

  // --partial-genes: the 3'-open rows (open3_rows; never re-ranked, never
  // calls by themselves), computed on a helper thread (reads only orfs /
  // scores) while the per-stop argmax + re-ranker run, appended after them.
  // The helper uses half the pipeline's OpenMP budget: the per-stop argmax
  // runs concurrently on the caller.
  std::future<std::vector<GenePrediction>> open3_future;
  if (num_orfs > num_complete) {
    const int am_budget = std::max(1, omp_budget() / 2);
    open3_future = std::async(
        std::launch::async, [&, num_orfs, num_complete, am_budget]() {
          return open3_rows(rows_of, orfs, num_complete, num_orfs, am_budget);
        });
  }

  const size_t extra = num_orfs - num_complete;
  std::vector<GenePrediction> predictions =
      config_.max_score_per_stop_frame
          ? argmax_predictions(rows_of, orfs, num_complete, extra)
          : gated_predictions(rows_of, num_complete, num_orfs, extra);

  // Sort for deterministic output if requested
  if (config_.deterministic_output) {
    std::sort(predictions.begin(), predictions.end(),
              [](const GenePrediction &a, const GenePrediction &b) {
                if (a.sequence_id != b.sequence_id)
                  return a.sequence_id < b.sequence_id;
                if (a.strand != b.strand)
                  return a.strand < b.strand;
                return a.start < b.start;
              });
  }

  // Coding-potential re-rank: argmax survivors -> re-score -> (length-threshold
  // + WIS run downstream).
  if (reranker_ && reranker_->loaded() && !predictions.empty())
    rerank_and_gate(predictions, orfs, seq_indices, offsets, sequences,
                    num_complete);

  // --partial-genes: the 3'-open rows computed above, appended last.
  if (open3_future.valid()) {
    ScopedTimer t_am(stats_.partial_open3_argmax_ms); // exposed (join) time
    std::vector<GenePrediction> rows = open3_future.get();
    stats_.num_open3_rows += rows.size();
    predictions.insert(predictions.end(), rows.begin(), rows.end());
  }

  stats_.num_predictions += predictions.size();
  return predictions;
}

void InferencePipeline::Impl::rerank_and_gate(
    std::vector<GenePrediction> &predictions, const ORFBatch &orfs,
    const std::vector<int32_t> &seq_indices,
    const std::vector<int64_t> &offsets,
    const std::vector<std::string> &sequences, size_t num_complete,
    size_t cand_lo) {
  apply_reranker(predictions, orfs, seq_indices, offsets, sequences,
                 num_complete, cand_lo);
  // Scalar mode: the gate before the argmax saw the network score; re-apply it
  // to the re-ranked score so no call below the threshold is emitted (no-op
  // under the length-conditional gate, where the score gate is 0).
  const float score_gate = config_.effective_score_gate();
  if (score_gate > 0.0f && !config_.save_all_orfs)
    predictions.erase(std::remove_if(predictions.begin(), predictions.end(),
                                     [&](const GenePrediction &p) {
                                       return !(p.score >= score_gate);
                                     }),
                      predictions.end());
}

void InferencePipeline::Impl::apply_reranker(
    std::vector<GenePrediction> &predictions, const ORFBatch &orfs,
    const std::vector<int32_t> &seq_indices,
    const std::vector<int64_t> &offsets,
    const std::vector<std::string> &sequences, size_t num_complete,
    size_t cand_lo) {
  // Precondition: one prediction per biological stop. The re-ranker rewrites
  // every score it is handed, so if the argmax has not already collapsed
  // competing starts, the losers come back with fresh scores and compete
  // downstream in WIS - moving starts and emitting two calls for one gene.
  // Debug-only: O(n) hashing is pointless work in the throughput path.
  assert(([&] {
           std::unordered_set<int64_t> seen;
           for (const auto &p : predictions) {
             const int32_t bio_stop = (p.strand == 1) ? p.stop : p.start;
             const int64_t key = (static_cast<int64_t>(p.sequence_id) << 34) ^
                                 (static_cast<int64_t>(bio_stop) << 2) ^
                                 static_cast<int64_t>(p.strand & 3);
             if (!seen.insert(key).second)
               return false;
           }
           return true;
         }()) &&
         "apply_reranker requires per-stop argmax survivors (see "
         "max_score_per_stop_frame)");

  // Batch contigs are indexed 0..n_local-1 (few per batch), so group with plain
  // vectors, not hash maps.
  const size_t n_local = sequences.size();
  std::vector<int32_t> fasta_to_local(
      0); // FASTA id -> local index; small dense remap via max id
  int32_t max_fid = -1;
  for (int32_t fid : seq_indices)
    max_fid = std::max(max_fid, fid);
  fasta_to_local.assign(static_cast<size_t>(max_fid + 1), -1);
  for (size_t l = 0; l < seq_indices.size(); ++l)
    if (seq_indices[l] >= 0)
      fasta_to_local[seq_indices[l]] = static_cast<int32_t>(l);

  // Long ORFs (>= 900 bp) per batch-local contig, in local coords, for
  // self-training the coding table.
  std::vector<std::vector<RerankOrf>> long_by_local(n_local);
  for (size_t i = cand_lo; i < num_complete; ++i) { // complete candidates
    int L = static_cast<int>(orfs.stops[i]) - static_cast<int>(orfs.starts[i]);
    if (L < 900)
      continue;
    int32_t local_id = orfs.seq_ids[i];
    if (local_id < 0 || static_cast<size_t>(local_id) >= n_local)
      continue;
    int64_t base = offsets[local_id];
    long_by_local[local_id].push_back(
        {static_cast<int32_t>(orfs.starts[i] - base),
         static_cast<int32_t>(orfs.stops[i] - base), orfs.strands[i]});
  }

  // Group surviving predictions by batch-local contig; re-score each contig,
  // write scores back in place.
  std::vector<std::vector<size_t>> pred_by_local(n_local);
  for (size_t k = 0; k < predictions.size(); ++k) {
    int32_t fid = predictions[k].sequence_id;
    int32_t local_id = (fid >= 0 && fid <= max_fid) ? fasta_to_local[fid] : -1;
    if (local_id >= 0)
      pred_by_local[local_id].push_back(k);
  }
  // Build each contig's re-rank inputs (persist them so RerankBatchItem
  // pointers stay valid), then re-score every contig in ONE batched call -
  // amortizes the per-contig launch overhead.
  std::vector<std::vector<RerankOrf>> b_long, b_surv;
  std::vector<std::vector<float>> b_cl1;
  std::vector<std::vector<size_t>> b_idx;
  std::vector<const std::string *> b_seq;
  b_long.reserve(n_local);
  b_surv.reserve(n_local);
  b_cl1.reserve(n_local);
  b_idx.reserve(n_local);
  b_seq.reserve(n_local);
  for (size_t local_id = 0; local_id < n_local; ++local_id) {
    const auto &idxs = pred_by_local[local_id];
    if (idxs.empty())
      continue;
    const std::string &seq = sequences[local_id];
    // auto_gbm: skip the GBM on short/fragmented contigs (keep the network
    // score there)
    if (!config_.reranked_contig(seq.size()))
      continue;
    std::vector<RerankOrf> survivors;
    std::vector<float> cl1;
    survivors.reserve(idxs.size());
    cl1.reserve(idxs.size());
    for (size_t k : idxs) {
      survivors.push_back(
          {predictions[k].start, predictions[k].stop, predictions[k].strand});
      cl1.push_back(predictions[k].score);
    }
    if (!long_by_local[local_id].empty())
      b_long.push_back(std::move(long_by_local[local_id]));
    else
      b_long.push_back(survivors); // no long ORFs: self-train on the survivors
    b_seq.push_back(&seq);
    b_surv.push_back(std::move(survivors));
    b_cl1.push_back(std::move(cl1));
    b_idx.push_back(idxs);
  }
  if (b_seq.empty())
    return;
  std::vector<RerankBatchItem> items(b_seq.size());
  for (size_t i = 0; i < b_seq.size(); ++i)
    items[i] = {b_seq[i], &b_long[i], &b_surv[i], &b_cl1[i]};
  std::vector<std::vector<float>> rescored =
      reranker_->rescore_batch(items, config_.reranker_device_logratio);
  for (size_t i = 0; i < items.size(); ++i)
    for (size_t j = 0; j < b_idx[i].size(); ++j) {
      predictions[b_idx[i][j]].score = rescored[i][j];
      predictions[b_idx[i][j]].reranked = 1;
    }
}

} // namespace dgf
