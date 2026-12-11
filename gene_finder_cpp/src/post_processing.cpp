#include "dgf/post_processing.hpp"
#include "helper_lanes.hpp"
#include "omp_budget.hpp"
#include "wis_core.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>

#ifdef DGF_WITH_OPENMP
#include <omp.h>
#endif

namespace dgf {

// ============================================================================
// Length-conditional threshold
// ============================================================================

std::vector<uint8_t>
apply_length_conditional_threshold(const float *scores, const int *lengths,
                                   int n, const std::vector<LengthBin> &bins) {
  if (bins.empty()) {
    throw std::invalid_argument(
        "apply_length_conditional_threshold: bins must not be empty");
  }

  std::vector<uint8_t> keep(static_cast<size_t>(n), 0);

#ifdef DGF_WITH_OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int i = 0; i < n; i++) {
    keep[i] =
        (scores[i] >= bins[length_bin(bins, lengths[i])].threshold) ? 1u : 0u;
  }

  return keep;
}

// ============================================================================
// WIS - single-group DP
// ============================================================================

namespace {

enum class WisWeight { ScoreXLength, Score, Length };

// Resolved once per call (not a string compare per element).
WisWeight wis_weight(const std::string &fn) {
  if (fn == "score_x_length")
    return WisWeight::ScoreXLength;
  if (fn == "score")
    return WisWeight::Score;
  if (fn == "length")
    return WisWeight::Length;
  throw std::invalid_argument("apply_wis: unknown weight_fn '" + fn + "'");
}

double weight_for(WisWeight fn, double score, int length) {
  switch (fn) {
  case WisWeight::ScoreXLength:
    return score * static_cast<double>(length);
  case WisWeight::Score:
    return score;
  case WisWeight::Length:
    break;
  }
  return static_cast<double>(length);
}

} // namespace

bool wis_weight_fn_valid(const std::string &fn) {
  return fn == "score_x_length" || fn == "score" || fn == "length";
}

std::vector<uint8_t> apply_wis(const int *starts, const int *stops,
                               const float *scores, const int *sequence_ids,
                               const int8_t *strands, int n, int overlap_budget,
                               const std::string &weight_fn,
                               bool cross_strand) {
  std::vector<uint8_t> keep(static_cast<size_t>(n), 0);
  if (n == 0)
    return keep;

  if (!cross_strand && strands == nullptr) {
    throw std::invalid_argument(
        "apply_wis: strands required when cross_strand=false");
  }

  // Group keys: pack (seq_id) or (seq_id, strand) into a 64-bit key for a
  // single hash-map lookup per element. seq_id occupies the high 32 bits;
  // strand (mapped to {0,1}) sits in the low byte when used.
  auto pack_key = [&](int idx) -> int64_t {
    int64_t k = static_cast<int64_t>(sequence_ids[idx]) << 32;
    if (!cross_strand) {
      // strand encoded as 0 (rev) or 1 (fwd) - collapses any non-{+1,-1}
      // values gracefully without altering grouping.
      k |= (strands[idx] >= 0) ? 1 : 0;
    }
    return k;
  };

  std::unordered_map<int64_t, std::vector<int>> groups;
  groups.reserve(n / 8 + 1);
  for (int i = 0; i < n; i++) {
    groups[pack_key(i)].push_back(i);
  }

  // Resolve (and validate) weight_fn once before entering the parallel loop.
  const WisWeight wfn = wis_weight(weight_fn);

  // Collect groups into a flat vector so OpenMP can parallelize over them.
  std::vector<std::vector<int>> group_indices;
  group_indices.reserve(groups.size());
  for (auto &kv : groups) {
    group_indices.push_back(std::move(kv.second));
  }

#ifdef DGF_WITH_OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
  for (int g = 0; g < static_cast<int>(group_indices.size()); g++) {
    const auto &idx = group_indices[g];
    const int m = static_cast<int>(idx.size());
    if (m == 0)
      continue;

    // Sort indices within the group by (stop, start). lexsort((start, stop))
    // in numpy treats the LAST key as the primary - so the primary key is
    // ``stop`` (== g_max), tiebreak ``start`` (== g_min). lexsort is stable:
    // rows with the same interval keep their input order (the final index
    // tie-break; `idx` is ascending), which decides an exact weight tie.
    std::vector<int> sorted_idx(idx);
    std::sort(sorted_idx.begin(), sorted_idx.end(), [&](int a, int b) {
      if (stops[a] != stops[b])
        return stops[a] < stops[b];
      if (starts[a] != starts[b])
        return starts[a] < starts[b];
      return a < b;
    });

    std::vector<int> g_min(m), g_max(m);
    std::vector<double> weights(m);
    for (int i = 0; i < m; i++) {
      int oi = sorted_idx[i];
      g_min[i] = starts[oi];
      g_max[i] = stops[oi];
      int len = stops[oi] - starts[oi];
      weights[i] = weight_for(wfn, static_cast<double>(scores[oi]), len);
    }

    // Note: ``keep`` is written from multiple threads, but each thread only
    // writes the indices in its own group (groups are disjoint), so the
    // writes are race-free.
    std::vector<int> j_arr;
    std::vector<double> dp;
    std::vector<uint8_t> take;
    detail::wis_dp_sorted(g_min, g_max, weights, overlap_budget, j_arr, dp,
                          take, [&](int i) { keep[sorted_idx[i]] = 1u; });
  }

  return keep;
}

// ============================================================================
// apply_post_processing - chains WIS then the length threshold
// ============================================================================

std::vector<uint8_t>
post_processing_keep_mask(const std::vector<GenePrediction> &preds,
                          const PostProcessConfig &cfg,
                          std::vector<uint8_t> *wis_mask) {
  const int n = static_cast<int>(preds.size());
  std::vector<uint8_t> keep(n, 1);
  if (wis_mask)
    wis_mask->assign(n, 1);
  if (!cfg.any_enabled() || preds.empty()) {
    for (int i = 0; i < n; i++)
      if (preds[i].open3_row)
        keep[i] = 0u;
    return keep;
  }

  // Build SoA (struct-of-arrays) for the algorithms.
  std::vector<int> starts(n), stops(n), sequence_ids(n), lengths(n);
  std::vector<int8_t> strands(n);
  std::vector<float> scores(n);
  for (int i = 0; i < n; i++) {
    const auto &p = preds[i];
    // GenePrediction coords are forward (start <= stop); swap defensively if
    // a caller passes them reversed.
    int s = p.start;
    int e = p.stop;
    if (e < s)
      std::swap(s, e);
    starts[i] = s;
    stops[i] = e;
    lengths[i] = e - s;
    sequence_ids[i] = p.sequence_id;
    strands[i] = p.strand;
    scores[i] = p.score;
    // 3'-open candidate rows (only present under --partial-genes) are inputs
    // to the partial-gene module, never calls: keep them out of WIS.
    if (p.open3_row)
      keep[i] = 0u;
  }

  // Mask is updated cumulatively. Order: WIS first (de-overlap the full
  // argmax-survivor set by score x length), THEN the length-conditional
  // threshold trims weak calls from that layout. This matches the benchmark and
  // the threshold calibration (tuned on WIS survivors).
  if (cfg.wis_enabled) {
    // WIS over all candidates (keep mask still all-ones here, bar 3'-open
    // hand-off rows).
    std::vector<int> idx;
    idx.reserve(n);
    for (int i = 0; i < n; i++) {
      if (keep[i])
        idx.push_back(i);
    }
    if (!idx.empty()) {
      const int m = static_cast<int>(idx.size());
      std::vector<int> sub_starts(m), sub_stops(m), sub_seq_ids(m);
      std::vector<int8_t> sub_strands(m);
      std::vector<float> sub_scores(m);
      for (int k = 0; k < m; k++) {
        int i = idx[k];
        sub_starts[k] = starts[i];
        sub_stops[k] = stops[i];
        sub_seq_ids[k] = sequence_ids[i];
        sub_strands[k] = strands[i];
        sub_scores[k] = scores[i];
      }
      auto sub_mask = apply_wis(sub_starts.data(), sub_stops.data(),
                                sub_scores.data(), sub_seq_ids.data(),
                                sub_strands.data(), m, cfg.wis_overlap_budget,
                                cfg.wis_weight_fn, cfg.wis_cross_strand);
      for (int k = 0; k < m; k++) {
        if (!sub_mask[k]) {
          keep[idx[k]] = 0u;
        }
      }
    }
  }
  if (wis_mask)
    *wis_mask = keep;

  if (cfg.length_threshold_enabled) {
    auto mask = apply_length_conditional_threshold(
        scores.data(), lengths.data(), n, cfg.length_threshold_bins);
    // Calls the GBM re-ranker re-scored are gated with the GBM-tuned bins;
    // calls on contigs it skipped (auto_gbm) keep the network score and the
    // base bins. Mirrors the Python
    // PredictionOutput.filter_by_length_conditional.
    bool any_reranked = false;
    for (const auto &p : preds)
      any_reranked = any_reranked || p.reranked;
    if (any_reranked && !cfg.length_threshold_bins_gbm.empty()) {
      auto gbm_mask = apply_length_conditional_threshold(
          scores.data(), lengths.data(), n, cfg.length_threshold_bins_gbm);
      for (int i = 0; i < n; i++)
        if (preds[i].reranked)
          mask[i] = gbm_mask[i];
    }
    for (int i = 0; i < n; i++) {
      keep[i] = (keep[i] && mask[i]) ? 1u : 0u;
    }
  }
  return keep;
}

std::vector<GenePrediction>
apply_post_processing(const std::vector<GenePrediction> &preds,
                      const PostProcessConfig &cfg) {
  if (!cfg.any_enabled() || preds.empty()) {
    bool any_open3 = false;
    for (const auto &p : preds)
      any_open3 = any_open3 || p.open3_row;
    if (!any_open3)
      return preds;
  }
  const std::vector<uint8_t> keep = post_processing_keep_mask(preds, cfg);
  std::vector<GenePrediction> filtered;
  filtered.reserve(preds.size());
  for (size_t i = 0; i < preds.size(); i++) {
    if (keep[i])
      filtered.push_back(preds[i]);
  }
  return filtered;
}

std::vector<GenePrediction>
finish_post_processing(std::vector<GenePrediction> &&preds,
                       const std::vector<uint8_t> &raw,
                       const PostProcessConfig &cfg) {
  size_t n_raw = 0;
  for (uint8_t r : raw)
    n_raw += r ? 1 : 0;
  if (n_raw == 0)
    return std::move(preds);
  if (raw.size() != preds.size())
    throw std::invalid_argument("finish_post_processing: mask size mismatch");
  std::vector<GenePrediction> sub;
  sub.reserve(n_raw);
  for (size_t i = 0; i < preds.size(); i++)
    if (raw[i])
      sub.push_back(preds[i]);
  const std::vector<uint8_t> keep = post_processing_keep_mask(sub, cfg);
  std::vector<GenePrediction> out;
  out.reserve(preds.size());
  for (size_t i = 0, k = 0; i < preds.size(); i++) {
    if (!raw[i])
      out.push_back(preds[i]);
    else if (keep[k++])
      out.push_back(preds[i]);
  }
  return out;
}

// ============================================================================
// PostProcessWorker
// ============================================================================

PostProcessWorker::PostProcessWorker() = default;
PostProcessWorker::~PostProcessWorker() { stop(); }

void PostProcessWorker::start() {
  if (!lane_)
    lane_ = std::make_unique<HelperLanes>(1);
}

void PostProcessWorker::stop() { lane_.reset(); }

void PostProcessWorker::submit(std::vector<GenePrediction> preds,
                               PostProcessConfig cfg, Callback cb) {
  submit(
      std::move(preds),
      [cfg = std::move(cfg)](std::vector<GenePrediction> &p) {
        return apply_post_processing(p, cfg);
      },
      std::move(cb));
}

void PostProcessWorker::submit(std::vector<GenePrediction> preds,
                               Processor proc, Callback cb) {
  if (!lane_) {
    throw std::runtime_error("PostProcessWorker::submit called before start()");
  }
  struct Task {
    std::vector<GenePrediction> preds;
    Processor proc;
    Callback cb;
  };
  // The task runs with the submitting thread's OpenMP budget (its WIS /
  // threshold loops would otherwise run machine-wide teams per pipeline).
  // It takes its state out of the (future-shared) closure, so the
  // predictions and the callback's writers are freed when it finishes, not
  // at drain().
  pending_.push_back(
      lane_->submit(0, [t = std::make_unique<Task>(Task{
                            std::move(preds), std::move(proc), std::move(cb)}),
                        budget = omp_budget()]() mutable {
        std::unique_ptr<Task> task = std::move(t);
        omp_adopt(budget);
        auto filtered = task->proc(task->preds);
        if (task->cb)
          task->cb(filtered);
      }));
}

void PostProcessWorker::drain() {
  // Every task runs (a failed one does not stop the later ones); the first
  // exception is re-thrown once all have finished.
  std::exception_ptr first;
  for (auto &f : pending_) {
    try {
      f.get();
    } catch (...) {
      if (!first)
        first = std::current_exception();
    }
  }
  pending_.clear();
  if (first)
    std::rethrow_exception(first);
}

} // namespace dgf
