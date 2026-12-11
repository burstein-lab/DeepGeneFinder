// C++ post-processing tests (length thresholds, WIS, apply_post_processing,
// PostProcessWorker). Most have a counterpart with the same behaviour in
// tests/inference/test_post_processing.py (snake_case there); when either side
// changes, update the pair to keep the cross-language parity.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "dgf/post_processing.hpp"
#include "dgf/types.hpp"

namespace {

const std::vector<dgf::LengthBin> kDefaultBins = {
    {150, 0.80f},
    {300, 0.60f},
    {std::numeric_limits<int>::max(), 0.20f},
};

} // namespace

// ----------------------------------------------------------------------------
// Length-conditional threshold
// ----------------------------------------------------------------------------

TEST(LengthConditionalThreshold, FiltersEachBucket) {
  std::vector<float> scores{0.79f, 0.81f, 0.59f, 0.61f, 0.19f, 0.21f};
  std::vector<int> lengths{100, 100, 200, 200, 500, 500};
  auto keep = dgf::apply_length_conditional_threshold(
      scores.data(), lengths.data(), 6, kDefaultBins);
  std::vector<uint8_t> expected{0, 1, 0, 1, 0, 1};
  EXPECT_EQ(keep, expected);
}

TEST(LengthConditionalThreshold, BoundaryValues) {
  // Mirrors Python test_boundary_values:
  // 149bp@0.79: tiny needs 0.80 -> drop
  // 150bp@0.59: short needs 0.60 -> drop
  // 299bp@0.59: short needs 0.60 -> drop
  // 300bp@0.20: long needs 0.20 -> keep
  std::vector<float> scores{0.79f, 0.59f, 0.59f, 0.20f};
  std::vector<int> lengths{149, 150, 299, 300};
  auto keep = dgf::apply_length_conditional_threshold(
      scores.data(), lengths.data(), 4, kDefaultBins);
  std::vector<uint8_t> expected{0, 0, 0, 1};
  EXPECT_EQ(keep, expected);
}

TEST(LengthConditionalThreshold, EmptyInput) {
  auto keep = dgf::apply_length_conditional_threshold(nullptr, nullptr, 0,
                                                      kDefaultBins);
  EXPECT_EQ(keep.size(), 0u);
}

TEST(LengthConditionalThreshold, EmptyBinsRejected) {
  std::vector<float> scores{0.5f};
  std::vector<int> lengths{100};
  EXPECT_THROW(dgf::apply_length_conditional_threshold(scores.data(),
                                                       lengths.data(), 1, {}),
               std::invalid_argument);
}

// ----------------------------------------------------------------------------
// WIS
// ----------------------------------------------------------------------------

TEST(WIS, SimpleOverlapPicksHighestWeight) {
  // Three nested ORFs; only the highest-scoring one survives.
  std::vector<int> starts{100, 110, 120};
  std::vector<int> stops{400, 410, 420};
  std::vector<float> scores{0.8f, 0.9f, 0.7f};
  std::vector<int> seq_ids{0, 0, 0};

  auto keep = dgf::apply_wis(starts.data(), stops.data(), scores.data(),
                             seq_ids.data(), nullptr, 3, /*overlap_budget=*/0,
                             "score_x_length", /*cross_strand=*/true);
  std::vector<uint8_t> expected{0, 1, 0};
  EXPECT_EQ(keep, expected);
}

TEST(WIS, NonOverlappingAllKept) {
  std::vector<int> starts{0, 500, 1000};
  std::vector<int> stops{300, 800, 1300};
  std::vector<float> scores{0.5f, 0.5f, 0.5f};
  std::vector<int> seq_ids{0, 0, 0};

  auto keep = dgf::apply_wis(starts.data(), stops.data(), scores.data(),
                             seq_ids.data(), nullptr, 3, /*overlap_budget=*/0,
                             "score_x_length", /*cross_strand=*/true);
  std::vector<uint8_t> expected{1, 1, 1};
  EXPECT_EQ(keep, expected);
}

TEST(WIS, OverlapBudgetAllowsShortOverlap) {
  // Two ORFs overlapping by 30 bp.
  std::vector<int> starts{0, 270};
  std::vector<int> stops{300, 570};
  std::vector<float> scores{0.5f, 0.5f};
  std::vector<int> seq_ids{0, 0};

  auto keep_strict = dgf::apply_wis(starts.data(), stops.data(), scores.data(),
                                    seq_ids.data(), nullptr, 2,
                                    /*budget=*/0, "score_x_length", true);
  auto keep_lax = dgf::apply_wis(starts.data(), stops.data(), scores.data(),
                                 seq_ids.data(), nullptr, 2,
                                 /*budget=*/30, "score_x_length", true);
  // Strict: 30 bp overlap exceeds 0 -> only one kept.
  size_t kept_strict = 0;
  for (auto v : keep_strict)
    kept_strict += v ? 1u : 0u;
  EXPECT_EQ(kept_strict, 1u);
  // Lax: budget=30 lets the j-array find the prior interval -> both kept.
  std::vector<uint8_t> expected_lax{1, 1};
  EXPECT_EQ(keep_lax, expected_lax);
}

TEST(WIS, PerGenomePartition) {
  // Same coords on two contigs - they shouldn't compete.
  std::vector<int> starts{100, 100};
  std::vector<int> stops{400, 400};
  std::vector<float> scores{0.5f, 0.5f};
  std::vector<int> seq_ids{0, 1};

  auto keep =
      dgf::apply_wis(starts.data(), stops.data(), scores.data(), seq_ids.data(),
                     nullptr, 2, 0, "score_x_length", true);
  std::vector<uint8_t> expected{1, 1};
  EXPECT_EQ(keep, expected);
}

TEST(WIS, CrossStrandPicksOne) {
  // Same genomic interval on both strands.
  std::vector<int> starts{100, 100};
  std::vector<int> stops{400, 400};
  std::vector<float> scores{0.7f, 0.9f};
  std::vector<int> seq_ids{0, 0};
  std::vector<int8_t> strands{1, -1};

  auto keep_cross = dgf::apply_wis(starts.data(), stops.data(), scores.data(),
                                   seq_ids.data(), strands.data(), 2, 0,
                                   "score_x_length", /*cross_strand=*/true);
  auto keep_per = dgf::apply_wis(starts.data(), stops.data(), scores.data(),
                                 seq_ids.data(), strands.data(), 2, 0,
                                 "score_x_length", /*cross_strand=*/false);
  std::vector<uint8_t> expected_cross{0, 1};
  std::vector<uint8_t> expected_per{1, 1};
  EXPECT_EQ(keep_cross, expected_cross);
  EXPECT_EQ(keep_per, expected_per);
}

// Exact weight tie on one interval (both strands, many copies): the first row
// in input order wins, like numpy's stable lexsort in the Python resolver
// (gene_finder.inference.post_processing.wis). std::sort alone left it to the
// sort implementation.
TEST(WIS, ExactTieKeepsFirstInInputOrder) {
  for (int n : {2, 3, 17, 40}) {
    std::vector<int> starts(n, 100), stops(n, 400), seq_ids(n, 0);
    std::vector<float> scores(n, 0.5f);
    std::vector<int8_t> strands(n);
    for (int i = 0; i < n; ++i)
      strands[i] = i % 2 ? -1 : 1;
    auto keep = dgf::apply_wis(starts.data(), stops.data(), scores.data(),
                               seq_ids.data(), strands.data(), n, 60,
                               "score_x_length", /*cross_strand=*/true);
    std::vector<uint8_t> expected(n, 0);
    expected[0] = 1; // == the Python resolver
    EXPECT_EQ(keep, expected) << "n=" << n;
  }
}

TEST(WIS, WeightFnScoreVsScoreXLength) {
  // With weight=score, the longest interval does not win automatically.
  std::vector<int> starts{100, 110};
  std::vector<int> stops{400, 200};
  std::vector<float> scores{0.7f, 0.95f};
  std::vector<int> seq_ids{0, 0};

  auto keep_sl =
      dgf::apply_wis(starts.data(), stops.data(), scores.data(), seq_ids.data(),
                     nullptr, 2, 0, "score_x_length", true);
  auto keep_s = dgf::apply_wis(starts.data(), stops.data(), scores.data(),
                               seq_ids.data(), nullptr, 2, 0, "score", true);
  // score_x_length: 0.7 * 300 = 210 vs 0.95 * 90 = 85.5 -> first wins.
  std::vector<uint8_t> expected_sl{1, 0};
  // score-only: 0.95 > 0.7 -> second wins.
  std::vector<uint8_t> expected_s{0, 1};
  EXPECT_EQ(keep_sl, expected_sl);
  EXPECT_EQ(keep_s, expected_s);
}

TEST(WIS, WeightFnInvalidRejected) {
  std::vector<int> starts{0};
  std::vector<int> stops{100};
  std::vector<float> scores{0.5f};
  std::vector<int> seq_ids{0};
  EXPECT_THROW(dgf::apply_wis(starts.data(), stops.data(), scores.data(),
                              seq_ids.data(), nullptr, 1, 0, "bogus", true),
               std::invalid_argument);
}

TEST(WIS, EmptyInput) {
  auto keep = dgf::apply_wis(nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0,
                             "score_x_length", true);
  EXPECT_EQ(keep.size(), 0u);
}

TEST(WIS, PerStrandRequiresStrandsArg) {
  std::vector<int> starts{0};
  std::vector<int> stops{100};
  std::vector<float> scores{0.5f};
  std::vector<int> seq_ids{0};
  EXPECT_THROW(dgf::apply_wis(starts.data(), stops.data(), scores.data(),
                              seq_ids.data(), /*strands=*/nullptr, 1, 0,
                              "score_x_length", /*cross_strand=*/false),
               std::invalid_argument);
}

// ----------------------------------------------------------------------------
// Optimality against exhaustive search
// ----------------------------------------------------------------------------

namespace {

// Whether the rows `sel` of one group may all be kept: ordered by (stop,
// start), each row's stop lies within `budget` bp after the next row's start
// (stops ascend, so checking neighbours covers every pair).
bool wis_feasible(std::vector<int> sel, const std::vector<int> &starts,
                  const std::vector<int> &stops, int budget) {
  std::sort(sel.begin(), sel.end(), [&](int a, int b) {
    return std::make_pair(stops[a], starts[a]) <
           std::make_pair(stops[b], starts[b]);
  });
  for (size_t k = 1; k < sel.size(); ++k)
    if (stops[sel[k - 1]] > starts[sel[k]] + budget)
      return false;
  return true;
}

// The largest total weight of a feasible subset of `group` (every subset
// tried: |group| <= 12).
double wis_brute_force(const std::vector<int> &group,
                       const std::vector<int> &starts,
                       const std::vector<int> &stops,
                       const std::vector<double> &w, int budget) {
  double best = 0.0;
  const int m = static_cast<int>(group.size());
  for (uint32_t mask = 1; mask < (1u << m); ++mask) {
    std::vector<int> sel;
    double tot = 0.0;
    for (int k = 0; k < m; ++k)
      if (mask >> k & 1u) {
        sel.push_back(group[k]);
        tot += w[group[k]];
      }
    if (tot > best && wis_feasible(sel, starts, stops, budget))
      best = tot;
  }
  return best;
}

} // namespace

// apply_wis keeps, per group (contig, or contig x strand), a feasible set of
// maximum total weight: checked against exhaustive search on small random
// groups, for every weight function, both grouping modes and several budgets.
TEST(WIS, MatchesBruteForceOptimum) {
  std::mt19937_64 rng(42);
  std::uniform_int_distribution<int> start_dist(0, 2999), len_dist(150, 899),
      m_dist(0, 12), seq_dist(1, 3);
  std::uniform_real_distribution<float> score_dist(0.2f, 0.99f);
  const char *fns[] = {"score_x_length", "score", "length"};
  const int budgets[] = {0, 30, 60, 120};
  int groups_checked = 0;
  for (int trial = 0; trial < 240; ++trial) {
    const char *fn = fns[trial % 3];
    const int budget = budgets[(trial / 3) % 4];
    const bool cross = (trial / 12) % 2 == 0;
    std::vector<int> starts, stops, seq_ids;
    std::vector<int8_t> strands;
    std::vector<float> scores;
    const int n_seq = seq_dist(rng);
    for (int sq = 0; sq < n_seq; ++sq)
      for (int k = m_dist(rng); k > 0; --k) {
        starts.push_back(start_dist(rng));
        stops.push_back(starts.back() + len_dist(rng));
        scores.push_back(score_dist(rng));
        seq_ids.push_back(sq);
        strands.push_back(rng() & 1 ? 1 : -1);
      }
    const int n = static_cast<int>(starts.size());
    const auto keep =
        dgf::apply_wis(starts.data(), stops.data(), scores.data(),
                       seq_ids.data(), strands.data(), n, budget, fn, cross);
    ASSERT_EQ(keep.size(), static_cast<size_t>(n));
    std::vector<double> w(n);
    for (int i = 0; i < n; ++i) {
      const double len = stops[i] - starts[i];
      w[i] = fn[0] == 'l'                 ? len
             : std::string(fn) == "score" ? scores[i]
                                          : scores[i] * len;
    }
    for (int sq = 0; sq < n_seq; ++sq)
      for (int strand : {1, -1}) {
        if (cross && strand == -1)
          continue;
        std::vector<int> group, kept;
        double kept_w = 0.0;
        for (int i = 0; i < n; ++i)
          if (seq_ids[i] == sq && (cross || strands[i] == strand)) {
            group.push_back(i);
            if (keep[i]) {
              kept.push_back(i);
              kept_w += w[i];
            }
          }
        EXPECT_TRUE(wis_feasible(kept, starts, stops, budget))
            << "trial " << trial << " contig " << sq;
        const double best = wis_brute_force(group, starts, stops, w, budget);
        EXPECT_NEAR(kept_w, best, 1e-9 * std::max(1.0, best))
            << "trial " << trial << " contig " << sq << " (" << fn
            << ", budget " << budget << ")";
        groups_checked += !group.empty();
      }
  }
  EXPECT_GT(groups_checked, 300);
}

// ----------------------------------------------------------------------------
// apply_post_processing - chains length-threshold + WIS
// ----------------------------------------------------------------------------

TEST(ApplyPostProcessing, BothFiltersDisabledIsIdentity) {
  std::vector<dgf::GenePrediction> preds = {
      {0, 100, 400, 1, 0, 0.5f},
      {0, 100, 400, -1, 0, 0.6f},
  };
  dgf::PostProcessConfig cfg;
  cfg.wis_enabled = false;
  cfg.length_threshold_enabled = false;
  auto out = dgf::apply_post_processing(preds, cfg);
  EXPECT_EQ(out.size(), preds.size());
  EXPECT_EQ(out[0].score, 0.5f);
  EXPECT_EQ(out[1].score, 0.6f);
}

TEST(ApplyPostProcessing, GbmBinsOnlyForRerankedCalls) {
  // Same 500 bp call @ 0.15 on two contigs: the re-ranked one is gated with
  // the GBM bins (0.10 -> keep), the other with the base bins (0.20 -> drop).
  std::vector<dgf::GenePrediction> preds = {
      {0, 1000, 1500, 1, 0, 0.15f},
      {1, 1000, 1500, 1, 0, 0.15f},
  };
  preds[0].reranked = 1;
  dgf::PostProcessConfig cfg;
  cfg.wis_enabled = false;
  cfg.length_threshold_enabled = true;
  cfg.length_threshold_bins = kDefaultBins;
  cfg.length_threshold_bins_gbm = {{std::numeric_limits<int>::max(), 0.10f}};
  auto out = dgf::apply_post_processing(preds, cfg);
  ASSERT_EQ(out.size(), 1u);
  EXPECT_EQ(out[0].sequence_id, 0);
  // No re-ranked calls: the GBM bins are never used.
  preds[0].reranked = 0;
  EXPECT_TRUE(dgf::apply_post_processing(preds, cfg).empty());
}

TEST(ApplyPostProcessing, LengthThresholdOnly) {
  std::vector<dgf::GenePrediction> preds = {
      // 100 bp @ 0.79 -> tiny bucket needs 0.80 -> drop.
      {0, 0, 100, 1, 0, 0.79f},
      // 200 bp @ 0.61 -> short bucket needs 0.60 -> keep.
      {0, 200, 400, 1, 0, 0.61f},
      // 500 bp @ 0.21 -> long bucket needs 0.20 -> keep.
      {0, 1000, 1500, 1, 0, 0.21f},
  };
  dgf::PostProcessConfig cfg;
  cfg.length_threshold_enabled = true;
  cfg.length_threshold_bins = kDefaultBins;
  auto out = dgf::apply_post_processing(preds, cfg);
  ASSERT_EQ(out.size(), 2u);
  EXPECT_EQ(out[0].start, 200);
  EXPECT_EQ(out[1].start, 1000);
}

TEST(ApplyPostProcessing, WISOnly) {
  // Three nested ORFs on the same contig.
  std::vector<dgf::GenePrediction> preds = {
      {0, 100, 400, 1, 0, 0.8f},
      {0, 110, 410, 1, 0, 0.9f},
      {0, 120, 420, 1, 0, 0.7f},
  };
  dgf::PostProcessConfig cfg;
  cfg.wis_enabled = true;
  cfg.wis_overlap_budget = 0;
  auto out = dgf::apply_post_processing(preds, cfg);
  ASSERT_EQ(out.size(), 1u);
  EXPECT_FLOAT_EQ(out[0].score, 0.9f);
}

TEST(ApplyPostProcessing, ChainedFilters) {
  // Length-threshold drops a low-score short ORF; WIS resolves remaining
  // overlap.
  std::vector<dgf::GenePrediction> preds = {
      {0, 0, 100, 1, 0, 0.5f},   // 100 bp @ 0.5 - dropped by tiny threshold
      {0, 100, 400, 1, 0, 0.8f}, // 300 bp - kept by length, then WIS
      {0, 110, 410, 1, 0, 0.9f}, // 300 bp - kept by length, wins WIS
  };
  dgf::PostProcessConfig cfg;
  cfg.length_threshold_enabled = true;
  cfg.length_threshold_bins = kDefaultBins;
  cfg.wis_enabled = true;
  cfg.wis_overlap_budget = 0;
  auto out = dgf::apply_post_processing(preds, cfg);
  ASSERT_EQ(out.size(), 1u);
  EXPECT_FLOAT_EQ(out[0].score, 0.9f);
}

// ----------------------------------------------------------------------------
// PostProcessWorker - async streaming behavior
// ----------------------------------------------------------------------------

TEST(PostProcessWorker, ProcessesSubmittedTasksInOrder) {
  dgf::PostProcessWorker worker;
  worker.start();

  std::mutex mu;
  std::vector<int> order;

  for (int g = 0; g < 5; g++) {
    std::vector<dgf::GenePrediction> preds = {
        {g, 100, 400, 1, 0, 0.8f},
        {g, 110, 410, 1, 0, 0.9f},
    };
    dgf::PostProcessConfig cfg;
    cfg.wis_enabled = true;
    cfg.wis_overlap_budget = 0;
    worker.submit(std::move(preds), cfg,
                  [&order, &mu, g](std::vector<dgf::GenePrediction> &out) {
                    EXPECT_EQ(out.size(), 1u);
                    EXPECT_FLOAT_EQ(out[0].score, 0.9f);
                    std::lock_guard<std::mutex> lock(mu);
                    order.push_back(g);
                  });
  }

  worker.drain();
  worker.stop();

  ASSERT_EQ(order.size(), 5u);
  // FIFO guarantee.
  for (int g = 0; g < 5; g++)
    EXPECT_EQ(order[g], g);
}

TEST(PostProcessWorker, DrainPropagatesException) {
  dgf::PostProcessWorker worker;
  worker.start();

  std::vector<dgf::GenePrediction> preds = {{0, 0, 100, 1, 0, 0.5f}};
  dgf::PostProcessConfig cfg;
  cfg.length_threshold_enabled =
      false; // isolate WIS: keep the pred out of the default length gate
  cfg.wis_enabled = true;
  cfg.wis_weight_fn = "bogus"; // triggers std::invalid_argument
  worker.submit(std::move(preds), cfg, {});

  EXPECT_THROW(worker.drain(), std::invalid_argument);
  worker.stop();
}

// A failed task does not stop the later ones; drain() re-throws the first
// error once, after all have run; submit() needs start().
TEST(PostProcessWorker, FailedTaskDoesNotStopLaterTasks) {
  dgf::PostProcessWorker worker;
  EXPECT_THROW(worker.submit({}, dgf::PostProcessConfig{}, {}),
               std::runtime_error);
  worker.start();
  int ran = 0;
  auto fail = [](std::vector<dgf::GenePrediction> &)
      -> std::vector<dgf::GenePrediction> {
    throw std::invalid_argument("first");
  };
  auto fail2 = [](std::vector<dgf::GenePrediction> &)
      -> std::vector<dgf::GenePrediction> { throw std::logic_error("second"); };
  auto pass = [](std::vector<dgf::GenePrediction> &p) { return p; };
  worker.submit({}, fail, {});
  worker.submit({}, fail2, {});
  worker.submit({}, pass,
                [&ran](std::vector<dgf::GenePrediction> &) { ++ran; });
  EXPECT_THROW(worker.drain(), std::invalid_argument);
  EXPECT_EQ(ran, 1);
  EXPECT_NO_THROW(worker.drain());
  worker.stop();
  EXPECT_THROW(worker.submit({}, pass, {}), std::runtime_error);
}

// ----------------------------------------------------------------------------
// finish_post_processing (InferencePipeline::set_pp_stream): post-processing
// runs of whole non-re-ranked contigs separately, then finishing the raw
// (re-ranked) contigs together, equals apply_post_processing on all rows.
// ----------------------------------------------------------------------------

TEST(FinishPostProcessing, StreamedPerContigEqualsWhole) {
  for (int cross = 0; cross < 2; ++cross) {
    std::mt19937 rng(1234 + cross);
    std::uniform_int_distribution<int> pos(0, 20000), len(60, 3000);
    std::uniform_real_distribution<float> sc(0.0f, 1.0f);
    dgf::PostProcessConfig cfg;
    cfg.wis_cross_strand = cross != 0;
    cfg.length_threshold_bins_gbm = {{300, 0.9f},
                                     {std::numeric_limits<int>::max(), 0.4f}};
    const int n_contigs = 40;
    std::vector<dgf::GenePrediction> all;
    std::vector<uint8_t> tail_contig(n_contigs);
    for (int c = 0; c < n_contigs; ++c) {
      tail_contig[c] = (c % 3 == 0) ? 1 : 0;
      const int n = c % 7 == 5 ? 0 : 50 + (c * 13) % 200;
      for (int k = 0; k < n; ++k) {
        dgf::GenePrediction p{};
        p.sequence_id = c;
        p.start = pos(rng);
        p.stop = p.start + len(rng);
        p.strand = (k & 1) ? 1 : -1;
        p.frame = static_cast<int8_t>(p.start % 3);
        p.score = sc(rng);
        p.raw_score = p.score;
        p.reranked = tail_contig[c];
        all.push_back(p);
      }
    }
    const auto expected = dgf::apply_post_processing(all, cfg);

    // streamed: runs of non-tail contigs post-processed separately (split at
    // arbitrary contig boundaries), tail rows raw
    std::vector<dgf::GenePrediction> rows;
    std::vector<uint8_t> raw;
    size_t i = 0;
    int run_no = 0;
    while (i < all.size()) {
      const int c = all[i].sequence_id;
      size_t j = i;
      if (tail_contig[c]) {
        while (j < all.size() && all[j].sequence_id == c)
          ++j;
        rows.insert(rows.end(), all.begin() + i, all.begin() + j);
        raw.insert(raw.end(), j - i, 1);
      } else {
        const int max_contigs = 1 + (run_no++ % 3);
        int nc = 0;
        while (j < all.size() && !tail_contig[all[j].sequence_id]) {
          if (j > i && all[j].sequence_id != all[j - 1].sequence_id &&
              ++nc >= max_contigs)
            break;
          ++j;
        }
        std::vector<dgf::GenePrediction> run(all.begin() + i, all.begin() + j);
        auto done = dgf::apply_post_processing(run, cfg);
        rows.insert(rows.end(), done.begin(), done.end());
        raw.insert(raw.end(), done.size(), 0);
      }
      i = j;
    }
    const auto got = dgf::finish_post_processing(std::move(rows), raw, cfg);
    ASSERT_EQ(got.size(), expected.size());
    for (size_t k = 0; k < got.size(); ++k) {
      EXPECT_EQ(got[k].sequence_id, expected[k].sequence_id);
      EXPECT_EQ(got[k].start, expected[k].start);
      EXPECT_EQ(got[k].stop, expected[k].stop);
      EXPECT_EQ(got[k].strand, expected[k].strand);
      EXPECT_EQ(got[k].score, expected[k].score);
    }
    // empty mask: everything already processed -> unchanged
    auto copy = expected;
    EXPECT_EQ(dgf::finish_post_processing(std::move(copy), {}, cfg).size(),
              expected.size());
  }
}
