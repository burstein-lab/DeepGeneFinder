// CandidateRows (per-stop argmax, 3'-open per-edge argmax, gate + remap) and
// PrefixWorker (src/candidate_rows.hpp), against brute-force references. CPU
// only.
#include "candidate_rows.hpp"

#include <algorithm>
#include <map>
#include <random>
#include <stdexcept>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>

using namespace dgf;

namespace {

struct Batch {
  ORFBatch orfs;
  std::vector<float> scores;
  std::vector<int32_t> seq_indices;
  std::vector<int64_t> offsets;
};

// 3 contigs, candidates contig-sorted, many sharing a biological stop, scores
// quantised so exact ties occur.
Batch random_batch(unsigned seed) {
  std::mt19937 rng(seed);
  Batch b;
  b.seq_indices = {7, 3, 9};
  b.offsets = {0, 10000, 25000};
  for (int c = 0; c < 3; ++c)
    for (int g = 0; g < 60; ++g) {
      const int8_t strand = (rng() % 2) ? 1 : -1;
      const int8_t frame = static_cast<int8_t>(rng() % 3);
      const int32_t bio = 3000 + 3 * static_cast<int32_t>(rng() % 900);
      const int n = 1 + static_cast<int>(rng() % 5);
      for (int k = 0; k < n; ++k) {
        const int32_t len = 90 + 3 * static_cast<int32_t>(rng() % 300);
        const int32_t lo = strand == 1 ? bio - len : bio;
        const int32_t hi = strand == 1 ? bio : bio + len;
        b.orfs.starts.push_back(static_cast<int32_t>(b.offsets[c]) + lo);
        b.orfs.stops.push_back(static_cast<int32_t>(b.offsets[c]) + hi);
        b.orfs.seq_ids.push_back(c);
        b.orfs.strands.push_back(strand);
        b.orfs.frames.push_back(frame);
        b.scores.push_back(static_cast<float>(rng() % 8) / 8.0f);
      }
    }
  return b;
}

} // namespace

TEST(CandidateRows, ArgmaxMatchesBruteForce) {
  for (unsigned seed : {1u, 2u, 3u}) {
    const Batch b = random_batch(seed);
    const float gate = 0.25f;
    const CandidateRows rows(b.orfs, b.scores.data(), b.seq_indices, b.offsets,
                             gate, false);
    std::vector<GenePrediction> got;
    rows.argmax_append(0, b.orfs.size(), got);
    // reference: per key, the max score, lowest index on ties; keys in order
    // of their first gated candidate
    using K = std::tuple<int32_t, int32_t, int8_t, int8_t>;
    std::map<K, size_t> best, first;
    for (size_t i = 0; i < b.orfs.size(); ++i) {
      if (!(b.scores[i] >= gate))
        continue;
      const int32_t c = b.orfs.seq_ids[i];
      const int64_t off = b.offsets[c];
      const int32_t bio = b.orfs.strands[i] == 1
                              ? static_cast<int32_t>(b.orfs.stops[i] - off)
                              : static_cast<int32_t>(b.orfs.starts[i] - off);
      const K k{b.seq_indices[c], bio, b.orfs.strands[i], b.orfs.frames[i]};
      if (!best.count(k)) {
        best[k] = i;
        first[k] = i;
      } else if (b.scores[i] > b.scores[best[k]]) {
        best[k] = i;
      }
    }
    std::vector<std::pair<size_t, size_t>> order; // (first, winner)
    for (const auto &kv : first)
      order.emplace_back(kv.second, best[kv.first]);
    std::sort(order.begin(), order.end());
    ASSERT_EQ(got.size(), order.size());
    for (size_t j = 0; j < got.size(); ++j) {
      const size_t w = order[j].second;
      const int32_t c = b.orfs.seq_ids[w];
      EXPECT_EQ(got[j].sequence_id, b.seq_indices[c]);
      EXPECT_EQ(got[j].start, b.orfs.starts[w] - b.offsets[c]);
      EXPECT_EQ(got[j].stop, b.orfs.stops[w] - b.offsets[c]);
      EXPECT_EQ(got[j].score, b.scores[w]);
      EXPECT_EQ(got[j].raw_score, b.scores[w]);
      EXPECT_EQ(got[j].open3_row, 0);
    }
    // chunked by contig == whole
    std::vector<GenePrediction> chunked;
    size_t lo = 0;
    for (size_t i = 1; i <= b.orfs.size(); ++i)
      if (i == b.orfs.size() || b.orfs.seq_ids[i] != b.orfs.seq_ids[i - 1]) {
        rows.argmax_append(lo, i, chunked);
        lo = i;
      }
    ASSERT_EQ(chunked.size(), got.size());
    for (size_t j = 0; j < got.size(); ++j)
      EXPECT_EQ(chunked[j].start, got[j].start);
  }
}

// The batch of random_batch in canonical order (seq, strand, stop, start), as
// process_batch leaves it, with each frame's biological stops spaced past the
// longest ORF (a frame's ORFs between two of its stop codons are contiguous).
Batch canonical_batch(unsigned seed) {
  std::mt19937 rng(seed);
  Batch b;
  b.seq_indices = {7, 3, 9};
  b.offsets = {0, 100000, 250000};
  struct Row {
    int32_t seq, strand_bit, stop, start;
    int8_t strand, frame;
    float score;
  };
  std::vector<Row> rows;
  for (int c = 0; c < 3; ++c)
    for (int strand : {-1, 1})
      for (int g = 0; g < 90; ++g) {
        const int8_t frame = static_cast<int8_t>(g % 3);
        // stop codons of a frame 1200+ bp apart; ORFs up to 990 bp
        const int32_t bio = 1500 + 1200 * (g / 3) +
                            3 * static_cast<int32_t>(rng() % 30) + frame;
        const int n = 1 + static_cast<int>(rng() % 6);
        for (int k = 0; k < n; ++k) {
          const int32_t len = 90 + 3 * static_cast<int32_t>(rng() % 300);
          const int32_t lo = strand == 1 ? bio - len : bio;
          const int32_t hi = strand == 1 ? bio : bio + len;
          const int32_t off = static_cast<int32_t>(b.offsets[c]);
          rows.push_back({c, strand == 1 ? 1 : 0, off + hi, off + lo,
                          static_cast<int8_t>(strand), frame,
                          static_cast<float>(rng() % 8) / 8.0f});
        }
      }
  std::stable_sort(rows.begin(), rows.end(), [](const Row &x, const Row &y) {
    return std::tie(x.seq, x.strand_bit, x.stop, x.start) <
           std::tie(y.seq, y.strand_bit, y.stop, y.start);
  });
  for (const Row &r : rows) {
    b.orfs.starts.push_back(r.start);
    b.orfs.stops.push_back(r.stop);
    b.orfs.seq_ids.push_back(r.seq);
    b.orfs.strands.push_back(r.strand);
    b.orfs.frames.push_back(r.frame);
    b.scores.push_back(r.score);
  }
  return b;
}

// The one-pass scan over the canonical order returns exactly the hash-map
// scan's winners (same order, same tie rule) on any sub-range, gated or not;
// on candidates out of canonical order it declines (and argmax_winners falls
// back to the hash-map scan).
TEST(CandidateRows, ArgmaxScanMatchesHash) {
  for (unsigned seed : {1u, 2u, 3u, 4u, 5u}) {
    Batch b = canonical_batch(seed);
    const bool canonical = seed < 4u;
    if (!canonical) { // candidates in any order (keys interleave)
      std::vector<size_t> perm(b.orfs.size());
      for (size_t i = 0; i < perm.size(); ++i)
        perm[i] = i;
      std::shuffle(perm.begin(), perm.end(), std::mt19937(seed));
      Batch s = b;
      for (size_t i = 0; i < perm.size(); ++i) {
        s.orfs.starts[i] = b.orfs.starts[perm[i]];
        s.orfs.stops[i] = b.orfs.stops[perm[i]];
        s.orfs.seq_ids[i] = b.orfs.seq_ids[perm[i]];
        s.orfs.strands[i] = b.orfs.strands[perm[i]];
        s.orfs.frames[i] = b.orfs.frames[perm[i]];
        s.scores[i] = b.scores[perm[i]];
      }
      b = s;
    }
    const size_t n = b.orfs.size();
    for (const auto &gs :
         {std::make_pair(0.25f, false), std::make_pair(0.0f, false),
          std::make_pair(0.9f, true)}) {
      const CandidateRows rows(b.orfs, b.scores.data(), b.seq_indices,
                               b.offsets, gs.first, gs.second);
      for (const auto &r :
           {std::make_pair(size_t(0), n), std::make_pair(n / 3, n - n / 5),
            std::make_pair(n / 2, n / 2)}) {
        std::vector<size_t> want{12345}, scan{12345}, got{12345};
        rows.argmax_winners_hash(r.first, r.second, want);
        const bool ok = rows.argmax_winners_scan(r.first, r.second, scan);
        rows.argmax_winners(r.first, r.second, got);
        EXPECT_EQ(got, want)
            << "seed " << seed << " range " << r.first << ".." << r.second;
        if (canonical || r.first == r.second) {
          EXPECT_TRUE(ok) << "seed " << seed;
          EXPECT_EQ(scan, want) << "seed " << seed;
        } else {
          EXPECT_FALSE(ok) << "seed " << seed;
          EXPECT_EQ(scan, std::vector<size_t>{12345}); // left as it was
        }
      }
    }
  }
}

TEST(CandidateRows, Open3BestPerEdgeFirstOnTies) {
  ORFBatch o;
  std::vector<float> sc;
  // contig 0, + strand, edge (stop) 300: three starts; contig 0, - strand,
  // edge (start) 0: two starts tied
  auto add = [&](int32_t s, int32_t e, int8_t st, float v) {
    o.starts.push_back(s);
    o.stops.push_back(e);
    o.seq_ids.push_back(0);
    o.strands.push_back(st);
    o.frames.push_back(0);
    sc.push_back(v);
  };
  add(10, 300, 1, 0.2f);
  add(40, 300, 1, 0.7f);
  add(70, 300, 1, 0.7f);
  add(0, 150, -1, 0.5f);
  add(0, 120, -1, 0.5f);
  const std::vector<int32_t> idx{4};
  const std::vector<int64_t> off{0};
  const CandidateRows rows(o, sc.data(), idx, off, 0.9f, false);
  std::vector<GenePrediction> out;
  rows.open3_append(0, o.size(), out);
  ASSERT_EQ(out.size(), 2u);
  EXPECT_EQ(out[0].start, 40); // max; first of the tied maxima
  EXPECT_EQ(out[1].stop, 150); // tie: the first candidate
  EXPECT_EQ(out[0].open3_row, 1);
  EXPECT_EQ(out[0].sequence_id, 4);
  // the score gate does not apply to 3'-open rows
  EXPECT_FLOAT_EQ(out[0].score, 0.7f);
}

TEST(PrefixWorker, StepsCoverPrefixesInOrder) {
  std::vector<std::pair<size_t, size_t>> seen;
  bool set_up = false;
  {
    PrefixWorker w([&] { set_up = true; },
                   [&](size_t lo, size_t hi) { seen.emplace_back(lo, hi); });
    for (size_t f : {2u, 2u, 5u, 3u, 9u})
      w.advance(f);
    w.finish(12);
  }
  EXPECT_TRUE(set_up);
  ASSERT_FALSE(seen.empty());
  EXPECT_EQ(seen.front().first, 0u);
  EXPECT_EQ(seen.back().second, 12u);
  for (size_t k = 1; k < seen.size(); ++k)
    EXPECT_EQ(seen[k].first, seen[k - 1].second);
}

TEST(PrefixWorker, ErrorsRethrowOnFinishAbortDoesNot) {
  {
    PrefixWorker w([] {},
                   [](size_t, size_t) { throw std::runtime_error("boom"); });
    w.advance(1);
    EXPECT_THROW(w.finish(3), std::runtime_error);
  }
  {
    size_t covered = 0;
    PrefixWorker w([] {}, [&](size_t, size_t hi) { covered = hi; });
    w.advance(4);
    w.abort(); // scoring failed: the handed-over prefix still runs
    EXPECT_EQ(covered, 4u);
  }
  {
    PrefixWorker w([] { throw std::runtime_error("setup"); },
                   [](size_t, size_t) {});
    EXPECT_THROW(w.finish(2), std::runtime_error);
  }
}

// plan_stream: per-contig ranges of both candidate parts, the re-ranked
// contigs, and the refusal of unsorted / out-of-range candidates;
// for_each_run splits a prefix into tail contigs and runs of the others.
TEST(StreamPlan, RangesTailAndRuns) {
  ORFBatch o;
  // complete: contigs 0,0,2,3 ; 3'-open: contigs 1,3
  for (int32_t sid : {0, 0, 2, 3, 1, 3}) {
    o.starts.push_back(0);
    o.stops.push_back(90);
    o.seq_ids.push_back(sid);
    o.strands.push_back(1);
    o.frames.push_back(0);
  }
  StreamPlan p;
  ASSERT_TRUE(plan_stream(
      o, 5, 4, [](size_t l) { return l == 1 || l == 3; }, p));
  EXPECT_EQ(p.cb, (std::vector<size_t>{0, 2, 2, 3, 4, 4}));
  EXPECT_EQ(p.ob, (std::vector<size_t>{4, 4, 5, 5, 6, 6}));
  EXPECT_EQ(p.tail, (std::vector<uint8_t>{0, 1, 0, 1, 0}));
  std::vector<std::pair<long, long>> ev; // (l, -1) tail, (l, r) run
  p.for_each_run(
      0, 5,
      [&](size_t l) {
        ev.push_back({long(l), -1});
      },
      [&](size_t l, size_t r) {
        ev.push_back({long(l), long(r)});
      });
  EXPECT_EQ(ev, (std::vector<std::pair<long, long>>{
                    {0, 1}, {1, -1}, {2, 3}, {3, -1}, {4, 5}}));
  // no 3'-open part (the stream without --partial-genes): empty ranges at n
  ORFBatch c = o;
  for (auto *v : {&c.starts, &c.stops, &c.seq_ids})
    v->resize(4);
  c.strands.resize(4);
  c.frames.resize(4);
  ASSERT_TRUE(plan_stream(
      c, 5, 4, [](size_t) { return false; }, p));
  EXPECT_EQ(p.ob, (std::vector<size_t>(6, 4)));
  // the 3'-open part restarts the contig order, the complete part may not
  EXPECT_FALSE(plan_stream(
      o, 5, 6, [](size_t) { return false; }, p));
  // a contig out of order within a part, or out of range: refused
  o.seq_ids[1] = 2;
  o.seq_ids[2] = 0;
  EXPECT_FALSE(plan_stream(
      o, 5, 4, [](size_t) { return false; }, p));
  o.seq_ids[2] = 2;
  EXPECT_TRUE(plan_stream(
      o, 5, 4, [](size_t) { return false; }, p));
  EXPECT_FALSE(plan_stream(
      o, 3, 4, [](size_t) { return false; }, p));
}

// plan_stream on a metagenome-sized batch (the parallel check + per-contig
// binary searches) equals a counting pass over the candidates.
TEST(StreamPlan, LargeBatchMatchesCounting) {
  std::mt19937 rng(11);
  const size_t n_seq = 3000, nc = 200000, no = 20000;
  ORFBatch o;
  auto add_sorted = [&](size_t n) {
    std::vector<int32_t> ids(n);
    for (auto &x : ids) // some contigs get none
      x = static_cast<int32_t>(rng() % n_seq);
    std::sort(ids.begin(), ids.end());
    for (int32_t sid : ids) {
      o.starts.push_back(0);
      o.stops.push_back(90);
      o.seq_ids.push_back(sid);
      o.strands.push_back(1);
      o.frames.push_back(0);
    }
  };
  add_sorted(nc);
  add_sorted(no);
  std::vector<size_t> cb(n_seq + 1, 0), ob(n_seq + 1, 0);
  for (size_t i = 0; i < nc + no; ++i)
    (i < nc ? cb : ob)[o.seq_ids[i] + 1]++;
  for (size_t l = 0; l < n_seq; ++l) {
    cb[l + 1] += cb[l];
    ob[l + 1] += ob[l];
  }
  for (auto &x : ob)
    x += nc;
  StreamPlan p;
  ASSERT_TRUE(plan_stream(
      o, n_seq, nc, [](size_t l) { return l % 7 == 0; }, p));
  EXPECT_EQ(p.cb, cb);
  EXPECT_EQ(p.ob, ob);
  o.seq_ids[nc / 2] = static_cast<int32_t>(n_seq); // out of range
  EXPECT_FALSE(plan_stream(
      o, n_seq, nc, [](size_t) { return false; }, p));
}

// contig_chunks + for_each_chunk (the streamed workers' parallel argmax):
// chunk rows concatenated in order equal one serial pass, for any chunking.
TEST(StreamPlan, ContigChunksReproduceSerialRows) {
  std::mt19937 rng(77);
  Batch b;
  const int nc = 40;
  int64_t off = 0;
  for (int c = 0; c < nc; ++c) {
    b.seq_indices.push_back(1000 - c);
    b.offsets.push_back(off);
    const int32_t L = 3000 + static_cast<int32_t>(rng() % 20000);
    // complete candidates, canonical order: strand bit, stop, start
    for (int8_t strand : {int8_t(-1), int8_t(1)})
      for (int32_t bio = 300 + static_cast<int32_t>(rng() % 3); bio < L - 300;
           bio += 3 * (1 + static_cast<int32_t>(rng() % 40))) {
        const int n = 1 + static_cast<int>(rng() % 3);
        std::vector<int32_t> lens;
        for (int k = 0; k < n; ++k)
          lens.push_back(90 + 3 * static_cast<int32_t>(rng() % 60));
        std::sort(lens.begin(), lens.end(), [&](int32_t x, int32_t y) {
          return strand == 1 ? x > y : x < y;
        });
        for (int32_t len : lens) {
          const int32_t lo = strand == 1 ? bio - len : bio;
          const int32_t hi = strand == 1 ? bio : bio + len;
          if (lo < 0 || hi > L)
            continue;
          b.orfs.starts.push_back(static_cast<int32_t>(off) + lo);
          b.orfs.stops.push_back(static_cast<int32_t>(off) + hi);
          b.orfs.seq_ids.push_back(c);
          b.orfs.strands.push_back(strand);
          b.orfs.frames.push_back(
              static_cast<int8_t>((strand == 1 ? hi : lo) % 3));
          b.scores.push_back(static_cast<float>(rng() % 8) / 8.0f);
        }
      }
    off += L;
  }
  b.offsets.push_back(off);
  // (re-sort into the canonical order: seq, strand bit, stop, start)
  std::vector<size_t> ord(b.orfs.size());
  for (size_t i = 0; i < ord.size(); ++i)
    ord[i] = i;
  std::stable_sort(ord.begin(), ord.end(), [&](size_t x, size_t y) {
    return std::make_tuple(b.orfs.seq_ids[x], b.orfs.strands[x] > 0,
                           b.orfs.stops[x], b.orfs.starts[x]) <
           std::make_tuple(b.orfs.seq_ids[y], b.orfs.strands[y] > 0,
                           b.orfs.stops[y], b.orfs.starts[y]);
  });
  Batch s = b;
  for (size_t i = 0; i < ord.size(); ++i) {
    s.orfs.starts[i] = b.orfs.starts[ord[i]];
    s.orfs.stops[i] = b.orfs.stops[ord[i]];
    s.orfs.seq_ids[i] = b.orfs.seq_ids[ord[i]];
    s.orfs.strands[i] = b.orfs.strands[ord[i]];
    s.orfs.frames[i] = b.orfs.frames[ord[i]];
    s.scores[i] = b.scores[ord[i]];
  }
  const size_t n = s.orfs.size();
  StreamPlan plan;
  ASSERT_TRUE(plan_stream(
      s.orfs, nc, n, [](size_t) { return false; }, plan));
  const CandidateRows rows(s.orfs, s.scores.data(), s.seq_indices, s.offsets,
                           0.25f, false);
  auto key = [](const GenePrediction &p) {
    return std::make_tuple(p.sequence_id, p.start, p.stop, p.strand, p.frame,
                           p.score);
  };
  for (const auto &lr : {std::make_pair(size_t(0), size_t(nc)),
                         std::make_pair(size_t(3), size_t(31))}) {
    const size_t l = lr.first, r = lr.second;
    std::vector<GenePrediction> want;
    rows.argmax_append(plan.cb[l], plan.cb[r], want);
    for (size_t parts : {size_t(1), size_t(3), size_t(8), size_t(64)}) {
      const std::vector<size_t> cut = contig_chunks(plan.cb, l, r, parts, 1);
      ASSERT_GE(cut.size(), 2u);
      EXPECT_EQ(cut.front(), l);
      EXPECT_EQ(cut.back(), r);
      EXPECT_LE(cut.size() - 1, parts);
      for (size_t k = 1; k < cut.size(); ++k)
        EXPECT_LT(cut[k - 1], cut[k]);
      std::vector<std::vector<GenePrediction>> part(cut.size() - 1);
      for_each_chunk(cut, 4, [&](size_t k, size_t a, size_t c) {
        rows.argmax_append(plan.cb[a], plan.cb[c], part[k]);
      });
      std::vector<GenePrediction> got;
      for (const auto &v : part)
        got.insert(got.end(), v.begin(), v.end());
      ASSERT_EQ(got.size(), want.size()) << "parts " << parts;
      for (size_t i = 0; i < got.size(); ++i)
        EXPECT_EQ(key(got[i]), key(want[i]))
            << "parts " << parts << " row " << i;
    }
  }
  // below min_rows: one chunk
  EXPECT_EQ(contig_chunks(plan.cb, 0, nc, 8, n + 1).size(), 2u);
  // an exception in a chunk is rethrown after the team joined
  const std::vector<size_t> cut = contig_chunks(plan.cb, 0, nc, 8, 1);
  EXPECT_THROW(for_each_chunk(cut, 4,
                              [&](size_t k, size_t, size_t) {
                                if (k == 2)
                                  throw std::runtime_error("chunk");
                              }),
               std::runtime_error);
}
