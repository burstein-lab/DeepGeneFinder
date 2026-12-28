// Unit tests for the C++ codon-table classifier.
//
// We build set-B-style ORFs by hand (forward and reverse strand) and
// drive ``classify_from_set_b_orfs``. The decision rule mirrors the
// Python implementation in ``gene_finder.codon_table.classifier``;
// parity is checked indirectly via cross-language equivalence tests.

#include "codon_scan_core.hpp"
#include "dgf/codon_classifier.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using dgf::ClassifierResult;
using dgf::OrfSpan;
using dgf::StopSetStats;

std::string revcomp(const std::string &s) {
  std::string out;
  out.resize(s.size());
  for (std::size_t i = 0; i < s.size(); ++i) {
    char c = s[s.size() - 1 - i];
    switch (c) {
    case 'A':
      out[i] = 'T';
      break;
    case 'T':
      out[i] = 'A';
      break;
    case 'C':
      out[i] = 'G';
      break;
    case 'G':
      out[i] = 'C';
      break;
    default:
      out[i] = 'N';
      break;
    }
  }
  return out;
}

// Build a synthetic set-B ORF: ATG + (n_codons-2 sense codons) + stop.
// ``sense_pool`` is the set of allowed sense codons (no TAA/TAG; TGA may
// or may not be present). ``sense_weights`` is parallel to ``sense_pool``
// - used to weight TGA at biologically-realistic frequencies (matches the
// Python synth in tests/codon_table/synth.py).
std::string make_orf(std::mt19937 &rng,
                     const std::vector<std::string> &sense_pool,
                     const std::vector<double> &sense_weights,
                     const std::vector<std::string> &stops, int n_codons) {
  std::discrete_distribution<std::size_t> sense_pick(sense_weights.begin(),
                                                     sense_weights.end());
  std::uniform_int_distribution<std::size_t> stop_pick(0, stops.size() - 1);
  std::string s;
  s.reserve(static_cast<std::size_t>(n_codons * 3));
  s += "ATG";
  for (int i = 1; i + 1 < n_codons; ++i)
    s += sense_pool[sense_pick(rng)];
  s += stops[stop_pick(rng)];
  return s;
}

std::vector<std::string> kSenseT11() {
  // Every 3-nt codon except {TAA, TAG, TGA}.
  std::vector<std::string> out;
  const std::string bases = "ACGT";
  for (char a : bases)
    for (char b : bases)
      for (char c : bases) {
        std::string codon = {a, b, c};
        if (codon == "TAA" || codon == "TAG" || codon == "TGA")
          continue;
        out.push_back(codon);
      }
  return out;
}

std::vector<std::string> kSenseT4() {
  // Every codon except {TAA, TAG} - TGA is sense (Trp).
  std::vector<std::string> out;
  const std::string bases = "ACGT";
  for (char a : bases)
    for (char b : bases)
      for (char c : bases) {
        std::string codon = {a, b, c};
        if (codon == "TAA" || codon == "TAG")
          continue;
        out.push_back(codon);
      }
  return out;
}

// Embed ORFs (as set-B set-of-stops {TAA,TAG} terminations) into a
// concatenated genome with intergenic padding, return forward-strand
// coordinates suitable for ``classify_from_set_b_orfs``.
struct SyntheticGenome {
  std::vector<std::string> sequences;
  std::vector<OrfSpan> set_b_orfs;
};

SyntheticGenome make_genome(int table_id, int n_orfs, std::uint32_t seed) {
  std::mt19937 rng(seed);
  const auto sense_pool = (table_id == 11) ? kSenseT11() : kSenseT4();
  // T4 sense pool includes TGA (Trp). Real Mollicutes use TGA-Trp sparsely
  // (~0.6 % of codons) - uniform sampling over 62 codons would put TGA at
  // 1.6 %, much higher than any sequenced Mycoplasma. Weight TGA at 0.5x
  // the others (~0.8 % freq) to match tests/codon_table/synth.py.
  // Every other sense codon carries a fixed log-normal codon-usage bias (as
  // in synth.py): real genes have skewed codon usage, and the TGA
  // read-through test recognises a gene's frame by it.
  std::mt19937 bias_rng(20261004u);
  std::lognormal_distribution<double> bias(0.0, 0.7);
  std::vector<double> sense_weights(sense_pool.size(), 1.0);
  double mean_bias = 0.0;
  for (std::size_t i = 0; i < sense_pool.size(); ++i) {
    sense_weights[i] = bias(bias_rng);
    mean_bias += sense_weights[i];
  }
  mean_bias /= static_cast<double>(sense_pool.size());
  if (table_id == 4) {
    for (std::size_t i = 0; i < sense_pool.size(); ++i)
      if (sense_pool[i] == "TGA")
        sense_weights[i] = 0.5 * mean_bias;
  }
  const std::vector<std::string> set_b_stops{"TAA", "TAG"};
  std::uniform_int_distribution<int> codons_dist(280, 360);
  std::uniform_int_distribution<int> intergenic_dist(60, 120);

  std::string seq;
  std::vector<OrfSpan> set_b_orfs;
  // Lead pad
  for (int i = 0; i < intergenic_dist(rng); ++i)
    seq.push_back("ACGT"[rng() & 3]);
  for (int k = 0; k < n_orfs; ++k) {
    const int n_codons = codons_dist(rng);
    std::string orf =
        make_orf(rng, sense_pool, sense_weights, set_b_stops, n_codons);
    OrfSpan span;
    span.seq_idx = 0;
    span.start = static_cast<int>(seq.size());
    span.stop = span.start + static_cast<int>(orf.size());
    span.strand = (k % 2 == 0) ? 1 : -1;
    if (span.strand == -1) {
      seq += revcomp(orf);
    } else {
      seq += orf;
    }
    set_b_orfs.push_back(span);
    for (int i = 0; i < intergenic_dist(rng); ++i)
      seq.push_back("ACGT"[rng() & 3]);
  }
  SyntheticGenome g;
  g.sequences.push_back(std::move(seq));
  g.set_b_orfs = std::move(set_b_orfs);
  return g;
}

auto span_key(const OrfSpan &o) {
  return std::make_tuple(o.seq_idx, o.strand, o.start, o.stop);
}

auto stats_key(const StopSetStats &x) {
  const auto &t = x.terminal_stop_counts;
  return std::make_tuple(x.n_orfs, x.n_long, x.sum_codons, x.long_total_codons,
                         x.max_codons, x.in_frame_tga_count_in_long, t[0], t[1],
                         t[2]);
}

// The GPU long set-B ORF collector returns the CPU's span set (in any order).
// False, with nothing compared, without a CUDA device.
bool expect_same_spans(const std::vector<std::string> &seqs,
                       std::int64_t stride, std::size_t *n_spans = nullptr) {
  std::vector<OrfSpan> gpu;
  if (!dgf::collect_long_set_b_orfs_gpu(seqs, 300, stride, gpu))
    return false;
  auto cpu = dgf::collect_long_set_b_orfs_cpu(seqs, 300, stride);
  auto lt = [](const OrfSpan &a, const OrfSpan &b) {
    return span_key(a) < span_key(b);
  };
  std::sort(cpu.begin(), cpu.end(), lt);
  std::sort(gpu.begin(), gpu.end(), lt);
  if (n_spans)
    *n_spans = cpu.size();
  EXPECT_EQ(cpu.size(), gpu.size());
  for (std::size_t i = 0; i < std::min(cpu.size(), gpu.size()); ++i)
    EXPECT_EQ(span_key(cpu[i]), span_key(gpu[i]));
  return true;
}

// Both stop-set statistics of the GPU scan equal the CPU scan's.
void expect_same_stats(const ClassifierResult &c, const ClassifierResult &gp) {
  EXPECT_EQ(stats_key(c.t11_stats), stats_key(gp.t11_stats));
  EXPECT_EQ(stats_key(c.t4_25_stats), stats_key(gp.t4_25_stats));
}

} // namespace

TEST(CodonClassifier, Table11Synthetic) {
  auto g = make_genome(/*table_id=*/11, /*n_orfs=*/200, /*seed=*/1);
  std::vector<OrfSpan> set_a;
  ClassifierResult r =
      dgf::classify_from_set_b_orfs(g.sequences, g.set_b_orfs, set_a);
  EXPECT_EQ(r.best_table, 11) << "long_ratio=" << r.long_ratio;
  EXPECT_GT(r.long_ratio, 0.50);
  // No TGA shattering when scanning T11 ORFs with set-A -> sub-spans
  // recover a 1:1 mapping to the input ORFs.
  EXPECT_EQ(g.set_b_orfs.size(), set_a.size());
}

TEST(CodonClassifier, Table4Synthetic) {
  auto g = make_genome(/*table_id=*/4, /*n_orfs=*/200, /*seed=*/2);
  std::vector<OrfSpan> set_a;
  ClassifierResult r =
      dgf::classify_from_set_b_orfs(g.sequences, g.set_b_orfs, set_a);
  EXPECT_EQ(r.best_table, 4)
      << "long_ratio=" << r.long_ratio << " tga_rate=" << r.in_frame_tga_rate;
  EXPECT_LT(r.long_ratio, 0.40);
  EXPECT_LT(r.in_frame_tga_rate, 0.04);
}

TEST(CodonClassifier, Table4SyntheticReadthroughConfirms) {
  // The rule picks 4 and the TGA read-through test confirms it: internal TGAs
  // sit inside genes, so both flanks read in the ORF's own frame.
  auto g = make_genome(/*table_id=*/4, /*n_orfs=*/200, /*seed=*/2);
  ClassifierResult r =
      dgf::classify_scan(g.sequences, dgf::ClassifyBackend::CPU);
  EXPECT_EQ(r.rule_table, 4);
  EXPECT_TRUE(r.readthrough);
  EXPECT_EQ(r.best_table, 4) << "sites=" << r.readthrough_sites
                             << " continued=" << r.readthrough_continued;
  EXPECT_GT(r.readthrough_llr, dgf::kReadthroughMinLlr);
}

TEST(CodonClassifier, ReadthroughGpuMatchesCpu) {
  // GPU (scan kernel with span output) and CPU backends must agree
  // bit-for-bit, including the read-through evidence. Without a GPU,
  // classify_scan falls back to CPU and the check passes trivially.
  for (int table : {4, 11}) {
    auto g = make_genome(table, /*n_orfs=*/300, /*seed=*/7);
    ClassifierResult c =
        dgf::classify_scan(g.sequences, dgf::ClassifyBackend::CPU);
    ClassifierResult gpu =
        dgf::classify_scan(g.sequences, dgf::ClassifyBackend::GPU);
    EXPECT_EQ(c.best_table, gpu.best_table);
    EXPECT_EQ(c.rule_table, gpu.rule_table);
    EXPECT_EQ(c.readthrough, gpu.readthrough);
    EXPECT_EQ(c.readthrough_sites, gpu.readthrough_sites);
    EXPECT_EQ(c.readthrough_continued, gpu.readthrough_continued);
    EXPECT_EQ(c.readthrough_llr, gpu.readthrough_llr);
    EXPECT_EQ(c.t4_25_stats.n_long, gpu.t4_25_stats.n_long);
  }
}

TEST(CodonClassifier, GpuUploadOfManyContigsMatchesCpu) {
  // The GPU backend packs small contigs into staged uploads and copies large
  // ones (>= 16 MB) directly: many small / empty contigs around one 17 MB
  // contig must give the CPU backend's statistics and long-ORF spans exactly.
  std::mt19937 rng(17);
  auto g = make_genome(4, /*n_orfs=*/40, /*seed=*/5);
  std::vector<std::string> seqs;
  std::uniform_int_distribution<int> len(0, 3000);
  const char *acgt = "ACGTN";
  for (int i = 0; i < 4000; ++i) {
    if (i == 1500)
      seqs.insert(seqs.end(), g.sequences.begin(), g.sequences.end());
    if (i == 2000) {
      std::string big(17u << 20, 'A');
      for (auto &ch : big)
        ch = acgt[rng() % 4];
      seqs.push_back(std::move(big));
    }
    std::string s(static_cast<std::size_t>(len(rng)), 'A');
    for (auto &ch : s)
      ch = acgt[rng() % 5];
    seqs.push_back(std::move(s));
  }
  if (!expect_same_spans(seqs, 1))
    GTEST_SKIP() << "no CUDA device";
  const auto c = dgf::classify_scan(seqs, dgf::ClassifyBackend::CPU);
  const auto gp = dgf::classify_scan(seqs, dgf::ClassifyBackend::GPU);
  expect_same_stats(c, gp);
  EXPECT_EQ(c.best_table, gp.best_table);
  EXPECT_EQ(c.readthrough_sites, gp.readthrough_sites);
  EXPECT_EQ(c.readthrough_continued, gp.readthrough_continued);
  EXPECT_GT(c.t4_25_stats.n_long, 0);
}

TEST(CodonClassifier, LongOrfCollectorGpuMatchesCpu) {
  // Same span set from both collectors, at stride 1 and with hash sampling.
  auto g = make_genome(4, /*n_orfs=*/300, /*seed=*/11);
  for (std::int64_t stride : {1, 4}) {
    std::size_t n = 0;
    if (!expect_same_spans(g.sequences, stride, &n))
      GTEST_SKIP() << "no CUDA device";
    if (stride == 1) {
      EXPECT_GT(n, 200u);
    }
  }
}

TEST(CodonClassifier, ReadthroughTestKnownCases) {
  // TGAs inside one biased-usage gene continue; a TGA that ends a gene and
  // runs on into uniform random codons does not.
  std::mt19937 rng(5);
  const auto pool = kSenseT11(); // no TGA: we place TGAs explicitly
  std::mt19937 bias_rng(20261004u);
  std::lognormal_distribution<double> bias(0.0, 0.7);
  std::vector<double> w(pool.size());
  for (auto &x : w)
    x = bias(bias_rng);
  std::discrete_distribution<std::size_t> gene_codon(w.begin(), w.end());
  std::uniform_int_distribution<std::size_t> any_codon(0, pool.size() - 1);
  std::vector<std::string> sense, runon;
  for (int k = 0; k < 60; ++k) {
    std::string a = "ATG", b = "ATG";
    for (int i = 0; i < 400; ++i) {
      a += (i % 100 == 50) ? std::string("TGA") : pool[gene_codon(rng)];
      b += (i == 250)  ? std::string("TGA")
           : (i < 250) ? pool[gene_codon(rng)]
                       : pool[any_codon(rng)];
    }
    sense.push_back(a + "TAA");
    runon.push_back(b + "TAG");
  }
  const auto s = dgf::readthrough_test(sense);
  const auto r = dgf::readthrough_test(runon);
  EXPECT_EQ(s.first, 240);
  EXPECT_EQ(r.first, 60);
  EXPECT_GT(s.second, 200);
  EXPECT_LT(r.second, 15);
  EXPECT_GT(dgf::readthrough_llr(s.first, s.second), dgf::kReadthroughMinLlr);
  EXPECT_LT(dgf::readthrough_llr(r.first, r.second), dgf::kReadthroughMinLlr);
}

TEST(CodonClassifier, ReadthroughInconclusiveZone) {
  // Two internal TGAs per gene can never reach ln(1000); a positive LLR is
  // inconclusive (Python test_inconclusive_evidence_keeps_a_rule_resting_on_
  // two_long_orfs). Two long ORFs: the rule's 4 stands; the same evidence on a
  // single long ORF calls 11.
  const auto pool = kSenseT11();
  std::mt19937 bias_rng(20261004u);
  std::lognormal_distribution<double> bias(0.0, 0.7);
  std::vector<double> w(pool.size());
  for (auto &x : w)
    x = bias(bias_rng);
  const char *acgt = "ACGT";
  for (int n_genes : {2, 1}) {
    std::mt19937 rng(3);
    std::discrete_distribution<std::size_t> gene_codon(w.begin(), w.end());
    auto spacer = [&] {
      std::string sp;
      for (int i = 0; i < 60; ++i)
        sp += acgt[rng() & 3];
      return sp;
    };
    std::string g = spacer();
    for (int k = 0; k < n_genes; ++k) {
      g += "ATG";
      for (int i = 0; i < 400; ++i)
        g +=
            (i == 130 || i == 260) ? std::string("TGA") : pool[gene_codon(rng)];
      g += "TAA" + spacer();
    }
    const auto r = dgf::classify_scan({g}, dgf::ClassifyBackend::CPU);
    ASSERT_EQ(r.rule_table, 4);
    ASSERT_EQ(r.n_long_t4_25_set, n_genes);
    ASSERT_TRUE(r.readthrough);
    EXPECT_GT(r.readthrough_llr, dgf::kReadthroughStopLlr);
    EXPECT_LT(r.readthrough_llr, dgf::kReadthroughMinLlr);
    const int want = n_genes >= dgf::kReadthroughMinRuleLongOrfs ? 4 : 11;
    EXPECT_EQ(r.best_table, want) << "sites=" << r.readthrough_sites
                                  << " continued=" << r.readthrough_continued;
    EXPECT_EQ(r.confidence,
              dgf::readthrough_confidence(r.readthrough_llr, want != 11));
  }
}

TEST(CodonClassifier, ReadthroughConfidence) {
  // sigmoid of the LLR toward the called table; 0.5 at LLR 0; no overflow.
  EXPECT_EQ(dgf::readthrough_confidence(0.0, true), 0.5);
  EXPECT_EQ(dgf::readthrough_confidence(0.0, false), 0.5);
  EXPECT_NEAR(dgf::readthrough_confidence(dgf::kReadthroughMinLlr, true),
              1000.0 / 1001.0, 1e-12);
  EXPECT_NEAR(dgf::readthrough_confidence(dgf::kReadthroughStopLlr, false),
              5.0 / 6.0, 1e-12);
  double prev = -1.0;
  for (double x : {-1e5, -50.0, -3.0, -0.5, 0.5, 3.0, 50.0, 1e5}) {
    const double y = dgf::readthrough_confidence(x, true);
    EXPECT_GE(y, prev);
    EXPECT_GE(y, 0.0);
    EXPECT_LE(y, 1.0);
    EXPECT_EQ(dgf::readthrough_confidence(-x, false), y);
    prev = y;
  }
}

TEST(CodonClassifier, ReadthroughHashAndStride) {
  // Pinned values shared with tests/codon_table (Python _orf_hash).
  EXPECT_EQ(dgf::readthrough_orf_hash(0, 0, 1), 0xE220A8397B1DCDAFull);
  EXPECT_EQ(dgf::readthrough_stride(0), 1);
  EXPECT_EQ(dgf::readthrough_stride(dgf::kReadthroughMaxOrfs), 1);
  EXPECT_EQ(dgf::readthrough_stride(dgf::kReadthroughMaxOrfs + 1), 2);
  EXPECT_EQ(dgf::readthrough_stride(5 * dgf::kReadthroughMaxOrfs), 8);
}

TEST(CodonClassifier, SetASubSpansForwardStrand) {
  // Manually build one forward-strand set-B ORF with one internal TGA.
  // Layout: ATG <sense> TGA <atg-resync> <sense> TAA
  // Codon offsets in the ORF: 0=ATG, 3=AAA, 6=TGA, 9=ATG, 12=AAA, 15=TAA.
  std::string orf = "ATGAAATGAATGAAATAA";
  ASSERT_EQ(orf.size() % 3, 0u);
  std::string seq = std::string("CC") + orf + std::string("CC");
  std::vector<std::string> sequences{seq};
  OrfSpan span{};
  span.seq_idx = 0;
  span.start = 2;
  span.stop = 2 + static_cast<int>(orf.size());
  span.strand = 1;
  std::vector<OrfSpan> orfs{span};

  std::vector<OrfSpan> set_a;
  dgf::classify_from_set_b_orfs(sequences, orfs, set_a, /*long_threshold=*/1);

  ASSERT_EQ(set_a.size(), 2u);
  EXPECT_EQ(set_a[0].seq_idx, 0);
  EXPECT_EQ(set_a[0].start, 2);
  EXPECT_EQ(set_a[0].stop, 2 + 9); // ATG-AAA-TGA closes first sub-ORF
  EXPECT_EQ(set_a[0].strand, 1);
  EXPECT_EQ(set_a[1].start, 2 + 9);
  EXPECT_EQ(set_a[1].stop, 2 + 18);
  EXPECT_EQ(set_a[1].strand, 1);
}

TEST(CodonClassifier, SetASubSpansReverseStrand) {
  // Same ORF embedded on the reverse strand. The forward-strand bytes
  // are the reverse complement of the ORF; sub-span coords still live
  // on the forward strand and should map symmetrically.
  std::string orf = "ATGAAATGAATGAAATAA";
  std::string fwd = revcomp(orf);
  std::string seq = std::string("CC") + fwd + std::string("CC");
  std::vector<std::string> sequences{seq};
  OrfSpan span{};
  span.seq_idx = 0;
  span.start = 2;
  span.stop = 2 + static_cast<int>(fwd.size());
  span.strand = -1;
  std::vector<OrfSpan> orfs{span};

  std::vector<OrfSpan> set_a;
  dgf::classify_from_set_b_orfs(sequences, orfs, set_a, /*long_threshold=*/1);

  ASSERT_EQ(set_a.size(), 2u);
  // Reverse mapping: forward-strand spans for the two set-A sub-ORFs.
  // Sub-orfs in oriented coords: [0, 9) and [9, 18). Forward span has
  // L=18 and start=2, so:
  //   sub0_forward = [2 + (18 - 9), 2 + (18 - 0)) = [11, 20)
  //   sub1_forward = [2 + (18 - 18), 2 + (18 - 9)) = [2, 11)
  EXPECT_EQ(set_a[0].start, 11);
  EXPECT_EQ(set_a[0].stop, 20);
  EXPECT_EQ(set_a[0].strand, -1);
  EXPECT_EQ(set_a[1].start, 2);
  EXPECT_EQ(set_a[1].stop, 11);
  EXPECT_EQ(set_a[1].strand, -1);
}

TEST(CodonClassifier, GpuCaseFoldAndStagingMatchCpu) {
  // The GPU scan folds lower case on the device (the CPU backends upper-case a
  // copy) and can upload through caller-owned pinned + device buffers: mixed
  // case, IUPAC / gap / odd bytes and empty contigs must give the CPU stats.
  std::mt19937 rng(23);
  std::vector<std::string> seqs;
  const char *alpha = "ACGTacgtNnRYKMryk-*.\x01\xc1\xe1";
  const int n_alpha = static_cast<int>(std::strlen(alpha));
  std::uniform_int_distribution<int> len(0, 4000);
  for (int t : {4, 11}) {
    auto g = make_genome(t, /*n_orfs=*/60, /*seed=*/9 + t);
    for (auto s : g.sequences) {
      for (std::size_t i = 0; i < s.size(); ++i)
        if (rng() % 3 == 0)
          s[i] = static_cast<char>(std::tolower(s[i]));
      seqs.push_back(std::move(s));
    }
  }
  for (int i = 0; i < 600; ++i) {
    std::string s(static_cast<std::size_t>(len(rng)), 'A');
    for (auto &ch : s)
      ch = (rng() % 8 == 0) ? alpha[8 + rng() % (n_alpha - 8)]
                            : alpha[rng() % 8];
    seqs.push_back(std::move(s));
  }
  std::size_t total = 0;
  for (const auto &s : seqs)
    total += s.size();
  char *host = nullptr, *dev = nullptr;
  if (cudaMallocHost(&host, total) != cudaSuccess ||
      cudaMalloc(&dev, total) != cudaSuccess)
    GTEST_SKIP() << "no CUDA device";
  const dgf::ClassifyStaging staging{host, total, dev, total};
  const auto c = dgf::classify_scan(seqs, dgf::ClassifyBackend::CPU);
  for (const dgf::ClassifyStaging *st :
       {static_cast<const dgf::ClassifyStaging *>(nullptr), &staging}) {
    const auto gp = dgf::classify_scan(seqs, dgf::ClassifyBackend::GPU,
                                       dgf::kCodonClassifierLongOrfCodons, st);
    expect_same_stats(c, gp);
    EXPECT_EQ(c.best_table, gp.best_table);
    EXPECT_EQ(c.readthrough, gp.readthrough);
    EXPECT_EQ(c.readthrough_sites, gp.readthrough_sites);
    EXPECT_EQ(c.readthrough_continued, gp.readthrough_continued);
  }
  EXPECT_GT(c.t11_stats.n_long, 0);
  cudaFreeHost(host);
  cudaFree(dev);
}

namespace {
// Contigs with long stop-free stretches (N runs, start-rich ATG repeats,
// set-B-stop-free TGA repeats) between random sequence: the chunk carry
// crosses many chunks there.
std::vector<std::string> stop_free_contigs(unsigned seed) {
  std::mt19937 rng(seed);
  const char *acgt = "ACGT";
  auto random_run = [&](int n) {
    std::string s(static_cast<std::size_t>(n), 'A');
    for (auto &ch : s)
      ch = acgt[rng() % 4];
    return s;
  };
  auto repeat = [](const std::string &unit, int n) {
    std::string s;
    while (static_cast<int>(s.size()) < n)
      s += unit;
    s.resize(static_cast<std::size_t>(n));
    return s;
  };
  std::vector<std::string> out;
  for (int k = 0; k < 12; ++k) {
    std::string c = random_run(500 + static_cast<int>(rng() % 3000));
    const int run = 3000 + static_cast<int>(rng() % 9000);
    switch (k % 4) {
    case 0:
      c += std::string(static_cast<std::size_t>(run), 'N');
      break;
    case 1:
      c += repeat("ATG", run); // starts, no stop (both strands: CAT)
      break;
    case 2:
      c += repeat("TGA", run) + repeat("ATGGCC", run); // TGAs, no set-B stop
      break;
    default:
      c += repeat("GCC", run) + "ATG" + repeat("GCA", run);
      break;
    }
    c += random_run(800 + static_cast<int>(rng() % 2000));
    if (k % 3 == 0)
      c = repeat("ATGTGAGCC", 2000) + c; // a TGA every 3 codons, in frame
    out.push_back(std::move(c));
  }
  return out;
}

// Reference carry: walk back from codon i0 to the previous set-B stop
// (quadratic).
void backscan_carry(const char *s, int n, int strand, int i0, int &a_start,
                    int &b_start, long long &b_tga) {
  a_start = -1;
  b_start = -1;
  b_tga = 0;
  bool a_done = false;
  long long tga_accum = 0;
  for (int q = i0 - 3; q >= 0; q -= 3) {
    const char q0 = dgf::detail::base_at(s, n, strand, q);
    const char q1 = dgf::detail::base_at(s, n, strand, q + 1);
    const char q2 = dgf::detail::base_at(s, n, strand, q + 2);
    const int sq = dgf::detail::t11_stop(q0, q1, q2);
    if (sq == 0 || sq == 1)
      break;
    const bool st = dgf::detail::common_start(q0, q1, q2);
    if (!a_done) {
      if (sq == 2)
        a_done = true;
      else if (st)
        a_start = q;
    }
    if (st) {
      b_start = q;
      b_tga = tga_accum;
    } else if (sq == 2) {
      ++tga_accum;
    }
  }
}

dgf::detail::ScanSummary
tree_fold(const std::vector<dgf::detail::ScanSummary> &v, std::size_t lo,
          std::size_t hi) {
  if (hi - lo == 1)
    return v[lo];
  const std::size_t mid = lo + (hi - lo) / 3 + 1; // uneven splits
  return dgf::detail::SegmentedCompose()(tree_fold(v, lo, mid),
                                         tree_fold(v, mid, hi));
}
} // namespace

// The GPU backend's chunk carry (segmented scan of detail::ScanSummary) equals
// the state the walk back to the previous stop produces, for left folds
// and for arbitrary bracketings (the scan operator must be associative). CPU
// only.
TEST(CodonClassifier, ChunkCarryScanMatchesBackscan) {
  constexpr int kChunk = 37; // codons per chunk (any size; the GPU uses 256)
  auto seqs = stop_free_contigs(31);
  for (auto &s : seqs) // the summaries see upper-case input
    for (auto &ch : s)
      ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
  long long checked = 0;
  for (const auto &s : seqs) {
    const int n = static_cast<int>(s.size());
    for (int strand : {1, -1}) {
      std::vector<dgf::detail::ScanSummary> sums;
      std::vector<int> i0s;
      for (int f = 0; f < 3; ++f)
        for (int i0 = f; i0 + 3 <= n; i0 += 3 * kChunk) {
          auto r = dgf::detail::summarize_run(s.data(), n, strand, i0,
                                              std::min(n - 2, i0 + 3 * kChunk));
          r.head = i0 == f ? 1 : 0;
          sums.push_back(r);
          i0s.push_back(i0);
        }
      dgf::detail::ScanSummary acc;
      for (std::size_t k = 0; k < sums.size(); ++k) {
        int a = -1, b = -1;
        long long tga = 0;
        if (!sums[k].head) {
          a = acc.a;
          b = acc.b;
          tga = acc.b >= 0 ? acc.b_tga : 0;
          // an uneven tree over the same prefix of the segment
          std::size_t seg = k;
          while (!sums[seg].head)
            --seg;
          const auto t = tree_fold(sums, seg, k);
          EXPECT_EQ(t.a, acc.a);
          EXPECT_EQ(t.b, acc.b);
          if (acc.b >= 0) {
            EXPECT_EQ(t.b_tga, acc.b_tga);
          }
        }
        int ra, rb;
        long long rt;
        backscan_carry(s.data(), n, strand, i0s[k], ra, rb, rt);
        ASSERT_EQ(a, ra) << "chunk " << k;
        ASSERT_EQ(b, rb) << "chunk " << k;
        ASSERT_EQ(tga, rt) << "chunk " << k;
        ++checked;
        acc = k == 0 ? sums[k] : dgf::detail::SegmentedCompose()(acc, sums[k]);
      }
    }
  }
  EXPECT_GT(checked, 1000);
}

// GPU vs CPU backend on long stop-free stretches (the chunk carry crosses
// hundreds of chunks there).
TEST(CodonClassifier, GpuStopFreeStretchesMatchCpu) {
  const auto seqs = stop_free_contigs(57);
  if (!expect_same_spans(seqs, 1))
    GTEST_SKIP() << "no CUDA device";
  const auto c = dgf::classify_scan(seqs, dgf::ClassifyBackend::CPU);
  const auto gp = dgf::classify_scan(seqs, dgf::ClassifyBackend::GPU);
  expect_same_stats(c, gp);
  EXPECT_GT(c.t4_25_stats.in_frame_tga_count_in_long, 0);
}

TEST(CodonClassifier, ContigTableRule) {
  const std::int64_t big = dgf::kContigMinLongCodons;
  const double hi = dgf::kContigMinLlr;
  const auto table = dgf::contig_table;
  EXPECT_EQ(table(11, true, {big, hi}, {}), 4);
  EXPECT_EQ(table(11, true, {big, hi - 0.01}, {}), 11);
  EXPECT_EQ(table(11, true, {big - 1, 50.0}, {}), 11);
  EXPECT_EQ(table(11, false, {big, 50.0}, {big, 50.0}), 11); // GC-rich
  EXPECT_EQ(table(4, true, {big, -hi}, {}), 11);
  EXPECT_EQ(table(25, false, {big, -hi}, {}), 11);
  EXPECT_EQ(table(4, true, {big, -hi + 0.01}, {}), 4);
  EXPECT_EQ(table(25, true, {big - 1, -50.0}, {}), 25);
  // TAG = sense: the stronger of the two tests decides
  EXPECT_EQ(table(11, true, {big, -50.0}, {big, hi}), 15);
  EXPECT_EQ(table(11, true, {}, {big - 1, 50.0}), 11);
  EXPECT_EQ(table(11, true, {big, 20.0}, {big, 30.0}), 15);
  EXPECT_EQ(table(11, true, {big, 30.0}, {big, 20.0}), 4);
  EXPECT_EQ(table(4, true, {big, 30.0}, {big, 50.0}), 15);
  EXPECT_EQ(table(4, true, {big, 50.0}, {big, 30.0}), 4);
  EXPECT_EQ(table(25, true, {big - 1, 5.0}, {big, 30.0}), 15);
  EXPECT_EQ(table(4, false, {big, 5.0}, {big, 30.0}), 4); // GC-rich
}

TEST(CodonClassifier, TwoTableRule) {
  EXPECT_TRUE(dgf::two_table_switch(1000.0, 1500.0));
  EXPECT_FALSE(dgf::two_table_switch(1000.0, 1499.0)); // gain < 50 %
  EXPECT_FALSE(dgf::two_table_switch(100.0, 599.0));   // gain < 500
  EXPECT_TRUE(dgf::two_table_switch(0.0, 500.0));
  EXPECT_FALSE(dgf::two_table_switch(5000.0, 4000.0));

  const auto one = dgf::table_choice(11, {4, 4});
  EXPECT_EQ(one.table, 4);
  EXPECT_TRUE(one.contig_tables.empty());
  const auto two = dgf::table_choice(11, {11, 4});
  EXPECT_EQ(two.table, 11);
  EXPECT_EQ(two.of(1), 4);
  EXPECT_EQ(dgf::table_choice(25, {}).table, 25);
}

// A piece of a recoded genome too short for contig_table is reported as
// unclear; table-11 contigs, and the contigs of a recoded file, are not.
TEST(CodonClassifier, UnclearContigs) {
  auto seqs = std::vector<std::string>{};
  for (std::uint32_t s = 0; s < 4; ++s)
    seqs.push_back(make_genome(11, 60, 200 + s).sequences[0]);
  std::string piece = make_genome(4, 2, 7).sequences[0];
  seqs.push_back(piece + std::string(piece.size() / 4, 'A'));
  std::vector<std::size_t> unclear;
  const auto t = dgf::classify_contigs(seqs, dgf::ClassifyBackend::CPU,
                                       dgf::kCodonClassifierLongOrfCodons,
                                       nullptr, &unclear);
  EXPECT_EQ(t.of(4), 11);
  EXPECT_EQ(unclear, (std::vector<std::size_t>{4}));
  // the same tables with and without the list
  EXPECT_EQ(dgf::classify_contigs(seqs, dgf::ClassifyBackend::CPU).table,
            t.table);
}

// Table-11 contigs and one AT-rich table-4 contig in one file: only that one
// leaves the file's table, wherever it stands, on both backends.
TEST(CodonClassifier, ClassifyContigsMixedFile) {
  std::vector<std::string> seqs;
  for (std::uint32_t s = 0; s < 6; ++s)
    seqs.push_back(make_genome(11, 60, 100 + s).sequences[0]);
  std::string recoded = make_genome(4, 40, 7).sequences[0];
  recoded += std::string(recoded.size() / 4, 'A'); // GC below 1/2
  int cuda_devices = 0;
  const bool gpu =
      cudaGetDeviceCount(&cuda_devices) == cudaSuccess && cuda_devices > 0;
  for (const std::size_t at : {std::size_t{0}, std::size_t{3}, seqs.size()}) {
    auto file = seqs;
    file.insert(file.begin() + at, recoded);
    const auto c = dgf::classify_contigs(file, dgf::ClassifyBackend::CPU);
    EXPECT_EQ(c.table, 11);
    ASSERT_EQ(c.contig_tables.size(), file.size());
    for (std::size_t i = 0; i < file.size(); ++i)
      EXPECT_EQ(c.of(i), i == at ? 4 : 11) << "contig " << i;
    if (gpu) {
      const auto g = dgf::classify_contigs(file, dgf::ClassifyBackend::GPU);
      EXPECT_EQ(g.table, c.table);
      EXPECT_EQ(g.contig_tables, c.contig_tables);
    }
  }
  // one table for every contig: the plain answer
  const auto same = dgf::classify_contigs(seqs, dgf::ClassifyBackend::CPU);
  EXPECT_EQ(same.table, 11);
  EXPECT_TRUE(same.contig_tables.empty());
  EXPECT_TRUE(dgf::classify_contigs({}, dgf::ClassifyBackend::CPU)
                  .contig_tables.empty());
}

// Table 15: a table-4 genome with TAG and TGA traded codon by codon in its
// genes. Both backends find the long ORFs of the stops TAA / TGA and give the
// contig table 15 in a table-11 file.
TEST(CodonClassifier, TagSenseContigs) {
  auto g = make_genome(4, 40, 11);
  std::string &seq = g.sequences[0];
  const auto swap = [&](std::size_t p, bool rc) {
    const std::string tag = rc ? "CTA" : "TAG", tga = rc ? "TCA" : "TGA";
    if (seq.compare(p, 3, tag) == 0)
      seq.replace(p, 3, tga);
    else if (seq.compare(p, 3, tga) == 0)
      seq.replace(p, 3, tag);
  };
  for (const auto &o : g.set_b_orfs)
    for (int p = o.start; p < o.stop; p += 3)
      swap(static_cast<std::size_t>(p), o.strand < 0);
  seq += std::string(seq.size() / 4, 'A'); // GC below 1/2
  std::vector<std::string> file;
  for (std::uint32_t s = 0; s < 4; ++s)
    file.push_back(make_genome(11, 60, 300 + s).sequences[0]);
  file.push_back(seq);
  const auto c = dgf::classify_contigs(file, dgf::ClassifyBackend::CPU);
  EXPECT_EQ(c.table, 11);
  for (std::size_t i = 0; i < file.size(); ++i)
    EXPECT_EQ(c.of(i), i == 4 ? 15 : 11) << "contig " << i;
  EXPECT_EQ(dgf::classify_contigs({seq}, dgf::ClassifyBackend::CPU).table, 15);

  dgf::StopSetStats a, b;
  std::vector<OrfSpan> tga, tag;
  bool tga_ok = false, tag_ok = false;
  const auto all = [](const dgf::StopSetStats &, const dgf::StopSetStats &,
                      int) -> std::int64_t { return 1; };
  if (!dgf::classify_scan_gpu(file, 300, a, b, +all, &tga, &tga_ok, nullptr,
                              &tag, &tag_ok))
    GTEST_SKIP() << "no CUDA device";
  ASSERT_TRUE(tga_ok && tag_ok);
  const auto key = [](std::vector<OrfSpan> v) {
    std::vector<std::array<int, 4>> k;
    for (const auto &o : v)
      k.push_back({o.seq_idx, o.start, o.stop, o.strand});
    std::sort(k.begin(), k.end());
    return k;
  };
  EXPECT_EQ(key(tag),
            key(dgf::collect_long_set_b_orfs_cpu(file, 300, 1, true)));
  EXPECT_EQ(key(tga), key(dgf::collect_long_set_b_orfs_cpu(file, 300, 1)));
  EXPECT_NE(key(tag), key(tga));
  EXPECT_EQ(
      dgf::classify_contigs(file, dgf::ClassifyBackend::GPU).contig_tables,
      c.contig_tables);
}
