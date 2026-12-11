#include <algorithm>
#include <climits>
#include <cstdlib>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include "dgf/cuda_utils.hpp"
#include "dgf/device_buffer.hpp"
#include "dgf/sequence_encoder.hpp"
#include "n_filter_gpu.hpp"
#include "orf_finder.cuh"
#include "test_gpu.hpp"

using namespace dgf;

// ORFFinder is neither copyable nor movable (owned through a unique_ptr).
static_assert(!std::is_copy_constructible_v<ORFFinder> &&
              !std::is_move_constructible_v<ORFFinder> &&
              !std::is_move_assignable_v<ORFFinder>);

namespace {
// Sorted (strand, start, stop, frame) rows of a single-sequence result.
using Row = std::tuple<int8_t, int32_t, int32_t, int8_t>;
std::vector<Row> rows_of(const ORFBatch &b) {
  std::vector<Row> rows;
  for (size_t i = 0; i < b.size(); ++i)
    rows.emplace_back(b.strands[i], b.starts[i], b.stops[i], b.frames[i]);
  std::sort(rows.begin(), rows.end());
  return rows;
}
} // namespace

class ORFFinderTest : public dgf_test::GpuTest {
protected:
  // 2-bit encoded sequences + offsets on the device (freed by their owners,
  // also when an assertion ends the test early).
  struct Uploaded {
    DeviceBuffer<uint8_t> seq;
    DeviceBuffer<int64_t> off;
    int n = 0;
  };
  static Uploaded upload(const std::vector<std::string> &sequences) {
    SequenceEncoder encoder;
    std::vector<std::string_view> views(sequences.begin(), sequences.end());
    const int64_t total = SequenceEncoder::total_bases(views);
    std::vector<uint8_t> packed(SequenceEncoder::packed_size(total) + 1);
    std::vector<int64_t> offsets(views.size() + 1);
    int64_t total_out = 0;
    encoder.encode_batch_into(views, packed.data(), offsets.data(),
                              /*n_mask_out=*/nullptr, total_out);
    Uploaded u;
    u.seq.allocate(packed.size());
    u.off.allocate(offsets.size());
    CHECK_CUDA(cudaMemcpy(u.seq.data(), packed.data(), packed.size(),
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(u.off.data(), offsets.data(),
                          offsets.size() * sizeof(int64_t),
                          cudaMemcpyHostToDevice));
    u.n = static_cast<int>(sequences.size());
    return u;
  }
  // The ORFs of `sequences` under `config` (find_sync on the host).
  static ORFBatch find(const std::vector<std::string> &sequences,
                       const ORFFinderConfig &config) {
    const Uploaded u = upload(sequences);
    ORFFinder finder(config);
    return finder.find_sync(u.seq.data(), u.off.data(), u.n);
  }
  static ORFFinderConfig min_len(int n) {
    ORFFinderConfig config;
    config.min_len = n;
    return config;
  }
};

TEST_F(ORFFinderTest, CodonLUT) {
  // Test codon lookup table building
  uint8_t lut[64];
  build_codon_lut(lut, true, true, true);

  // Check start codons
  // ATG = 0*16 + 3*4 + 2 = 14
  EXPECT_EQ(lut[14], 1); // CODON_START
  // GTG = 2*16 + 3*4 + 2 = 46
  EXPECT_EQ(lut[46], 1);
  // TTG = 3*16 + 3*4 + 2 = 62
  EXPECT_EQ(lut[62], 1);

  // Check stop codons
  // TAA = 3*16 + 0*4 + 0 = 48
  EXPECT_EQ(lut[48], 2); // CODON_STOP
  // TAG = 3*16 + 0*4 + 2 = 50
  EXPECT_EQ(lut[50], 2);
  // TGA = 3*16 + 2*4 + 0 = 56
  EXPECT_EQ(lut[56], 2);

  // Check non-codons
  EXPECT_EQ(lut[0], 0);  // AAA
  EXPECT_EQ(lut[63], 0); // TTT
}

// ATG A..A TAA (96 bp): exactly that ORF; its reverse complement (T..T, CAT,
// TTA) holds no start.
const std::string kOrf96 =
    "ATGAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAATAA";

TEST_F(ORFFinderTest, SimpleORF) {
  ASSERT_EQ(kOrf96.size(), 96u);
  const ORFBatch result = find({kOrf96}, min_len(90));
  ASSERT_EQ(result.size(), 1u);
  EXPECT_EQ(result.seq_ids[0], 0);
  EXPECT_EQ(rows_of(result), (std::vector<Row>{{1, 0, 96, 0}}));
}

TEST_F(ORFFinderTest, MultipleORFs) {
  // Two forward ORFs in different frames: frame 0 at [0, 96), then one base
  // and a 93 bp ORF in frame 1 at [97, 190).
  const std::string seq = kOrf96 + "A" + "ATG" + std::string(87, 'A') + "TAA";
  const ORFBatch result = find({seq}, min_len(90));
  EXPECT_EQ(rows_of(result),
            (std::vector<Row>{{1, 0, 96, 0}, {1, 97, 190, 1}}));
  // min_len 94 keeps only the 96 bp one
  EXPECT_EQ(rows_of(find({seq}, min_len(94))),
            (std::vector<Row>{{1, 0, 96, 0}}));
}

TEST_F(ORFFinderTest, BothStrands) {
  // The forward ORF, then a reverse-strand one: TTA (TAA on the reverse) +
  // (CAT)* reads ATG ... ATG TAA on the reverse strand, so two nested reverse
  // ORFs share the stop: [96, 186) and [96, 189) in forward coordinates (frame
  // 0 of the reverse strand).
  const std::string seq =
      kOrf96 + "TTACATCATCATCATCATCATCATCATCATCATCATCATCATCATCATCATCATCATC"
               "ATCATCATCATCATCATCATCATCATCATCATCAT";
  ASSERT_EQ(seq.size(), 189u);
  const ORFBatch result = find({seq}, min_len(90));
  EXPECT_EQ(
      rows_of(result),
      (std::vector<Row>{{-1, 96, 186, 0}, {-1, 96, 189, 0}, {1, 0, 96, 0}}));
}

TEST_F(ORFFinderTest, MinLengthFilter) {
  // Only 15 bp: below min_len 90
  EXPECT_EQ(find({"ATGAAAAAAAAATAA"}, min_len(90)).size(), 0u);
}

TEST_F(ORFFinderTest, MultipleSequences) {
  // Multiple sequences
  std::vector<std::string> sequences;
  for (int i = 0; i < 10; i++) {
    sequences.push_back("ATGAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
                        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAATAA");
  }
  const ORFBatch result = find(sequences, min_len(90));
  // Should find ORFs from multiple sequences
  EXPECT_GE(result.size(), sequences.size());
}

TEST_F(ORFFinderTest, EmptySequence) {
  EXPECT_EQ(find({""}, min_len(90)).size(), 0u);
}

// The segmented (batched) next-stop launches must emit exactly the ORF set of
// a host scan (every ATG / GTG / TTG paired with its first in-frame TAA / TAG /
// TGA, no codon touching an N), for any chunking: many short contigs, a few
// long ones, N runs, degenerate lengths and a chunk budget smaller than a
// single segment.
namespace {
using OrfKey = std::tuple<int32_t, int8_t, int32_t, int32_t, int8_t>;
// Host reference of the default ORFFinderConfig codons (both strands).
std::vector<OrfKey> host_orfs_sorted(const std::vector<std::string> &seqs,
                                     int min_len, int max_len = 100000) {
  auto is_start = [](const char *c) {
    return (c[0] == 'A' || c[0] == 'G' || c[0] == 'T') && c[1] == 'T' &&
           c[2] == 'G';
  };
  auto is_stop = [](const char *c) {
    return c[0] == 'T' && ((c[1] == 'A' && (c[2] == 'A' || c[2] == 'G')) ||
                           (c[1] == 'G' && c[2] == 'A'));
  };
  auto has_n = [](const char *c) {
    return c[0] == 'N' || c[1] == 'N' || c[2] == 'N';
  };
  std::vector<OrfKey> keys;
  int64_t off = 0;
  for (size_t i = 0; i < seqs.size(); ++i) {
    const std::string &fw = seqs[i];
    const int64_t L = static_cast<int64_t>(fw.size());
    std::string rc(fw.rbegin(), fw.rend());
    for (char &c : rc)
      c = c == 'A' ? 'T' : c == 'C' ? 'G' : c == 'G' ? 'C' : c == 'T' ? 'A' : c;
    for (int8_t strand : {int8_t(1), int8_t(-1)}) {
      const char *t = strand == 1 ? fw.data() : rc.data();
      for (int f = 0; f < 3; ++f) {
        int64_t next_stop = -1; // first in-frame stop at or after p
        for (int64_t p = f + 3 * ((L - f) / 3); p >= f; p -= 3) {
          if (p + 2 >= L)
            continue;
          const char *c = t + p;
          if (has_n(c))
            continue;
          if (is_stop(c)) {
            next_stop = p;
            continue;
          }
          if (!is_start(c) || next_stop < 0)
            continue;
          const int64_t len = next_stop - p + 3;
          if (len < min_len || len > max_len)
            continue;
          const int64_t s0 = strand == 1 ? off + p : off + L - next_stop - 3;
          const int64_t s1 = strand == 1 ? off + next_stop + 3 : off + L - p;
          keys.emplace_back(static_cast<int32_t>(i), strand,
                            static_cast<int32_t>(s0), static_cast<int32_t>(s1),
                            static_cast<int8_t>(f));
        }
      }
    }
    off += L;
  }
  std::sort(keys.begin(), keys.end());
  return keys;
}

std::vector<OrfKey> run_finder_sorted(const std::vector<std::string> &seqs,
                                      const char *chunk_slots,
                                      int min_len = 60) {
  if (chunk_slots)
    setenv("DGF_ORF_CHUNK_SLOTS", chunk_slots, 1);
  else
    unsetenv("DGF_ORF_CHUNK_SLOTS");
  SequenceEncoder encoder;
  std::vector<std::string_view> views(seqs.begin(), seqs.end());
  const int64_t total = SequenceEncoder::total_bases(views);
  std::vector<uint8_t> packed(SequenceEncoder::packed_size(total) + 1);
  std::vector<uint8_t> n_mask(total + 1);
  std::vector<int64_t> offsets(views.size() + 1);
  int64_t total_out = 0;
  encoder.encode_batch_into(views, packed.data(), offsets.data(), n_mask.data(),
                            total_out);
  uint8_t *d_seq = nullptr, *d_n = nullptr;
  int64_t *d_off = nullptr;
  EXPECT_EQ(cudaMalloc(&d_seq, packed.size()), cudaSuccess);
  EXPECT_EQ(cudaMalloc(&d_n, n_mask.size()), cudaSuccess);
  EXPECT_EQ(cudaMalloc(&d_off, offsets.size() * sizeof(int64_t)), cudaSuccess);
  cudaMemcpy(d_seq, packed.data(), packed.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(d_n, n_mask.data(), n_mask.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(d_off, offsets.data(), offsets.size() * sizeof(int64_t),
             cudaMemcpyHostToDevice);
  ORFFinderConfig config;
  config.min_len = min_len;
  ORFFinder finder(config);
  const auto &r =
      finder.find(d_seq, d_off, static_cast<int>(seqs.size()), nullptr, d_n,
                  offsets.data(), static_cast<int>(offsets.size()));
  ORFBatch b = r.to_host(nullptr);
  cudaFree(d_seq);
  cudaFree(d_n);
  cudaFree(d_off);
  unsetenv("DGF_ORF_CHUNK_SLOTS");
  std::vector<OrfKey> keys;
  for (size_t i = 0; i < b.size(); ++i)
    keys.emplace_back(b.seq_ids[i], b.strands[i], b.starts[i], b.stops[i],
                      b.frames[i]);
  std::sort(keys.begin(), keys.end());
  return keys;
}
} // namespace

TEST_F(ORFFinderTest, BatchedNextStopMatchesHostScan) {
  std::mt19937 rng(12345);
  const char *alpha = "ACGT";
  std::vector<std::string> seqs;
  std::uniform_int_distribution<int> len_short(0, 2500), base(0, 3);
  for (int i = 0; i < 400; ++i) {
    int len = (i % 37 == 0) ? (i % 5) : len_short(rng); // some 0..4 bp
    if (i % 53 == 0)
      len = 30000 + i;
    std::string s(len, 'A');
    for (auto &c : s)
      c = alpha[base(rng)];
    if (len > 200 && i % 3 == 0) // an N run
      for (int k = len / 2; k < len / 2 + 25; ++k)
        s[k] = 'N';
    seqs.push_back(std::move(s));
  }
  const auto ref = host_orfs_sorted(seqs, 60);
  ASSERT_GT(ref.size(), 1000u);
  for (const char *budget : {static_cast<const char *>(nullptr), "3", "5000",
                             "70000", "100000000"}) {
    const auto got = run_finder_sorted(seqs, budget);
    EXPECT_EQ(got, ref) << "chunk budget " << (budget ? budget : "default");
  }
}

// One chunk whose segment ranks and positions need 64-bit next-stop keys
// (3 * segments << bits of a 4.2 Mbp contig > 32 bits), and the default
// chunking (32-bit keys): the host scan's ORFs either way.
TEST_F(ORFFinderTest, WideKeyChunkMatchesHostScan) {
  std::mt19937 rng(321);
  const char *alpha = "ACGT";
  std::vector<std::string> seqs;
  std::uniform_int_distribution<int> len_short(3, 1500), base(0, 3);
  for (int i = 0; i < 420; ++i) {
    std::string s(i == 200 ? (1 << 22) + 17 : len_short(rng), 'A');
    for (auto &c : s)
      c = alpha[base(rng)];
    seqs.push_back(std::move(s));
  }
  const auto ref = host_orfs_sorted(seqs, 60);
  ASSERT_GT(ref.size(), 10000u);
  for (const char *budget : {static_cast<const char *>(nullptr), "100000000"}) {
    const auto got = run_finder_sorted(seqs, budget);
    EXPECT_EQ(got, ref) << "chunk budget " << (budget ? budget : "default");
  }
}

// A batch with more candidates than the reserved rows is rerun with the rows
// grown to the exact count: nothing is dropped.
TEST_F(ORFFinderTest, OverflowRegrowsWithoutDropping) {
  std::mt19937 rng(777);
  const char *alpha = "ACGT";
  std::uniform_int_distribution<int> base(0, 3);
  std::vector<std::string> seqs;
  for (int i = 0; i < 20; ++i) {
    std::string s(20000, 'A');
    for (auto &c : s)
      c = alpha[base(rng)];
    seqs.push_back(std::move(s));
  }
  const auto ref = run_finder_sorted(seqs, nullptr);
  ASSERT_GT(ref.size(), 1000u);
  EXPECT_EQ(ref, host_orfs_sorted(seqs, 60));
  setenv("DGF_ORF_ROWS_EST", "16", 1);
  const auto small = run_finder_sorted(seqs, nullptr);
  const auto small_chunks = run_finder_sorted(seqs, "3");
  unsetenv("DGF_ORF_ROWS_EST");
  EXPECT_EQ(small, ref);
  EXPECT_EQ(small_chunks, ref);
}

// More candidates than the configured row ceiling: an error, never a drop.
TEST_F(ORFFinderTest, RowCeilingThrows) {
  std::string s(5000, 'A');
  std::mt19937 rng(3);
  const char *alpha = "ACGT";
  std::uniform_int_distribution<int> base(0, 3);
  for (auto &c : s)
    c = alpha[base(rng)];
  const Uploaded u = upload({s});
  ORFFinderConfig config = min_len(60);
  config.max_total_orfs = 2;
  ORFFinder finder(config);
  EXPECT_THROW(finder.find(u.seq.data(), u.off.data(), 1, nullptr),
               std::runtime_error);
}

// IUPAC / other non-ACGTU bytes mask the codons they touch, like N (they
// would otherwise pack as A: TRA -> a phantom TAA stop, RTG -> a phantom ATG
// start). Mirrors the Python ORF backends.
TEST_F(ORFFinderTest, IupacCodesMaskCodons) {
  std::string body;
  for (int i = 0; i < 40; ++i)
    body += "GCC";
  const std::string tail = "GCCGCCGCCTAA";
  // 0: ATG ... TRA ... TAA: the ORF runs to the real stop.
  // 1: RTG ... TAA: no start codon at all. 2: same with U (RNA): a real stop.
  const std::vector<std::string> seqs = {"ATG" + body + "TRA" + tail,
                                         "RTG" + body + "TAA",
                                         "ATG" + body + "UAA" + tail};
  const auto keys = run_finder_sorted(seqs, nullptr);
  std::vector<std::pair<int32_t, int32_t>> fwd0, fwd1, fwd2;
  int64_t off1 = seqs[0].size(), off2 = off1 + seqs[1].size();
  for (const auto &k : keys) {
    if (std::get<1>(k) != 1)
      continue;
    const int sid = std::get<0>(k);
    (sid == 0   ? fwd0
     : sid == 1 ? fwd1
                : fwd2)
        .emplace_back(std::get<2>(k), std::get<3>(k));
  }
  ASSERT_EQ(fwd0.size(), 1u);
  EXPECT_EQ(fwd0[0].first, 0);
  EXPECT_EQ(fwd0[0].second, static_cast<int32_t>(seqs[0].size()));
  EXPECT_TRUE(fwd1.empty());
  ASSERT_EQ(fwd2.size(), 1u);
  EXPECT_EQ(fwd2[0].first, off2);
  EXPECT_EQ(fwd2[0].second, static_cast<int32_t>(off2 + 3 + body.size() + 3));
  (void)off1;

  // The mask itself: 1 = N (N-fraction counts it), 2 = other masked byte.
  SequenceEncoder enc;
  const std::vector<std::string_view> v = {"ACGTUNnRy-acgtu"};
  std::vector<uint8_t> packed(SequenceEncoder::packed_size(15) + 1), nm(15);
  std::vector<int64_t> offs(2);
  std::vector<uint8_t> exotic(1);
  int64_t tot = 0;
  enc.encode_batch_into(v, packed.data(), offs.data(), nm.data(), tot,
                        exotic.data());
  const std::vector<uint8_t> want = {0, 0, 0, 0, 0, 1, 1, 2,
                                     2, 2, 0, 0, 0, 0, 0};
  EXPECT_EQ(nm, want);
  EXPECT_EQ(exotic[0], 1);
  std::vector<uint8_t> nm2(15, 9);
  enc.encode_batch_into(v, packed.data(), offs.data(), nm2.data(), tot);
  EXPECT_EQ(nm2, want);
  // any_masked_out: whether any mask byte is nonzero (the pipeline then skips
  // the mask upload and the N-fraction filter)
  bool any = false;
  enc.encode_batch_into(v, packed.data(), offs.data(), nm2.data(), tot, nullptr,
                        &any);
  EXPECT_TRUE(any);
  const std::vector<std::string_view> clean = {"ACGTUacgtu", "GGGCCCAAAT"};
  std::vector<uint8_t> nm3(20, 9), ex3(2, 9);
  std::vector<int64_t> offs3(3);
  any = true;
  enc.encode_batch_into(clean, packed.data(), offs3.data(), nm3.data(), tot,
                        ex3.data(), &any);
  EXPECT_FALSE(any);
  EXPECT_EQ(nm3, std::vector<uint8_t>(20, 0));
  EXPECT_EQ(ex3, (std::vector<uint8_t>{1, 0})); // U is exotic, not masked
  EXPECT_THROW(enc.encode_batch_into(clean, packed.data(), offs3.data(),
                                     nullptr, tot, nullptr, &any),
               std::invalid_argument);
}

// The golden cases of the Python ORF backends
// (tests/preprocess/test_orf_iupac.py), min_len 0: same ORF sets.
TEST_F(ORFFinderTest, IupacGoldenCasesMatchPython) {
  auto strand_set = [](const std::string &seq, int8_t strand) {
    std::set<std::pair<int32_t, int32_t>> out;
    for (const auto &k : run_finder_sorted({seq}, nullptr, 0))
      if (std::get<1>(k) == strand)
        out.emplace(std::get<2>(k), std::get<3>(k));
    return out;
  };
  using S = std::set<std::pair<int32_t, int32_t>>;
  EXPECT_EQ(strand_set("ATGGCTTRAGCTTAA", 1), (S{{0, 15}}));
  EXPECT_EQ(strand_set("CCRTGGCTGCTTAA", 1), S{});
  EXPECT_EQ(strand_set("TTAAGCTYAAGCCAT", -1), (S{{0, 15}}));
  EXPECT_EQ(strand_set("atggcttaa", 1), strand_set("ATGGCTTAA", 1));
  EXPECT_EQ(strand_set("AUGGCUUAA", 1), strand_set("ATGGCTTAA", 1));
  EXPECT_EQ(strand_set("AUGGCUUAA", -1), strand_set("ATGGCTTAA", -1));
}

// N-fraction filter (the device path the pipeline uses): ambiguity codes do
// not count as N -- 3 of 30 bases at max_n_fraction 0.05: RRR kept, NNN
// dropped (as in the Python backends).
TEST_F(ORFFinderTest, AmbiguityCodesDoNotCountAsN) {
  const std::string core = "ATGGCTGCTGCTGCTGCTGCTGCTGCTTAA";
  ASSERT_EQ(core.size(), 30u);
  for (const char *rep : {"RRR", "NNN"}) {
    std::string seq = core;
    seq.replace(6, 3, rep);
    SequenceEncoder enc;
    const std::vector<std::string_view> v = {seq};
    std::vector<uint8_t> packed(SequenceEncoder::packed_size(30) + 1), nm(30);
    std::vector<int64_t> offs(2);
    int64_t tot = 0;
    enc.encode_batch_into(v, packed.data(), offs.data(), nm.data(), tot);
    int32_t *d_s = nullptr, *d_e = nullptr;
    uint8_t *d_nm = nullptr, *d_keep = nullptr;
    int64_t *d_cs = nullptr;
    ASSERT_EQ(cudaMalloc(&d_s, 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_e, 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_nm, 30), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_keep, 1), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_cs, 31 * sizeof(int64_t)), cudaSuccess);
    const int32_t s0 = 0, e0 = 30;
    cudaMemcpy(d_s, &s0, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_e, &e0, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_nm, nm.data(), 30, cudaMemcpyHostToDevice);
    DeviceBuffer<char> temp;
    uint8_t keep = 9;
    ASSERT_TRUE(n_filter_keep_gpu(d_s, d_e, 1, d_nm, 30, 0.05f, d_cs, d_keep,
                                  temp, &keep, nullptr));
    cudaDeviceSynchronize();
    EXPECT_EQ(keep, std::string(rep) == "RRR" ? 1 : 0) << rep;
    cudaFree(d_s);
    cudaFree(d_e);
    cudaFree(d_nm);
    cudaFree(d_keep);
    cudaFree(d_cs);
  }
}

// Sparse N mask (the pipeline's usual path): the encoder's runs rebuild the
// byte mask exactly (on the device: expand_mask_runs), and the N filter from
// the N runs keeps exactly the ORFs the per-base prefix sum keeps.
TEST_F(ORFFinderTest, MaskRunsMatchTheByteMask) {
  std::mt19937 rng(17);
  std::vector<std::string> seqs;
  for (int c = 0; c < 12; ++c) {
    std::string q(2000 + 37 * c, 'A');
    for (auto &ch : q)
      ch = "ACGT"[rng() % 4];
    for (int g = 0; g < 6; ++g) { // N gaps, IUPAC bytes, single Ns
      const size_t a = rng() % q.size();
      const size_t len = 1 + rng() % 120;
      for (size_t i = a; i < std::min(q.size(), a + len); ++i)
        q[i] = (g % 3 == 0) ? 'N' : (g % 3 == 1 ? 'R' : 'n');
    }
    seqs.push_back(q);
  }
  std::vector<std::string_view> v(seqs.begin(), seqs.end());
  SequenceEncoder enc;
  const int64_t total = SequenceEncoder::total_bases(v);
  std::vector<uint8_t> packed(SequenceEncoder::packed_size(total) + 1),
      nm(total);
  std::vector<int64_t> offs(v.size() + 1);
  int64_t tot = 0;
  bool any = false;
  MaskRuns runs;
  enc.encode_batch_into(v, packed.data(), offs.data(), nm.data(), tot, nullptr,
                        &any, &runs, 100000);
  ASSERT_TRUE(any);
  ASSERT_TRUE(runs.valid);
  std::vector<uint8_t> rebuilt(total, 0);
  for (size_t k = 0; k < runs.start.size(); ++k)
    for (int32_t i = 0; i < runs.len[k]; ++i)
      rebuilt[runs.start[k] + i] = runs.cls[k];
  EXPECT_EQ(rebuilt, nm);
  MaskRuns few;
  enc.encode_batch_into(v, packed.data(), offs.data(), nm.data(), tot, nullptr,
                        &any, &few, 3);
  EXPECT_FALSE(few.valid); // more runs than allowed
  EXPECT_THROW(enc.encode_batch_into(v, packed.data(), offs.data(), nullptr,
                                     tot, nullptr, nullptr, &few, 10),
               std::invalid_argument);

  // device: expand + both N filters over random intervals
  const size_t nr = runs.start.size();
  DeviceBuffer<int64_t> d_rs, d_ns, d_nc, d_cs;
  DeviceBuffer<int32_t> d_rl, d_nl, d_s, d_e;
  DeviceBuffer<uint8_t> d_rc, d_mask, d_keep;
  d_rs.allocate(nr);
  d_rl.allocate(nr);
  d_rc.allocate(nr);
  d_mask.allocate(total);
  cudaMemcpy(d_rs.data(), runs.start.data(), nr * 8, cudaMemcpyHostToDevice);
  cudaMemcpy(d_rl.data(), runs.len.data(), nr * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(d_rc.data(), runs.cls.data(), nr, cudaMemcpyHostToDevice);
  ASSERT_TRUE(expand_mask_runs(d_mask.data(), total, d_rs.data(), d_rl.data(),
                               d_rc.data(), static_cast<int>(nr), nullptr));
  std::vector<uint8_t> dev_mask(total);
  cudaMemcpy(dev_mask.data(), d_mask.data(), total, cudaMemcpyDeviceToHost);
  EXPECT_EQ(dev_mask, nm);
  std::vector<int64_t> ns, ncum;
  std::vector<int32_t> nl;
  int64_t cum = 0;
  for (size_t k = 0; k < nr; ++k)
    if (runs.cls[k] == 1) {
      ns.push_back(runs.start[k]);
      nl.push_back(runs.len[k]);
      ncum.push_back(cum);
      cum += runs.len[k];
    }
  const int n = 5000;
  std::vector<int32_t> st(n), en(n);
  for (int i = 0; i < n; ++i) {
    st[i] = static_cast<int32_t>(rng() % total);
    en[i] = std::min<int32_t>(static_cast<int32_t>(total),
                              st[i] + static_cast<int32_t>(rng() % 600));
  }
  st[0] = -1; // defensive drops, as the prefix-sum kernel
  en[1] = static_cast<int32_t>(total) + 5;
  d_ns.allocate(std::max<size_t>(ns.size(), 1));
  d_nl.allocate(std::max<size_t>(nl.size(), 1));
  d_nc.allocate(std::max<size_t>(ncum.size(), 1));
  d_s.allocate(n);
  d_e.allocate(n);
  d_keep.allocate(n);
  d_cs.allocate(total + 1);
  cudaMemcpy(d_ns.data(), ns.data(), ns.size() * 8, cudaMemcpyHostToDevice);
  cudaMemcpy(d_nl.data(), nl.data(), nl.size() * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(d_nc.data(), ncum.data(), ncum.size() * 8, cudaMemcpyHostToDevice);
  cudaMemcpy(d_s.data(), st.data(), n * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(d_e.data(), en.data(), n * 4, cudaMemcpyHostToDevice);
  for (float frac : {0.0f, 0.01f, 0.05f, 0.3f}) {
    std::vector<uint8_t> k_dense(n, 9), k_runs(n, 7);
    DeviceBuffer<char> temp;
    ASSERT_TRUE(n_filter_keep_gpu(
        d_s.data(), d_e.data(), n, d_mask.data(), static_cast<int>(total), frac,
        d_cs.data(), d_keep.data(), temp, k_dense.data(), nullptr));
    ASSERT_TRUE(n_filter_keep_runs_gpu(d_s.data(), d_e.data(), n, d_ns.data(),
                                       d_nl.data(), d_nc.data(),
                                       static_cast<int>(ns.size()), total, frac,
                                       d_keep.data(), k_runs.data(), nullptr));
    EXPECT_EQ(k_runs, k_dense) << "max_n_fraction " << frac;
  }
}

// Test sequence encoder (2-bit packing for ORF finding)
TEST(SequenceEncoderTest, BasicEncoding) {
  SequenceEncoder encoder;

  std::string seq = "ACGT";
  std::vector<uint8_t> packed(encoder.packed_size(seq.length()));
  encoder.encode(seq, packed.data());

  // A=00, C=01, G=10, T=11 -> 0b00011011 = 27
  EXPECT_EQ(packed[0], 0b00011011);

  // Decode and verify
  std::string decoded = encoder.decode(packed.data(), seq.length());
  EXPECT_EQ(decoded, seq);
}

TEST(SequenceEncoderTest, LongerSequence) {
  SequenceEncoder encoder;

  std::string seq = "ACGTACGTACGT";
  std::vector<uint8_t> packed(encoder.packed_size(seq.length()));
  encoder.encode(seq, packed.data());

  std::string decoded = encoder.decode(packed.data(), seq.length());
  EXPECT_EQ(decoded, seq);
}

TEST(SequenceEncoderTest, NHandling) {
  SequenceEncoder encoder;

  // N should map to A (for 2-bit packing in ORF finding)
  std::string seq = "ANGT";
  std::vector<uint8_t> packed(encoder.packed_size(seq.length()));
  encoder.encode(seq, packed.data());

  std::string decoded = encoder.decode(packed.data(), seq.length());
  EXPECT_EQ(decoded, "AAGT"); // N -> A in 2-bit encoding
}

// =============================================================================
// NucleotideEncoder tests (k=1 encoding for model input)
// =============================================================================

TEST(NucleotideEncoderTest, BasicEncoding) {
  NucleotideEncoder encoder;

  // Test individual bases
  EXPECT_EQ(encoder.encode_base('A'), NucleotideEncoder::A_TOKEN);
  EXPECT_EQ(encoder.encode_base('C'), NucleotideEncoder::C_TOKEN);
  EXPECT_EQ(encoder.encode_base('G'), NucleotideEncoder::G_TOKEN);
  EXPECT_EQ(encoder.encode_base('T'), NucleotideEncoder::T_TOKEN);

  // Lowercase should work too
  EXPECT_EQ(encoder.encode_base('a'), NucleotideEncoder::A_TOKEN);
  EXPECT_EQ(encoder.encode_base('c'), NucleotideEncoder::C_TOKEN);
  EXPECT_EQ(encoder.encode_base('g'), NucleotideEncoder::G_TOKEN);
  EXPECT_EQ(encoder.encode_base('t'), NucleotideEncoder::T_TOKEN);
}

TEST(NucleotideEncoderTest, NMapsToUNK) {
  NucleotideEncoder encoder;

  // CRITICAL: N should map to UNK_TOKEN (1), NOT A_TOKEN (2)
  // This matches Python BioEnc behavior
  EXPECT_EQ(encoder.encode_base('N'), NucleotideEncoder::UNK_TOKEN);
  EXPECT_EQ(encoder.encode_base('n'), NucleotideEncoder::UNK_TOKEN);

  // Other ambiguous bases should also map to UNK
  EXPECT_EQ(encoder.encode_base('R'), NucleotideEncoder::UNK_TOKEN);
  EXPECT_EQ(encoder.encode_base('Y'), NucleotideEncoder::UNK_TOKEN);
  EXPECT_EQ(encoder.encode_base('X'), NucleotideEncoder::UNK_TOKEN);
}

TEST(NucleotideEncoderTest, SequenceEncoding) {
  NucleotideEncoder encoder;

  std::string seq = "ACGTNACGT";
  std::vector<int64_t> tokens(seq.length());
  size_t n = encoder.encode(seq, tokens.data(), tokens.size());

  EXPECT_EQ(n, 9);

  // Verify: A=2, C=3, G=4, T=5, N=1 (UNK)
  std::vector<int64_t> expected = {2, 3, 4, 5, 1, 2, 3, 4, 5};
  for (size_t i = 0; i < expected.size(); i++) {
    EXPECT_EQ(tokens[i], expected[i]) << "Mismatch at position " << i;
  }
}

TEST(NucleotideEncoderTest, PaddedEncoding) {
  NucleotideEncoder encoder;

  std::string seq = "ACGT";
  std::vector<int64_t> tokens(8); // Padded to 8
  encoder.encode_padded(seq, tokens.data(), 8);

  // First 4 should be encoded nucleotides
  EXPECT_EQ(tokens[0], NucleotideEncoder::A_TOKEN);
  EXPECT_EQ(tokens[1], NucleotideEncoder::C_TOKEN);
  EXPECT_EQ(tokens[2], NucleotideEncoder::G_TOKEN);
  EXPECT_EQ(tokens[3], NucleotideEncoder::T_TOKEN);

  // Remaining should be PAD_TOKEN (0)
  for (size_t i = 4; i < 8; i++) {
    EXPECT_EQ(tokens[i], NucleotideEncoder::PAD_TOKEN)
        << "Position " << i << " should be PAD_TOKEN";
  }
}

TEST(NucleotideEncoderTest, VocabSize) {
  // Verify vocab size matches Python BioEnc k=1 encoding
  EXPECT_EQ(NucleotideEncoder::VOCAB_SIZE, 6);
  EXPECT_EQ(NucleotideEncoder::PAD_TOKEN, 0);
  EXPECT_EQ(NucleotideEncoder::UNK_TOKEN, 1);
  EXPECT_EQ(NucleotideEncoder::A_TOKEN, 2);
  EXPECT_EQ(NucleotideEncoder::C_TOKEN, 3);
  EXPECT_EQ(NucleotideEncoder::G_TOKEN, 4);
  EXPECT_EQ(NucleotideEncoder::T_TOKEN, 5);
}

// The batched next-stop path's chunk plan (host only): segments (sequence,
// strand) of sequences >= 3 bp, grouped by the slot budget and the segment
// cap; the offset tables carry nseg + 1 entries per chunk.
TEST(PlanChunks, GroupsSegmentsByBudget) {
  // lengths 10, 2 (skipped), 7, 30 -> slots 12, -, 9, 30 per strand
  const std::vector<int64_t> off{0, 10, 12, 19, 49};
  std::vector<int32_t> code{99}; // cleared by the plan
  const NextStopPlan p = plan_chunks(off.data(), 4, 30, 100, code);
  ASSERT_EQ(p.chunks.size(), 4u);
  const std::vector<std::tuple<size_t, size_t, size_t, int64_t, int64_t>> want{
      {0, 2, 0, 24, 20},
      {2, 2, 3, 18, 14},
      {4, 1, 6, 30, 30},
      {5, 1, 8, 30, 30}};
  for (size_t c = 0; c < want.size(); ++c) {
    const NextStopChunk &k = p.chunks[c];
    EXPECT_EQ(std::make_tuple(k.seg0, k.nseg, k.tab0, k.slots, k.positions),
              want[c])
        << "chunk " << c;
  }
  EXPECT_EQ(p.slot_off,
            (std::vector<int64_t>{0, 12, 24, 0, 9, 18, 0, 30, 0, 30}));
  EXPECT_EQ(p.pos_off,
            (std::vector<int64_t>{0, 10, 20, 0, 7, 14, 0, 30, 0, 30}));
  EXPECT_EQ(code, (std::vector<int32_t>{0, 1, 4, 5, 6, 7}));
  EXPECT_EQ(p.max_slots, 30);
}

TEST(PlanChunks, SegmentCapEmptyAndOverflow) {
  // segment cap 3: three 5 bp sequences (6 slots per strand) -> 3 + 3
  const std::vector<int64_t> off{0, 5, 10, 15};
  std::vector<int32_t> code;
  const NextStopPlan p = plan_chunks(off.data(), 3, int64_t(1) << 23, 3, code);
  ASSERT_EQ(p.chunks.size(), 2u);
  EXPECT_EQ(p.chunks[0].nseg, 3u);
  EXPECT_EQ(p.chunks[0].slots, 18);
  EXPECT_EQ(p.chunks[1].seg0, 3u);
  EXPECT_EQ(p.chunks[1].tab0, 4u);
  EXPECT_EQ(p.chunks[1].positions, 15);
  EXPECT_EQ(code, (std::vector<int32_t>{0, 1, 2, 3, 4, 5}));

  // nothing >= 3 bp: no chunk, code cleared
  const std::vector<int64_t> tiny{0, 2, 3};
  code = {7};
  const NextStopPlan e = plan_chunks(tiny.data(), 2, 100, 100, code);
  EXPECT_TRUE(e.chunks.empty());
  EXPECT_TRUE(code.empty());
  EXPECT_EQ(e.max_slots, 0);

  // a sequence whose slots overflow int is refused
  const std::vector<int64_t> big{0, int64_t(INT_MAX)};
  EXPECT_THROW(plan_chunks(big.data(), 1, 100, 100, code), std::runtime_error);
}

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}

// The batch encoder's one-pass chunk loop (AVX2 packing of ACGTacgt blocks,
// the LUT elsewhere; the N mask written only for chunks holding a masked
// byte, or lazily) against a per-base reference: packed bytes, mask, exotic
// flags, runs (split at the encoder's 2^18-base chunks), for edge lengths,
// lowercase, U, N runs, IUPAC and arbitrary bytes, across chunk boundaries.
TEST(SequenceEncoderBatch, OnePassMatchesPerBaseReference) {
  std::mt19937 rng(23);
  std::vector<std::string> seqs;
  auto acgt = [&](size_t n, const char *alpha) {
    std::string q(n, 'A');
    for (auto &ch : q)
      ch = alpha[rng() % 4];
    return q;
  };
  for (size_t n : {0, 1, 2, 3, 4, 5, 7, 8, 31, 32, 33, 63, 64, 65, 129})
    seqs.push_back(acgt(n, "ACGT"));
  for (int c = 0; c < 40; ++c)
    seqs.push_back(acgt(rng() % 300, c % 2 ? "acgt" : "AcGt"));
  seqs.push_back(acgt((size_t{1} << 18) * 2 + 3, "ACGT"));  // clean, 3 chunks
  std::string big = acgt((size_t{1} << 18) + 1001, "ACGT"); // masked chunk
  for (size_t i = 5000; i < 5300; ++i)
    big[i] = 'N';
  big[(size_t{1} << 18) - 1] = 'n'; // a run at a chunk end ...
  big[size_t{1} << 18] = 'n';       // ... and the next chunk's start
  seqs.push_back(big);
  for (int c = 0; c < 30; ++c) { // sprinkled bytes
    std::string q = acgt(1 + rng() % 5000, "ACGT");
    for (int k = 0; k < 4; ++k) {
      const size_t a = rng() % q.size();
      const char pick[] = {'U', 'u', 'N', 'n', 'R', 'y', '-', '*', 'Q', 'a'};
      q[a] = (c % 5 == 4) ? static_cast<char>(rng() % 256) : pick[rng() % 10];
    }
    seqs.push_back(q);
  }
  std::vector<std::string_view> v(seqs.begin(), seqs.end());
  const int64_t total = SequenceEncoder::total_bases(v);
  ASSERT_GT(total, int64_t{1} << 16); // the parallel path

  auto cls = [](unsigned char c) -> uint8_t {
    switch (c) {
    case 'A':
    case 'C':
    case 'G':
    case 'T':
    case 'a':
    case 'c':
    case 'g':
    case 't':
      return 0;
    case 'U':
    case 'u':
      return 4;
    case 'N':
    case 'n':
      return 1;
    default:
      return 2 | 4;
    }
  };
  std::vector<uint8_t> ref_packed(SequenceEncoder::packed_size(total), 0),
      ref_mask(total), ref_exotic(v.size(), 0);
  MaskRuns ref_runs;
  int64_t g = 0;
  for (size_t s = 0; s < v.size(); ++s) {
    for (size_t i = 0; i < v[s].size(); ++i, ++g) {
      const unsigned char c = static_cast<unsigned char>(v[s][i]);
      ref_packed[g / 4] |=
          static_cast<uint8_t>(SequenceEncoder::encode_base(static_cast<char>(
                                   c == 'U' || c == 'u' ? 'T' : c))
                               << ((3 - g % 4) * 2));
      ref_mask[g] = cls(c) & 3;
      if (cls(c) & 4)
        ref_exotic[s] = 1;
    }
    const int64_t off = g - static_cast<int64_t>(v[s].size());
    for (size_t c0 = 0; c0 < v[s].size(); c0 += size_t{1} << 18) {
      const size_t c1 = std::min(v[s].size(), c0 + (size_t{1} << 18));
      for (size_t i = c0; i < c1;) {
        const uint8_t m = ref_mask[off + i];
        size_t j = i + 1;
        if (m)
          while (j < c1 && ref_mask[off + j] == m)
            ++j;
        if (m) {
          ref_runs.start.push_back(off + static_cast<int64_t>(i));
          ref_runs.len.push_back(static_cast<int32_t>(j - i));
          ref_runs.cls.push_back(m);
        }
        i = j;
      }
    }
  }

  SequenceEncoder enc;
  for (bool lazy : {false, true})
    for (size_t max_runs : {size_t{100000}, size_t{3}}) {
      SCOPED_TRACE(::testing::Message()
                   << "lazy " << lazy << " max_runs " << max_runs);
      std::vector<uint8_t> packed(ref_packed.size() + 1, 0xAB), nm(total, 0x77),
          ex(v.size(), 9);
      std::vector<int64_t> offs(v.size() + 1);
      int64_t tot = 0;
      bool any = false;
      MaskRuns runs;
      enc.encode_batch_into(v, packed.data(), offs.data(), nm.data(), tot,
                            ex.data(), &any, &runs, max_runs, lazy);
      EXPECT_EQ(tot, total);
      EXPECT_EQ(packed.back(), 0xAB); // nothing past packed_size
      packed.pop_back();
      EXPECT_EQ(packed, ref_packed);
      EXPECT_EQ(ex, ref_exotic);
      EXPECT_TRUE(any);
      ASSERT_EQ(runs.valid, max_runs > 3);
      if (runs.valid) {
        EXPECT_EQ(runs.start, ref_runs.start);
        EXPECT_EQ(runs.len, ref_runs.len);
        EXPECT_EQ(runs.cls, ref_runs.cls);
      }
      if (lazy && runs.valid)
        SequenceEncoder::fill_mask_from_runs(runs, nm.data(), nm.size());
      EXPECT_EQ(nm, ref_mask);
      // no mask: the same packed bytes
      std::vector<uint8_t> packed2(ref_packed.size(), 0xCD);
      enc.encode_batch_into(v, packed2.data(), offs.data(), nullptr, tot);
      EXPECT_EQ(packed2, ref_packed);
    }
}
