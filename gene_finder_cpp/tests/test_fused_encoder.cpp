// Fused narrow encoder (src/fused_encoder.cu) against a double-precision CPU
// reference of the segment-masked encoder: three k=7 conv blocks (dilations
// 1, 4, 16; ReLU, then + residual: a one-hot projection in block 0, identity
// after), block 0 / 1 outputs zeroed at sentinel tokens, zero padding outside
// the buffer. The kernel computes in fp32 and stores fp16, so every row must
// match to fp16 rounding.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "codon_index.cuh"
#include "dgf/device_buffer.hpp"
#include "dgf/sequence_encoder.hpp"
#include "fused_encoder.hpp"
#include "single_pass_kernels.hpp"
#include "test_gpu.hpp"

namespace {

constexpr int K = 7, kSentinel = 7;
constexpr int kDil[3] = {1, 4, 16};

// weights as the sidecar file lays them out: W0 [8][K][C] | P0 [8][C] |
// W1 [K][C][C] | W2 [K][C][C] ([tap][in][out])
std::vector<float> random_weights(int C, std::mt19937 &rng) {
  std::uniform_real_distribution<float> u(-0.5f, 0.5f);
  std::vector<float> w(dgf::fusedenc::weight_count(C));
  for (auto &x : w)
    x = u(rng);
  // the pad token 0 and the sentinel 7 have zero rows (as the folded export)
  for (int t : {0, 7}) {
    for (int k = 0; k < K; ++k)
      for (int o = 0; o < C; ++o)
        w[(t * K + k) * C + o] = 0.f;
    for (int o = 0; o < C; ++o)
      w[8 * K * C + t * C + o] = 0.f;
  }
  return w;
}

std::vector<double> reference(const std::vector<int32_t> &tok,
                              const std::vector<float> &w, int C) {
  const long L = static_cast<long>(tok.size());
  const float *W0 = w.data(), *P0 = W0 + 8 * K * C, *W1 = P0 + 8 * C,
              *W2 = W1 + K * C * C;
  std::vector<double> h0(L * C, 0.0), h1(L * C, 0.0), h2(L * C, 0.0);
  for (long q = 0; q < L; ++q) {
    if (tok[q] == kSentinel)
      continue;
    for (int o = 0; o < C; ++o) {
      double a = 0.0;
      for (int k = 0; k < K; ++k) {
        const long x = q + (k - 3) * kDil[0];
        if (x >= 0 && x < L)
          a += W0[(tok[x] * K + k) * C + o];
      }
      h0[q * C + o] = std::max(a, 0.0) + P0[tok[q] * C + o];
    }
  }
  auto block = [&](const std::vector<double> &in, std::vector<double> &out,
                   const float *W, int d, bool mask) {
    for (long q = 0; q < L; ++q) {
      if (mask && tok[q] == kSentinel)
        continue;
      for (int o = 0; o < C; ++o) {
        double a = 0.0;
        for (int k = 0; k < K; ++k) {
          const long x = q + (k - 3) * d;
          if (x < 0 || x >= L)
            continue;
          for (int i = 0; i < C; ++i)
            a += W[(k * C + i) * C + o] * in[x * C + i];
        }
        out[q * C + o] = std::max(a, 0.0) + in[q * C + o];
      }
    }
  };
  block(h0, h1, W1, kDil[1], true);
  block(h1, h2, W2, kDil[2], false);
  return h2;
}

// [gap][w][gap][w]...[gap] with windows of every awkward size: 1-7 bp, a
// window across several kernel tiles, one at the buffer end without a gap
std::vector<int32_t> packed_tokens(std::mt19937 &rng) {
  std::uniform_int_distribution<int> base(1, 5);
  std::vector<int32_t> t(48, kSentinel);
  for (int n : {1, 2, 7, 60, 500, 1023, 1024, 1025, 3000, 2600, 9}) {
    for (int i = 0; i < n; ++i)
      t.push_back(i == n / 2 ? 0 : base(rng)); // a pad token inside
    t.insert(t.end(), 48, kSentinel);
  }
  for (int i = 0; i < 700; ++i)
    t.push_back(base(rng));
  return t;
}

void check_width(int C) {
  std::mt19937 rng(1234 + C);
  const std::vector<float> w = random_weights(C, rng);
  const std::vector<int32_t> tok = packed_tokens(rng);
  const long L = static_cast<long>(tok.size());
  dgf::DeviceBuffer<float> dw;
  dgf::DeviceBuffer<int32_t> dt;
  dgf::DeviceBuffer<__half> dout;
  dw.allocate(w.size());
  dt.allocate(tok.size());
  dout.allocate(static_cast<size_t>(L) * C);
  CHECK_CUDA_TEST(cudaMemcpy(dw.data(), w.data(), w.size() * sizeof(float),
                             cudaMemcpyHostToDevice));
  CHECK_CUDA_TEST(cudaMemcpy(dt.data(), tok.data(),
                             tok.size() * sizeof(int32_t),
                             cudaMemcpyHostToDevice));
  ASSERT_TRUE(dgf::fusedenc::launch(C, dt.data(), L, kSentinel, dw.data(),
                                    dout.data(), nullptr));
  CHECK_CUDA_TEST(cudaGetLastError());
  std::vector<__half> got(static_cast<size_t>(L) * C);
  CHECK_CUDA_TEST(cudaMemcpy(got.data(), dout.data(),
                             got.size() * sizeof(__half),
                             cudaMemcpyDeviceToHost));
  const std::vector<double> ref = reference(tok, w, C);
  long bad = 0;
  double worst = 0.0;
  for (long q = 0; q < L; ++q) {
    if (tok[q] == kSentinel)
      continue; // gap rows: not read by the unpack
    for (int o = 0; o < C; ++o) {
      const double r = ref[q * C + o], g = __half2float(got[q * C + o]);
      const double tol = 1e-3 * std::max(1.0, std::fabs(r));
      worst = std::max(worst, std::fabs(g - r));
      bad += std::fabs(g - r) > tol;
    }
  }
  EXPECT_EQ(bad, 0) << "C=" << C << ": worst |d| " << worst;
}

class FusedEncoder : public dgf_test::GpuTest {};

TEST_F(FusedEncoder, MatchesReferenceC4) { check_width(4); }
TEST_F(FusedEncoder, MatchesReferenceC8) { check_width(8); }
TEST_F(FusedEncoder, MatchesReferenceC16) { check_width(16); }

// launch_packed == masked_pack_tokens + launch + masked_unpack_project, bit for
// bit (map rows and A rows; rows outside the windows' valid ranges untouched):
// window tables with long and very short windows (so some tiles hold more
// windows than the per-tile staging and search the global table), valid
// ranges inside the windows (halo rows not written) and an unwritten map row
// between contigs.
void check_packed(int C, int H, unsigned seed) {
  std::mt19937 rng(seed);
  const std::vector<float> w = random_weights(C, rng);
  std::uniform_real_distribution<float> u(-0.5f, 0.5f);
  std::vector<float> wa(static_cast<size_t>(H) * C);
  for (auto &x : wa)
    x = u(rng);
  // (a gap below the encoder's reach is fine here: both paths compute the
  // same thing; small gaps put > 16 windows into every tile of a short run)
  const int G = 16, halo = 40;
  std::vector<int> src, dst, len, dst2, len2, row2;
  int acc = G, tok_n = 0, rows = 0;
  std::uniform_int_distribution<int> shortlen(1, 10), longlen(200, 9000);
  for (int k = 0; k < 400; ++k) {
    const int l = (k % 50 < 30) ? shortlen(rng) : longlen(rng);
    // the valid rows: [a, b) of the window, minus up to `halo` each side
    const int a = std::min(l, static_cast<int>(rng() % halo));
    const int bb = std::max(a, l - static_cast<int>(rng() % halo));
    src.push_back(tok_n);
    dst.push_back(acc);
    len.push_back(l);
    dst2.push_back(acc + a);
    len2.push_back(bb - a);
    row2.push_back(rows);
    rows += bb - a + 1; // + one map row nobody writes
    tok_n += l;
    acc += l + G;
  }
  const int total = acc, nw = static_cast<int>(src.size());
  std::vector<signed char> tok(tok_n);
  std::uniform_int_distribution<int> base(1, 5);
  for (auto &t : tok)
    t = static_cast<signed char>(base(rng));
  std::vector<int32_t> tok32(tok.begin(), tok.end());
  std::vector<int> tab;
  for (const auto *v : {&src, &dst, &len, &dst2, &len2, &row2})
    tab.insert(tab.end(), v->begin(), v->end());
  dgf::DeviceBuffer<float> dw, dwa, dA1, dA2;
  dgf::DeviceBuffer<int32_t> dt32, dpack;
  dgf::DeviceBuffer<signed char> dt8;
  dgf::DeviceBuffer<int> dtab;
  dgf::DeviceBuffer<__half> dout, dm1, dm2;
  dw.allocate(w.size());
  dwa.allocate(wa.size());
  dt32.allocate(tok32.size());
  dt8.allocate(tok.size());
  dpack.allocate(total);
  dtab.allocate(tab.size());
  dout.allocate(static_cast<size_t>(total) * C);
  dm1.allocate(static_cast<size_t>(rows) * C);
  dm2.allocate(static_cast<size_t>(rows) * C);
  dA1.allocate(static_cast<size_t>(rows) * H);
  dA2.allocate(static_cast<size_t>(rows) * H);
  CHECK_CUDA_TEST(
      cudaMemcpy(dw.data(), w.data(), w.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA_TEST(
      cudaMemcpy(dwa.data(), wa.data(), wa.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA_TEST(cudaMemcpy(dt32.data(), tok32.data(), tok32.size() * 4,
                             cudaMemcpyHostToDevice));
  CHECK_CUDA_TEST(
      cudaMemcpy(dt8.data(), tok.data(), tok.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA_TEST(cudaMemcpy(dtab.data(), tab.data(), tab.size() * 4,
                             cudaMemcpyHostToDevice));
  const size_t n_map = static_cast<size_t>(rows) * C,
               n_a = static_cast<size_t>(rows) * H;
  for (auto *m : {&dm1, &dm2})
    CHECK_CUDA_TEST(cudaMemset(m->data(), 0x5a, n_map * sizeof(__half)));
  for (auto *a : {&dA1, &dA2})
    CHECK_CUDA_TEST(cudaMemset(a->data(), 0x5a, n_a * sizeof(float)));
  const int *t = dtab.data();
  // the three-pass path
  dgf::masked_pack_tokens(dt32.data(), t, t + nw, t + 2 * nw, nw, total,
                          kSentinel, dpack.data(), nullptr);
  ASSERT_TRUE(dgf::fusedenc::launch(C, dpack.data(), total, kSentinel,
                                    dw.data(), dout.data(), nullptr));
  ASSERT_TRUE(dgf::masked_unpack_project(
      dout.data(), t + 3 * nw, t + 4 * nw, t + 5 * nw, nw, total, C, H,
      dwa.data(), dm1.data(), dA1.data(), nullptr));
  // one pass
  dgf::fusedenc::Packed pk;
  pk.tok = dt8.data();
  pk.src = t;
  pk.dst = t + nw;
  pk.len = t + 2 * nw;
  pk.dst2 = t + 3 * nw;
  pk.len2 = t + 4 * nw;
  pk.row2 = t + 5 * nw;
  pk.nwin = nw;
  std::copy(wa.begin(), wa.end(), pk.W_attn);
  pk.map = dm2.data();
  pk.A = dA2.data();
  ASSERT_TRUE(dgf::fusedenc::launch_packed(C, H, pk, total, kSentinel,
                                           dw.data(), nullptr));
  CHECK_CUDA_TEST(cudaDeviceSynchronize());
  std::vector<uint16_t> m1(n_map), m2(n_map);
  std::vector<uint32_t> a1(n_a), a2(n_a);
  CHECK_CUDA_TEST(
      cudaMemcpy(m1.data(), dm1.data(), m1.size() * 2, cudaMemcpyDeviceToHost));
  CHECK_CUDA_TEST(
      cudaMemcpy(m2.data(), dm2.data(), m2.size() * 2, cudaMemcpyDeviceToHost));
  CHECK_CUDA_TEST(
      cudaMemcpy(a1.data(), dA1.data(), a1.size() * 4, cudaMemcpyDeviceToHost));
  CHECK_CUDA_TEST(
      cudaMemcpy(a2.data(), dA2.data(), a2.size() * 4, cudaMemcpyDeviceToHost));
  EXPECT_TRUE(m1 == m2) << "C=" << C << " H=" << H << ": map rows differ";
  EXPECT_TRUE(a1 == a2) << "C=" << C << " H=" << H << ": A rows differ";
}

TEST_F(FusedEncoder, PackedEqualsThreePasses) {
  for (int C : {4, 8, 16})
    for (int H : {4, 8})
      check_packed(C, H, 900u + C * 10 + H);
}

TEST_F(FusedEncoder, PackedRejectsUnsupportedGeometry) {
  dgf::fusedenc::Packed pk;
  pk.nwin = 1;
  EXPECT_FALSE(
      dgf::fusedenc::launch_packed(32, 4, pk, 10, kSentinel, nullptr, nullptr));
  EXPECT_FALSE(
      dgf::fusedenc::launch_packed(4, 2, pk, 10, kSentinel, nullptr, nullptr));
  EXPECT_TRUE(dgf::fusedenc::launch_packed(4, 4, pk, 0, kSentinel, nullptr,
                                           nullptr)); // empty batch
}

// build_unit_tokens (the single-pass units' strand tokens from the 2-bit
// sequence + N mask on the device) == the host k=1 tokens of each contig's
// strand (NucleotideEncoder; reverse = encode of the complement of the
// reversed bytes), for every byte value, contigs starting mid-byte, packed
// in any order; and without a mask when every byte is ACGTU.
void check_unit_tokens(bool exotic) {
  std::mt19937 rng(exotic ? 11 : 12);
  std::string alphabet = "ACGTUacgtu";
  if (exotic)
    for (int c = 1; c < 256; ++c)
      if (c != '\n' && c != '\r')
        alphabet.push_back(static_cast<char>(c));
  std::vector<std::string> seqs;
  for (int len : {1, 2, 3, 4, 5, 7, 9, 64, 333, 1000, 4097})
    for (int r = 0; r < 3; ++r) {
      std::string q(len, 'A');
      for (auto &c : q)
        c = alphabet[rng() % alphabet.size()];
      if (exotic && r == 1) // runs of N
        for (int i = 0; i < len; i += 7)
          q[i] = 'N';
      seqs.push_back(q);
    }
  std::vector<std::string_view> views(seqs.begin(), seqs.end());
  const int64_t total = dgf::SequenceEncoder::total_bases(views);
  std::vector<uint8_t> packed(dgf::SequenceEncoder::packed_size(total) + 8),
      mask(total);
  std::vector<int64_t> offs(seqs.size() + 1);
  int64_t tot = 0;
  bool any = false;
  dgf::SequenceEncoder().encode_batch_into(views, packed.data(), offs.data(),
                                           mask.data(), tot, nullptr, &any);
  ASSERT_EQ(any, exotic);
  dgf::DeviceBuffer<uint8_t> dp, dm;
  dp.allocate(packed.size());
  dm.allocate(mask.size());
  CHECK_CUDA_TEST(cudaMemcpy(dp.data(), packed.data(), packed.size(),
                             cudaMemcpyHostToDevice));
  CHECK_CUDA_TEST(
      cudaMemcpy(dm.data(), mask.data(), mask.size(), cudaMemcpyHostToDevice));
  // a unit: every contig on both strands, in a shuffled order
  std::vector<std::pair<int, bool>> unit;
  for (int k = 0; k < static_cast<int>(seqs.size()); ++k)
    for (bool fwd : {true, false})
      unit.push_back({k, fwd});
  std::shuffle(unit.begin(), unit.end(), rng);
  const dgf::NucleotideEncoder ne;
  std::vector<signed char> want;
  const int G = static_cast<int>(unit.size());
  std::vector<int64_t> tab(3 * G);
  for (int g = 0; g < G; ++g) {
    const std::string &q = seqs[unit[g].first];
    const int L = static_cast<int>(q.size());
    tab[g] = offs[unit[g].first];
    tab[G + g] = static_cast<int64_t>(want.size());
    tab[2 * G + g] = 2 * static_cast<int64_t>(L) + (unit[g].second ? 1 : 0);
    for (int i = 0; i < L; ++i)
      want.push_back(static_cast<signed char>(
          unit[g].second
              ? ne.encode_base(q[i])
              : ne.encode_base(dgf::detail::complement_base(q[L - 1 - i]))));
  }
  const int L = static_cast<int>(want.size());
  dgf::DeviceBuffer<int64_t> dtab;
  dgf::DeviceBuffer<signed char> dout;
  dtab.allocate(tab.size());
  dout.allocate(want.size());
  CHECK_CUDA_TEST(cudaMemcpy(dtab.data(), tab.data(), tab.size() * 8,
                             cudaMemcpyHostToDevice));
  dgf::build_unit_tokens(dp.data(), any ? dm.data() : nullptr, dtab.data(), G,
                         L, dout.data(), nullptr);
  CHECK_CUDA_TEST(cudaDeviceSynchronize());
  std::vector<signed char> got(want.size());
  CHECK_CUDA_TEST(
      cudaMemcpy(got.data(), dout.data(), got.size(), cudaMemcpyDeviceToHost));
  EXPECT_TRUE(got == want) << (exotic ? "all bytes" : "ACGTU only");
}

TEST_F(FusedEncoder, UnitTokensMatchHostEncoder) {
  check_unit_tokens(true);
  check_unit_tokens(false);
}

// project_rows_f16 over row intervals (the rows the pool reads) == the full
// projection on those rows, bit for bit; the other rows are not written.
TEST_F(FusedEncoder, ProjectionOverIntervalsMatchesFull) {
  for (int H : {4, 8}) {
    const int C = 128, rows = 5000;
    std::mt19937 rng(40 + H);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    std::vector<__half> map(static_cast<size_t>(rows) * C);
    for (auto &x : map)
      x = __float2half(u(rng));
    std::vector<float> W(static_cast<size_t>(H) * C);
    for (auto &x : W)
      x = u(rng);
    std::vector<int> lo, pre{0};
    for (int a = 3; a < rows;) {
      const int len = 1 + static_cast<int>(rng() % 300);
      const int b = std::min(rows, a + len);
      lo.push_back(a);
      pre.push_back(pre.back() + (b - a));
      a = b + 1 + static_cast<int>(rng() % 200);
    }
    dgf::DeviceBuffer<__half> dmap;
    dgf::DeviceBuffer<float> dW, dfull, dsel;
    dgf::DeviceBuffer<int> div;
    dmap.allocate(map.size());
    dW.allocate(W.size());
    dfull.allocate(static_cast<size_t>(rows) * H);
    dsel.allocate(static_cast<size_t>(rows) * H);
    div.allocate(lo.size() + pre.size());
    CHECK_CUDA_TEST(cudaMemcpy(dmap.data(), map.data(), map.size() * 2,
                               cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(
        cudaMemcpy(dW.data(), W.data(), W.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(div.data(), lo.data(), lo.size() * 4,
                               cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(div.data() + lo.size(), pre.data(),
                               pre.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(
        cudaMemset(dsel.data(), 0x7f, static_cast<size_t>(rows) * H * 4));
    ASSERT_TRUE(dgf::project_rows_f16(dmap.data(), rows, C, H, dW.data(),
                                      dfull.data(), nullptr));
    ASSERT_TRUE(dgf::project_rows_f16(
        dmap.data(), pre.back(), C, H, dW.data(), dsel.data(), nullptr,
        div.data(), div.data() + lo.size(), static_cast<int>(lo.size())));
    CHECK_CUDA_TEST(cudaDeviceSynchronize());
    std::vector<uint32_t> full(static_cast<size_t>(rows) * H),
        sel(static_cast<size_t>(rows) * H);
    CHECK_CUDA_TEST(cudaMemcpy(full.data(), dfull.data(), full.size() * 4,
                               cudaMemcpyDeviceToHost));
    CHECK_CUDA_TEST(cudaMemcpy(sel.data(), dsel.data(), sel.size() * 4,
                               cudaMemcpyDeviceToHost));
    std::vector<char> in(rows, 0);
    for (size_t k = 0; k < lo.size(); ++k)
      for (int r = lo[k]; r < lo[k] + (pre[k + 1] - pre[k]); ++r)
        in[r] = 1;
    long bad = 0, touched = 0;
    for (int r = 0; r < rows; ++r)
      for (int h = 0; h < H; ++h) {
        const size_t i = static_cast<size_t>(r) * H + h;
        if (in[r])
          bad += sel[i] != full[i];
        else
          touched += sel[i] != 0x7f7f7f7fu;
      }
    EXPECT_EQ(bad, 0) << "H=" << H;
    EXPECT_EQ(touched, 0) << "H=" << H;
  }
}

TEST_F(FusedEncoder, RejectsOtherWidthsAndEmptyInput) {
  EXPECT_FALSE(dgf::fusedenc::launch(32, nullptr, 10, kSentinel, nullptr,
                                     nullptr, nullptr));
  EXPECT_TRUE(dgf::fusedenc::launch(4, nullptr, 0, kSentinel, nullptr, nullptr,
                                    nullptr));
}

} // namespace

// Codon-GC features (codon_gc_features_prefix, the bit-word prefix by
// default) against the per-ORF count: for residues j = 0..2 of the ORF start,
// the GC tokens (3 / 4) and positions of that residue in [max(lo, 0), min(hi,
// L)); fv = gc / max(cnt, 1), then log(max(len, 1)). Unit lengths around the
// 32-position words, ORFs past either end and empty ones.
TEST_F(FusedEncoder, CodonGcFeaturesMatchDirectCounts) {
  std::mt19937 rng(77);
  for (int L : {1, 5, 31, 32, 33, 64, 95, 96, 97, 1000, 4096, 100003}) {
    std::vector<signed char> tok(L);
    for (auto &t : tok)
      t = static_cast<signed char>(rng() % 6);
    const int n = 3000, nf = 4;
    std::vector<int> st(n), sp(n);
    for (int k = 0; k < n; ++k) {
      const int a = static_cast<int>(rng() % (L + 40)) - 20;
      const int len = static_cast<int>(rng() % 400) - 3;
      st[k] = a;
      sp[k] = a + len;
    }
    st[0] = 0, sp[0] = L; // the whole unit
    st[1] = L - 1, sp[1] = L + 7;
    dgf::DeviceBuffer<signed char> dtok;
    dgf::DeviceBuffer<int> dst, dsp;
    dgf::DeviceBuffer<float> dfv;
    dgf::DeviceBuffer<char> scratch;
    dtok.allocate(L);
    dst.allocate(n);
    dsp.allocate(n);
    dfv.allocate(static_cast<size_t>(n) * nf);
    const size_t sb = dgf::gc_prefix_scratch_bytes(L);
    scratch.allocate(sb);
    CHECK_CUDA_TEST(
        cudaMemcpy(dtok.data(), tok.data(), L, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(
        cudaMemcpy(dst.data(), st.data(), n * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(
        cudaMemcpy(dsp.data(), sp.data(), n * 4, cudaMemcpyHostToDevice));
    dgf::codon_gc_features_prefix(dst.data(), dsp.data(), dtok.data(), n, nf, L,
                                  dfv.data(), scratch.data(), sb, nullptr);
    std::vector<float> fv(static_cast<size_t>(n) * nf);
    CHECK_CUDA_TEST(cudaMemcpy(fv.data(), dfv.data(), fv.size() * 4,
                               cudaMemcpyDeviceToHost));
    for (int k = 0; k < n; ++k) {
      const int lo = st[k], hi = sp[k];
      const int clo = std::max(lo, 0), chi = std::min(hi, L);
      for (int j = 0; j < 3; ++j) {
        const int r = ((lo + j) % 3 + 3) % 3;
        int gc = 0, cnt = 0;
        for (int i = clo; i < chi; ++i)
          if (i % 3 == r) {
            ++cnt;
            gc += (tok[i] == 3 || tok[i] == 4);
          }
        const float want =
            static_cast<float>(gc) / static_cast<float>(std::max(cnt, 1));
        ASSERT_EQ(fv[static_cast<size_t>(k) * nf + j], want)
            << "L " << L << " orf " << k << " j " << j;
      }
      EXPECT_NEAR(fv[static_cast<size_t>(k) * nf + 3],
                  std::log(static_cast<float>(std::max(hi - lo, 1))), 1e-5f);
    }
  }
}
