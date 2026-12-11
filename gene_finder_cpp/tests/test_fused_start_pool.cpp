// Fused start-tower pool (src/fused_start_pool.cu) against a double-precision
// CPU reference of the same computation (export_single_pass.
// start_pool_tables): per codon s, fs = R[codon] + POS[s];
// logits T1[codon][h] + T2[s][h], masked (first token of the codon = pad)
// softmax over the codons per head (all-masked -> zero weights); output
// sum_s w[s][h] fs[s][c], head-major, fp16. The kernel computes in fp32 and
// rounds once to fp16.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "dgf/device_buffer.hpp"
#include "fused_start_pool.hpp"
#include "test_gpu.hpp"

namespace {

struct Geo {
  int C, H, hb;
};

std::vector<double> reference(const Geo &g, const std::vector<float> &w,
                              const std::vector<int64_t> &xs, int n) {
  const int C = g.C, H = g.H, hb = g.hb, S = (hb + 2) / 3;
  const float *R = w.data(), *POS = R + 512 * C, *T1 = POS + S * C,
              *T2 = T1 + 512 * H;
  std::vector<double> out(static_cast<size_t>(n) * H * C, 0.0);
  for (int q = 0; q < n; ++q) {
    auto tok = [&](int i) { return i < hb ? int(xs[q * hb + i]) : 0; };
    std::vector<int> tri(S);
    for (int s = 0; s < S; ++s)
      tri[s] = tok(3 * s) * 64 + tok(3 * s + 1) * 8 + tok(3 * s + 2);
    for (int h = 0; h < H; ++h) {
      std::vector<double> a(S);
      double mx = -INFINITY, sum = 0.0;
      for (int s = 0; s < S; ++s) {
        a[s] = double(T1[tri[s] * H + h]) + T2[s * H + h];
        if (tok(3 * s) != 0)
          mx = std::max(mx, a[s]);
      }
      for (int s = 0; s < S; ++s) {
        a[s] = tok(3 * s) != 0 ? std::exp(a[s] - mx) : 0.0;
        sum += a[s];
      }
      for (int c = 0; c < C; ++c) {
        double v = 0.0;
        for (int s = 0; s < S; ++s)
          v += (sum > 0 ? a[s] / sum : 0.0) *
               (double(R[tri[s] * C + c]) + POS[s * C + c]);
        out[(static_cast<size_t>(q) * H + h) * C + c] = v;
      }
    }
  }
  return out;
}

void check_geometry(const Geo &g) {
  ASSERT_TRUE(dgf::startpool::supported(g.C, g.H, g.hb));
  const int S = (g.hb + 2) / 3, n = 2000, HC = g.H * g.C;
  std::mt19937 rng(91 + g.C * 7 + g.hb);
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  std::uniform_int_distribution<int> base(1, 5);
  std::vector<float> w(dgf::startpool::weight_count(g.C, g.H, S));
  for (auto &x : w)
    x = u(rng);
  std::vector<int64_t> xs(static_cast<size_t>(n) * g.hb);
  for (int q = 0; q < n; ++q)
    for (int i = 0; i < g.hb; ++i)
      // rows 0-199: left-padded windows (contig edge); 200-209: all padding
      xs[q * g.hb + i] =
          (q < 200 && i < g.hb / 2) || (q >= 200 && q < 210) ? 0 : base(rng);
  dgf::DeviceBuffer<float> d_w;
  dgf::DeviceBuffer<int64_t> d_xs;
  dgf::DeviceBuffer<__half> d_out;
  d_w.allocate(w.size());
  d_xs.allocate(xs.size());
  d_out.allocate(static_cast<size_t>(n) * HC);
  CHECK_CUDA_TEST(cudaMemcpy(d_w.data(), w.data(), w.size() * sizeof(float),
                             cudaMemcpyHostToDevice));
  CHECK_CUDA_TEST(cudaMemcpy(d_xs.data(), xs.data(),
                             xs.size() * sizeof(int64_t),
                             cudaMemcpyHostToDevice));
  ASSERT_TRUE(dgf::startpool::launch(g.C, g.H, g.hb, d_xs.data(), n, d_w.data(),
                                     d_out.data(), nullptr));
  CHECK_CUDA_TEST(cudaDeviceSynchronize());
  std::vector<__half> out(static_cast<size_t>(n) * HC);
  CHECK_CUDA_TEST(cudaMemcpy(out.data(), d_out.data(),
                             out.size() * sizeof(__half),
                             cudaMemcpyDeviceToHost));
  const std::vector<double> ref = reference(g, w, xs, n);
  double worst = 0.0;
  for (size_t i = 0; i < out.size(); ++i) {
    const double d = std::abs(double(__half2float(out[i])) - ref[i]);
    // one fp16 rounding of the output (+ fp32 accumulation)
    worst = std::max(worst, d / (std::abs(ref[i]) * 1e-3 + 1e-4));
  }
  EXPECT_LE(worst, 1.0) << "C=" << g.C << " H=" << g.H << " hb=" << g.hb;
  for (int q = 200; q < 210; ++q) // all padding: zero weights -> zeros
    for (int i = 0; i < HC; ++i)
      EXPECT_EQ(__half2float(out[static_cast<size_t>(q) * HC + i]), 0.f);
}

} // namespace

TEST(FusedStartPool, MatchesReference) {
  DGF_REQUIRE_GPU();
  for (const Geo &g : {Geo{128, 8, 60}, Geo{48, 8, 60}, Geo{32, 8, 60},
                       Geo{16, 8, 16}, Geo{8, 4, 8}, Geo{100, 4, 20}})
    check_geometry(g);
}

TEST(FusedStartPool, RejectsUnsupportedGeometry) {
  EXPECT_FALSE(dgf::startpool::supported(129, 8, 60));
  EXPECT_FALSE(dgf::startpool::supported(128, 2, 60));
  EXPECT_FALSE(dgf::startpool::supported(128, 8, 97));
  EXPECT_FALSE(dgf::startpool::launch(64, 1, 60, nullptr, 10, nullptr, nullptr,
                                      nullptr));
}
