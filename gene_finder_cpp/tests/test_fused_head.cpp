// Fused fusion network (src/fused_head.cu) against a double-precision CPU
// reference of the same computation (export_single_pass.write_fused_head's
// layout): up head_proj; start tower (folded k3 s3 conv + ReLU, positional
// add, masked multi-head attention pool, head_proj); feature_proj + ReLU;
// LayerNorm; 96 -> 48 -> 2 MLP. The kernel computes in fp32, so the logits
// must match to fp32 rounding.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "dgf/device_buffer.hpp"
#include "fused_head.hpp"
#include "test_gpu.hpp"

namespace {

constexpr int F = 32, D1 = 96, D2 = 48, NF = 4;

struct Geo {
  int C, H, hb;
};

std::vector<double> reference(const Geo &g, const std::vector<float> &w,
                              const std::vector<__half> &up,
                              const std::vector<int64_t> &xs,
                              const std::vector<float> &fv, int n) {
  const int C = g.C, H = g.H, hb = g.hb, S = (hb + 2) / 3, HC = H * C,
            Z = 2 * C + F;
  const float *p = w.data();
  auto take = [&](int k) {
    const float *r = p;
    p += k;
    return r;
  };
  const float *HU_W = take(C * HC), *HU_B = take(C), *SW = take(8 * 3 * C),
              *POS = take(S * C), *AT_W = take(H * C), *AT_B = take(H),
              *HS_W = take(C * HC), *HS_B = take(C), *FP_W = take(F * NF),
              *FP_B = take(F), *LN_G = take(Z), *LN_B = take(Z),
              *W1 = take(D1 * Z), *B1 = take(D1), *W2 = take(D2 * D1),
              *B2 = take(D2), *W3 = take(2 * D2), *B3 = take(2);
  std::vector<double> out(2 * n);
  for (int q = 0; q < n; ++q) {
    std::vector<double> z(Z, 0.0), fs(S * C, 0.0);
    for (int c = 0; c < C; ++c) {
      double v = HU_B[c];
      for (int j = 0; j < HC; ++j)
        v += HU_W[c * HC + j] * double(__half2float(up[q * HC + j]));
      z[c] = v;
    }
    auto tok = [&](int i) { return i < hb ? int(xs[q * hb + i]) : 0; };
    for (int s = 0; s < S; ++s)
      for (int o = 0; o < C; ++o) {
        double v = 0.0;
        for (int t = 0; t < 3; ++t)
          v += SW[(tok(3 * s + t) * 3 + t) * C + o];
        fs[s * C + o] = std::max(v, 0.0) + POS[s * C + o];
      }
    for (int c = 0; c < C; ++c)
      z[C + c] = HS_B[c];
    for (int h = 0; h < H; ++h) {
      std::vector<double> a(S);
      double mx = -INFINITY, sum = 0.0;
      for (int s = 0; s < S; ++s) {
        double v = AT_B[h];
        for (int o = 0; o < C; ++o)
          v += AT_W[h * C + o] * fs[s * C + o];
        a[s] = v;
        if (tok(3 * s) != 0)
          mx = std::max(mx, v);
      }
      for (int s = 0; s < S; ++s) {
        a[s] = tok(3 * s) != 0 ? std::exp(a[s] - mx) : 0.0;
        sum += a[s];
      }
      for (int o = 0; o < C; ++o) {
        double pv = 0.0;
        for (int s = 0; s < S; ++s)
          pv += (sum > 0 ? a[s] / sum : 0.0) * fs[s * C + o];
        for (int c = 0; c < C; ++c)
          z[C + c] += HS_W[c * HC + h * C + o] * pv;
      }
    }
    for (int k = 0; k < F; ++k) {
      double v = FP_B[k];
      for (int i = 0; i < NF; ++i)
        v += FP_W[k * NF + i] * double(fv[q * NF + i]);
      z[2 * C + k] = std::max(v, 0.0);
    }
    double mean = 0.0, var = 0.0;
    for (double v : z)
      mean += v;
    mean /= Z;
    for (double v : z)
      var += (v - mean) * (v - mean);
    const double rstd = 1.0 / std::sqrt(var / Z + 1e-5);
    for (int k = 0; k < Z; ++k)
      z[k] = (z[k] - mean) * rstd * LN_G[k] + LN_B[k];
    std::vector<double> h1(D1), h2(D2);
    for (int j = 0; j < D1; ++j) {
      double v = B1[j];
      for (int k = 0; k < Z; ++k)
        v += W1[j * Z + k] * z[k];
      h1[j] = std::max(v, 0.0);
    }
    for (int m = 0; m < D2; ++m) {
      double v = B2[m];
      for (int j = 0; j < D1; ++j)
        v += W2[m * D1 + j] * h1[j];
      h2[m] = std::max(v, 0.0);
    }
    for (int r = 0; r < 2; ++r) {
      double v = B3[r];
      for (int m = 0; m < D2; ++m)
        v += W3[r * D2 + m] * h2[m];
      out[2 * q + r] = v;
    }
  }
  return out;
}

void check_geometry(const Geo &g) {
  std::mt19937 rng(77 + g.C * 10 + g.hb);
  std::uniform_real_distribution<float> u(-0.4f, 0.4f), pos(0.f, 1.f);
  std::uniform_int_distribution<int> base(1, 5);
  const int n = 3000, HC = g.H * g.C;
  std::vector<float> w(dgf::fusedhead::weight_count(g.C, g.H, g.hb));
  for (auto &x : w)
    x = u(rng);
  std::vector<__half> up(static_cast<size_t>(n) * HC);
  for (auto &x : up)
    x = __float2half(u(rng) * 2.f);
  std::vector<int64_t> xs(static_cast<size_t>(n) * g.hb);
  for (int q = 0; q < n; ++q)
    for (int i = 0; i < g.hb; ++i)
      // rows 0-299: left-padded windows (contig edge); 300-309: all padding
      xs[q * g.hb + i] =
          (q < 300 && i < g.hb / 2) || (q >= 300 && q < 310) ? 0 : base(rng);
  std::vector<float> fv(static_cast<size_t>(n) * NF);
  for (auto &x : fv)
    x = pos(rng);
  dgf::DeviceBuffer<float> dw, dfv, dl;
  dgf::DeviceBuffer<__half> dup;
  dgf::DeviceBuffer<int64_t> dxs;
  dw.allocate(w.size());
  dfv.allocate(fv.size());
  dl.allocate(2 * static_cast<size_t>(n));
  dup.allocate(up.size());
  dxs.allocate(xs.size());
  CHECK_CUDA_TEST(
      cudaMemcpy(dw.data(), w.data(), w.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA_TEST(
      cudaMemcpy(dfv.data(), fv.data(), fv.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA_TEST(
      cudaMemcpy(dup.data(), up.data(), up.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA_TEST(
      cudaMemcpy(dxs.data(), xs.data(), xs.size() * 8, cudaMemcpyHostToDevice));
  ASSERT_TRUE(dgf::fusedhead::launch(g.C, g.H, g.hb, dup.data(), dxs.data(),
                                     dfv.data(), n, dw.data(), dl.data(),
                                     nullptr));
  CHECK_CUDA_TEST(cudaGetLastError());
  std::vector<float> got(2 * static_cast<size_t>(n));
  CHECK_CUDA_TEST(cudaMemcpy(got.data(), dl.data(), got.size() * 4,
                             cudaMemcpyDeviceToHost));
  const std::vector<double> ref = reference(g, w, up, xs, fv, n);
  double worst = 0.0;
  for (size_t i = 0; i < got.size(); ++i)
    worst = std::max(worst, std::fabs(got[i] - ref[i]) /
                                std::max(1.0, std::fabs(ref[i])));
  EXPECT_LT(worst, 1e-4) << "C=" << g.C << " H=" << g.H << " head=" << g.hb;
}

class FusedHead : public dgf_test::GpuTest {};

TEST_F(FusedHead, MatchesReference) {
  for (const Geo &g :
       {Geo{4, 4, 8}, Geo{8, 8, 8}, Geo{8, 8, 16}, Geo{16, 8, 16}})
    check_geometry(g);
}

TEST_F(FusedHead, SupportedGeometriesOnly) {
  EXPECT_TRUE(dgf::fusedhead::supported(4, 4, 8));
  EXPECT_FALSE(dgf::fusedhead::supported(128, 8, 60));
  EXPECT_FALSE(dgf::fusedhead::launch(128, 8, 60, nullptr, nullptr, nullptr, 10,
                                      nullptr, nullptr, nullptr));
}

} // namespace
