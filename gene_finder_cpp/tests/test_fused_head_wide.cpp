// Wide fused fusion network (src/fused_head_wide.cu) against a double-
// precision CPU reference of the same computation (export_single_pass.
// write_fused_head's DGFW layout): start pool from the tables -> fp16
// start_preproj; both head_proj layers (fp16 inputs and weights); feature_proj
// + ReLU; LayerNorm; 96 -> 48 -> 2 MLP. The kernels accumulate in fp32, so
// the logits must match to fp32 rounding (plus the one fp16 rounding of
// start_preproj, which the reference applies too).
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "dgf/device_buffer.hpp"
#include "fused_head_wide.hpp"
#include "test_gpu.hpp"

namespace {

constexpr int F = 32, D1 = 96, D2 = 48, NF = 4;

struct Geo {
  int C, H, hb;
};

std::vector<double> reference(const Geo &g, const std::vector<float> &w,
                              const std::vector<__half> &w16,
                              const std::vector<__half> &up,
                              const std::vector<int64_t> &xs,
                              const std::vector<float> &fv, int n) {
  const int C = g.C, H = g.H, hb = g.hb, S = (hb + 2) / 3, K = H * C,
            Z = 2 * C + F;
  const float *p = w.data();
  auto take = [&](size_t k) {
    const float *r = p;
    p += k;
    return r;
  };
  const float *R = take(512 * C), *POS = take(S * C), *T1 = take(512 * H),
              *T2 = take(S * H), *HU_B = take(C), *HS_B = take(C),
              *FP_W = take(F * NF), *FP_B = take(F), *LN_G = take(Z),
              *LN_B = take(Z), *W1T = take(Z * D1), *B1 = take(D1),
              *W2T = take(D1 * D2), *B2 = take(D2), *W3T = take(D2 * 2),
              *B3 = take(2);
  const __half *HU_W = w16.data(), *HS_W = HU_W + C * K;
  std::vector<double> out(2 * n);
  for (int q = 0; q < n; ++q) {
    auto tok = [&](int i) { return i < hb ? int(xs[q * hb + i]) : 0; };
    std::vector<float> sp(K, 0.f); // start_preproj, rounded to fp16
    for (int h = 0; h < H; ++h) {
      std::vector<double> a(S);
      std::vector<int> tri(S);
      double mx = -INFINITY, sum = 0.0;
      for (int s = 0; s < S; ++s) {
        tri[s] = tok(3 * s) * 64 + tok(3 * s + 1) * 8 + tok(3 * s + 2);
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
        sp[h * C + c] = __half2float(__float2half(float(v)));
      }
    }
    std::vector<double> z(Z);
    for (int c = 0; c < C; ++c) {
      double u = HU_B[c], s = HS_B[c];
      for (int k = 0; k < K; ++k) {
        u += double(__half2float(HU_W[c * K + k])) *
             __half2float(up[size_t(q) * K + k]);
        s += double(__half2float(HS_W[c * K + k])) * sp[k];
      }
      z[c] = u;
      z[C + c] = s;
    }
    for (int k = 0; k < F; ++k) {
      double v = FP_B[k];
      for (int i = 0; i < NF; ++i)
        v += double(FP_W[k * NF + i]) * fv[q * NF + i];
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
        v += double(W1T[k * D1 + j]) * z[k];
      h1[j] = std::max(v, 0.0);
    }
    for (int m = 0; m < D2; ++m) {
      double v = B2[m];
      for (int j = 0; j < D1; ++j)
        v += double(W2T[j * D2 + m]) * h1[j];
      h2[m] = std::max(v, 0.0);
    }
    for (int r = 0; r < 2; ++r) {
      double v = B3[r];
      for (int m = 0; m < D2; ++m)
        v += double(W3T[m * 2 + r]) * h2[m];
      out[2 * q + r] = v;
    }
  }
  return out;
}

void check_geometry(const Geo &g) {
  ASSERT_TRUE(dgf::fusedheadw::supported(g.C, g.H, g.hb));
  std::mt19937 rng(5 + g.C * 3 + g.hb);
  std::uniform_real_distribution<float> u(-0.3f, 0.3f), pos(0.f, 1.f);
  std::uniform_int_distribution<int> base(1, 5);
  const int n = 1500, K = g.H * g.C;
  std::vector<float> w(dgf::fusedheadw::f32_count(g.C, g.H, g.hb));
  for (auto &x : w)
    x = u(rng);
  std::vector<__half> w16(dgf::fusedheadw::f16_count(g.C, g.H));
  for (auto &x : w16)
    x = __float2half(u(rng) * 0.3f);
  std::vector<__half> up(static_cast<size_t>(n) * K);
  for (auto &x : up)
    x = __float2half(pos(rng) * 1.5f);
  std::vector<int64_t> xs(static_cast<size_t>(n) * g.hb);
  for (int q = 0; q < n; ++q)
    for (int i = 0; i < g.hb; ++i)
      xs[q * g.hb + i] =
          (q < 150 && i < g.hb / 2) || (q >= 150 && q < 156) ? 0 : base(rng);
  std::vector<float> fv(static_cast<size_t>(n) * NF);
  for (auto &x : fv)
    x = pos(rng);
  dgf::DeviceBuffer<float> d_w, d_fv, d_z, d_logits;
  dgf::DeviceBuffer<__half> d_w16, d_up, d_sp;
  dgf::DeviceBuffer<int64_t> d_xs;
  d_w.allocate(w.size());
  d_w16.allocate(w16.size());
  d_up.allocate(up.size());
  d_xs.allocate(xs.size());
  d_fv.allocate(fv.size());
  d_sp.allocate(static_cast<size_t>(n) * K);
  d_z.allocate(dgf::fusedheadw::z_rows(n) * 2 * g.C);
  d_logits.allocate(2 * static_cast<size_t>(n));
  CHECK_CUDA_TEST(
      cudaMemcpy(d_w.data(), w.data(), w.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA_TEST(cudaMemcpy(d_w16.data(), w16.data(), w16.size() * 2,
                             cudaMemcpyHostToDevice));
  CHECK_CUDA_TEST(cudaMemcpy(d_up.data(), up.data(), up.size() * 2,
                             cudaMemcpyHostToDevice));
  CHECK_CUDA_TEST(cudaMemcpy(d_xs.data(), xs.data(), xs.size() * 8,
                             cudaMemcpyHostToDevice));
  CHECK_CUDA_TEST(cudaMemcpy(d_fv.data(), fv.data(), fv.size() * 4,
                             cudaMemcpyHostToDevice));
  ASSERT_TRUE(dgf::fusedheadw::launch(
      g.C, g.H, g.hb, d_up.data(), d_xs.data(), d_fv.data(), n, d_w.data(),
      d_w16.data(), d_sp.data(), d_z.data(), d_logits.data(), nullptr));
  CHECK_CUDA_TEST(cudaDeviceSynchronize());
  std::vector<float> logits(2 * static_cast<size_t>(n));
  CHECK_CUDA_TEST(cudaMemcpy(logits.data(), d_logits.data(), logits.size() * 4,
                             cudaMemcpyDeviceToHost));
  const std::vector<double> ref = reference(g, w, w16, up, xs, fv, n);
  double worst = 0.0;
  for (size_t i = 0; i < logits.size(); ++i)
    worst = std::max(worst, std::abs(double(logits[i]) - ref[i]) /
                                (1e-4 + 1e-4 * std::abs(ref[i])));
  EXPECT_LE(worst, 1.0) << "C=" << g.C << " H=" << g.H << " hb=" << g.hb;
}

} // namespace

TEST(FusedHeadWide, MatchesReference) {
  DGF_REQUIRE_GPU();
  for (const Geo &g : {Geo{128, 8, 60}, Geo{48, 8, 60}, Geo{32, 8, 60},
                       Geo{64, 4, 30}, Geo{96, 4, 16}})
    check_geometry(g);
}

TEST(FusedHeadWide, RejectsUnsupportedGeometry) {
  EXPECT_FALSE(dgf::fusedheadw::supported(16, 8, 16)); // the narrow kernel's
  EXPECT_FALSE(dgf::fusedheadw::supported(40, 8, 60));
  EXPECT_FALSE(dgf::fusedheadw::supported(128, 2, 60));
  EXPECT_FALSE(dgf::fusedheadw::supported(128, 8, 99));
}
