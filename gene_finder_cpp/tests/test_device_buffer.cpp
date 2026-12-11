// DeviceBuffer / PinnedBuffer growth policies and ownership
// (dgf/device_buffer.hpp).
#include "dgf/device_buffer.hpp"

#include <gtest/gtest.h>

#include <utility>

#include "test_gpu.hpp"

using namespace dgf;

TEST(DeviceBufferGrowth, Policies) {
  EXPECT_EQ(growth::exact(10, 100), 10u);
  EXPECT_EQ(growth::by_half(10, 100), 150u);
  EXPECT_EQ(growth::by_half(200, 100), 200u);
  EXPECT_EQ(growth::doubling(10, 100), 200u);
  EXPECT_EQ(growth::doubling(300, 100), 300u);
  EXPECT_EQ(growth::request_plus_quarter(100, 1000), 125u);
  EXPECT_EQ(growth::request_plus_half(100, 1000), 150u);
}

TEST(DeviceBuffer, GrowKeepsPolicyAndOwnership) {
  DGF_REQUIRE_GPU();
  DeviceBuffer<int> b;
  EXPECT_FALSE(b);
  EXPECT_EQ(b.capacity(), 0u);
  EXPECT_TRUE(b.grow(10, growth::exact));
  EXPECT_EQ(b.capacity(), 10u);
  EXPECT_FALSE(b.grow(10, growth::doubling)); // fits: no reallocation
  EXPECT_TRUE(b.grow(11, growth::doubling));
  EXPECT_EQ(b.capacity(), 20u);
  EXPECT_TRUE(b.try_grow(25, growth::by_half));
  EXPECT_EQ(b.capacity(), 30u);
  DeviceBuffer<int> c = std::move(b);
  EXPECT_FALSE(b);
  EXPECT_EQ(b.capacity(), 0u);
  EXPECT_TRUE(c);
  EXPECT_EQ(c.capacity(), 30u);
  c.allocate(5); // exact, even when smaller
  EXPECT_EQ(c.capacity(), 5u);
  c.reset();
  EXPECT_FALSE(c);
  EXPECT_EQ(c.capacity(), 0u);
}

TEST(DeviceBuffer, FailedGrowLeavesEmptyBuffer) {
  DGF_REQUIRE_GPU();
  DeviceBuffer<char> b;
  b.allocate(16);
  const size_t huge = size_t(1) << 50; // 1 PiB: cannot be allocated
  EXPECT_FALSE(b.try_grow(huge, growth::exact));
  EXPECT_FALSE(b);
  EXPECT_EQ(b.capacity(), 0u);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess); // try_grow cleared it
  b.allocate(16);
  EXPECT_THROW(b.grow(huge, growth::exact), std::runtime_error);
  EXPECT_FALSE(b);
  EXPECT_EQ(b.capacity(), 0u);
  (void)cudaGetLastError();
  EXPECT_TRUE(b.grow(8, growth::exact)); // the next call regrows
  EXPECT_EQ(b.capacity(), 8u);
}

TEST(DeviceBuffer, GraveyardKeepsReplacedBuffers) {
  DGF_REQUIRE_GPU();
  Graveyard g;
  DeviceBuffer<float> d;
  PinnedBuffer<float> h;
  d.grow(4, growth::exact, g);
  h.grow(4, growth::exact, g);
  EXPECT_TRUE(g.empty()); // nothing replaced yet
  float *old_h = h.data();
  old_h[0] = 1.5f;
  d.grow(5, growth::exact, g);
  h.grow(5, growth::exact, g);
  EXPECT_FALSE(g.empty());
  EXPECT_EQ(old_h[0], 1.5f); // still alive in the graveyard
  EXPECT_NE(h.data(), old_h);
  g.clear();
  EXPECT_TRUE(g.empty());
  EXPECT_EQ(h.capacity(), 5u);
}

TEST(CudaStreamEvent, CreateMoveReset) {
  DGF_REQUIRE_GPU();
  CudaStream s;
  EXPECT_FALSE(s);
  s.create(cudaStreamNonBlocking);
  EXPECT_TRUE(s);
  CudaEvent e;
  e.create(cudaEventDisableTiming);
  ASSERT_EQ(cudaEventRecord(e, s), cudaSuccess);
  CudaStream s2 = std::move(s);
  EXPECT_FALSE(s);
  EXPECT_TRUE(s2);
  ASSERT_EQ(cudaStreamSynchronize(s2), cudaSuccess);
  EXPECT_EQ(cudaEventQuery(e), cudaSuccess);
  s2.reset();
  EXPECT_FALSE(s2);
}
