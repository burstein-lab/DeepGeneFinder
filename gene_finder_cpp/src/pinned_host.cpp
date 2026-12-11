// Pinned host memory for PinnedBuffer / Graveyard
// (include/dgf/device_buffer.hpp).
//
// cudaMallocHost spends almost all of its time populating fresh pages one fault
// at a time on the calling thread. Large buffers are therefore mapped
// anonymously, first-touched by up to 16 threads and then pinned with
// cudaHostRegister. The memory is the same kind (page-locked, portable,
// zero-filled), so nothing downstream changes. (No transparent huge pages:
// with the common defrag=madvise setting a fault on a fragmented machine
// compacts synchronously and stalls.) Small buffers and a failed map /
// registration keep cudaMallocHost.
#include "dgf/device_buffer.hpp"

#include <sys/mman.h>

#include <algorithm>
#include <mutex>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <vector>

namespace dgf {

namespace {

constexpr size_t kMinMappedBytes = 16u << 20; // smaller: cudaMallocHost
constexpr size_t kTouchSlice = 8u << 20;      // bytes per first-touch task

std::mutex g_mu;
std::unordered_map<void *, size_t> &mapped() { // pointer -> mapped length
  static std::unordered_map<void *, size_t> m;
  return m;
}

void first_touch(char *p, size_t bytes) {
  const size_t page = 4096;
  const size_t n_slices = (bytes + kTouchSlice - 1) / kTouchSlice;
  const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
  const size_t n_thr = std::min<size_t>({16, hw, n_slices});
  auto work = [&](size_t t) {
    for (size_t s = t; s < n_slices; s += n_thr) {
      const size_t lo = s * kTouchSlice, hi = std::min(bytes, lo + kTouchSlice);
      for (size_t i = lo; i < hi; i += page)
        p[i] = 0;
    }
  };
  std::vector<std::thread> pool;
  size_t started = 1; // slice set 0 is this thread's
  try {
    for (size_t t = 1; t < n_thr; ++t) {
      pool.emplace_back(work, t);
      started = t + 1;
    }
  } catch (const std::system_error &) {
    // no thread to spare: this thread touches the remaining slice sets
  }
  work(0);
  for (size_t t = started; t < n_thr; ++t)
    work(t);
  for (auto &th : pool)
    th.join();
}

} // namespace

cudaError_t pinned_host_alloc(void **p, size_t bytes) {
  if (bytes < kMinMappedBytes)
    return cudaMallocHost(p, bytes);
  void *m = mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                 MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (m == MAP_FAILED)
    return cudaMallocHost(p, bytes);
  first_touch(static_cast<char *>(m), bytes);
  if (cudaHostRegister(m, bytes, cudaHostRegisterPortable) != cudaSuccess) {
    (void)cudaGetLastError();
    munmap(m, bytes);
    return cudaMallocHost(p, bytes);
  }
  {
    std::lock_guard<std::mutex> lk(g_mu);
    mapped()[m] = bytes;
  }
  *p = m;
  return cudaSuccess;
}

void pinned_host_free(void *p) {
  if (!p)
    return;
  size_t bytes = 0;
  {
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = mapped().find(p);
    if (it != mapped().end()) {
      bytes = it->second;
      mapped().erase(it);
    }
  }
  if (bytes == 0) {
    cudaFreeHost(p);
    return;
  }
  cudaHostUnregister(p);
  munmap(p, bytes);
}

} // namespace dgf
