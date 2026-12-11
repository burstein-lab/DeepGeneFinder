#ifndef DGF_DEVICE_BUFFER_HPP
#define DGF_DEVICE_BUFFER_HPP

// RAII owners for CUDA memory, streams and events.
//
// DeviceBuffer<T> (cudaMalloc) and PinnedBuffer<T> (pinned_host_alloc) are
// move-only and grow on demand with an explicit growth policy, so every call
// site keeps its exact allocation sizes. Growth frees the old buffer first and
// sets the capacity only once the new allocation succeeded (a throwing or
// failed allocation leaves an empty buffer of capacity 0; the next call
// regrows). A Graveyard keeps replaced buffers alive instead of freeing them
// (cudaFree / cudaFreeHost synchronise the whole device) until clear().
// CudaStream / CudaEvent own a stream / an event.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

#include "dgf/cuda_utils.hpp"

namespace dgf {

/// Pinned host memory (src/pinned_host.cpp): cudaMallocHost for small buffers;
/// large ones are mapped, first-touched in parallel and pinned with
/// cudaHostRegister.
cudaError_t pinned_host_alloc(void **p, size_t bytes);
/// Frees what pinned_host_alloc returned.
void pinned_host_free(void *p);

/// Growth policies: the new capacity (elements) for a request of n elements
/// over a buffer of capacity cap (called only when n > cap).
namespace growth {
/// Exactly the request.
inline size_t exact(size_t n, size_t) { return n; }
/// At least 1.5x the old capacity.
inline size_t by_half(size_t n, size_t cap) {
  return std::max(n, cap + cap / 2);
}
/// At least 2x the old capacity.
inline size_t doubling(size_t n, size_t cap) { return std::max(n, 2 * cap); }
/// The request + 25 % (whatever the old capacity).
inline size_t request_plus_quarter(size_t n, size_t) { return n + n / 4; }
/// The request + 50 % (whatever the old capacity).
inline size_t request_plus_half(size_t n, size_t) { return n + n / 2; }
} // namespace growth

/// The smallest capacity of a group of buffers grown together (a group whose
/// growth threw part-way then regrows on the next call).
template <typename... B> size_t min_capacity(const B &...b) {
  return std::min({b.capacity()...});
}

/// Replaced buffers kept alive until clear() (or destruction): the caller
/// frees them once no queued work can still read them.
class Graveyard {
public:
  Graveyard() = default;
  ~Graveyard() { clear(); }
  Graveyard(const Graveyard &) = delete;
  Graveyard &operator=(const Graveyard &) = delete;

  void bury_device(void *p) {
    if (p)
      dev_.push_back(p);
  }
  void bury_host(void *p) {
    if (p)
      host_.push_back(p);
  }
  bool empty() const { return dev_.empty() && host_.empty(); }
  /// Free every buried buffer (cudaFree / pinned_host_free).
  void clear() noexcept {
    for (void *p : dev_)
      cudaFree(p);
    for (void *p : host_)
      pinned_host_free(p);
    dev_.clear();
    host_.clear();
  }

private:
  std::vector<void *> dev_, host_;
};

namespace detail {
struct DeviceAlloc {
  static cudaError_t alloc(void **p, size_t bytes) {
    return cudaMalloc(p, bytes);
  }
  static void free(void *p) { cudaFree(p); }
  static void bury(Graveyard &g, void *p) { g.bury_device(p); }
};
struct PinnedAlloc {
  static cudaError_t alloc(void **p, size_t bytes) {
    return pinned_host_alloc(p, bytes);
  }
  static void free(void *p) { pinned_host_free(p); }
  static void bury(Graveyard &g, void *p) { g.bury_host(p); }
};

template <typename T, typename A> class CudaBuffer {
public:
  CudaBuffer() = default;
  ~CudaBuffer() { reset(); }
  CudaBuffer(const CudaBuffer &) = delete;
  CudaBuffer &operator=(const CudaBuffer &) = delete;
  CudaBuffer(CudaBuffer &&o) noexcept
      : p_(std::exchange(o.p_, nullptr)), cap_(std::exchange(o.cap_, 0)) {}
  CudaBuffer &operator=(CudaBuffer &&o) noexcept {
    if (this != &o) {
      reset();
      p_ = std::exchange(o.p_, nullptr);
      cap_ = std::exchange(o.cap_, 0);
    }
    return *this;
  }

  T *data() const { return p_; }
  /// Capacity in elements (0 when empty).
  size_t capacity() const { return cap_; }
  explicit operator bool() const { return p_ != nullptr; }

  /// Free the buffer (capacity 0).
  void reset() noexcept {
    if (p_)
      A::free(p_);
    p_ = nullptr;
    cap_ = 0;
  }

  /// Exactly n elements (reallocated even if the capacity suffices). Throws.
  void allocate(size_t n) {
    reset();
    alloc_or_throw(n);
  }

  /// Ensure capacity >= n: free the old buffer, then allocate policy(n, cap)
  /// elements. Throws on failure (the buffer is then empty). Returns true if
  /// it reallocated.
  template <typename P> bool grow(size_t n, P policy) {
    if (n <= cap_)
      return false;
    const size_t c = policy(n, cap_);
    reset();
    alloc_or_throw(c);
    return true;
  }
  /// grow(), with the old buffer moved to `g` instead of freed.
  template <typename P> bool grow(size_t n, P policy, Graveyard &g) {
    if (n <= cap_)
      return false;
    const size_t c = policy(n, cap_);
    A::bury(g, p_);
    p_ = nullptr;
    cap_ = 0;
    alloc_or_throw(c);
    return true;
  }
  /// grow() that fails softly: false (and an empty buffer) on an allocation
  /// failure, with the CUDA error cleared. True if the capacity suffices.
  template <typename P> bool try_grow(size_t n, P policy) noexcept {
    if (n <= cap_)
      return true;
    const size_t c = policy(n, cap_);
    reset();
    void *v = nullptr;
    if (A::alloc(&v, c * sizeof(T)) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    p_ = static_cast<T *>(v);
    cap_ = c;
    return true;
  }

protected:
  void alloc_or_throw(size_t c) {
    void *v = nullptr;
    CHECK_CUDA(A::alloc(&v, c * sizeof(T)));
    p_ = static_cast<T *>(v);
    cap_ = c;
  }
  T *p_ = nullptr;
  size_t cap_ = 0;
};
} // namespace detail

/// Device memory (cudaMalloc), move-only, with an explicit growth policy.
template <typename T>
using DeviceBuffer = detail::CudaBuffer<T, detail::DeviceAlloc>;

/// Pinned host memory (pinned_host_alloc), move-only, with an explicit growth
/// policy.
template <typename T>
using PinnedBuffer = detail::CudaBuffer<T, detail::PinnedAlloc>;

/// Owns a CUDA stream (destroyed after a synchronise).
class CudaStream {
public:
  CudaStream() = default;
  ~CudaStream() { reset(); }
  CudaStream(const CudaStream &) = delete;
  CudaStream &operator=(const CudaStream &) = delete;
  CudaStream(CudaStream &&o) noexcept : s_(std::exchange(o.s_, nullptr)) {}
  CudaStream &operator=(CudaStream &&o) noexcept {
    if (this != &o) {
      reset();
      s_ = std::exchange(o.s_, nullptr);
    }
    return *this;
  }

  /// Create the stream (throws). `flags`: cudaStreamDefault or
  /// cudaStreamNonBlocking.
  void create(unsigned flags = cudaStreamDefault) {
    reset();
    cudaStream_t s = nullptr;
    CHECK_CUDA(flags == cudaStreamDefault
                   ? cudaStreamCreate(&s)
                   : cudaStreamCreateWithFlags(&s, flags));
    s_ = s;
  }
  /// create() that reports failure instead of throwing.
  bool try_create(unsigned flags = cudaStreamDefault) noexcept {
    reset();
    cudaStream_t s = nullptr;
    if ((flags == cudaStreamDefault
             ? cudaStreamCreate(&s)
             : cudaStreamCreateWithFlags(&s, flags)) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    s_ = s;
    return true;
  }
  void reset() noexcept {
    if (s_) {
      cudaStreamSynchronize(s_);
      cudaStreamDestroy(s_);
    }
    s_ = nullptr;
  }
  cudaStream_t get() const { return s_; }
  operator cudaStream_t() const { return s_; }
  explicit operator bool() const { return s_ != nullptr; }

private:
  cudaStream_t s_ = nullptr;
};

/// Owns a CUDA event.
class CudaEvent {
public:
  CudaEvent() = default;
  ~CudaEvent() { reset(); }
  CudaEvent(const CudaEvent &) = delete;
  CudaEvent &operator=(const CudaEvent &) = delete;
  CudaEvent(CudaEvent &&o) noexcept : e_(std::exchange(o.e_, nullptr)) {}
  CudaEvent &operator=(CudaEvent &&o) noexcept {
    if (this != &o) {
      reset();
      e_ = std::exchange(o.e_, nullptr);
    }
    return *this;
  }

  /// Create the event (throws). `flags`: e.g. cudaEventDisableTiming.
  void create(unsigned flags = cudaEventDefault) {
    reset();
    cudaEvent_t e = nullptr;
    CHECK_CUDA(cudaEventCreateWithFlags(&e, flags));
    e_ = e;
  }
  /// create() that reports failure instead of throwing.
  bool try_create(unsigned flags = cudaEventDefault) noexcept {
    reset();
    cudaEvent_t e = nullptr;
    if (cudaEventCreateWithFlags(&e, flags) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    e_ = e;
    return true;
  }
  void reset() noexcept {
    if (e_)
      cudaEventDestroy(e_);
    e_ = nullptr;
  }
  cudaEvent_t get() const { return e_; }
  operator cudaEvent_t() const { return e_; }
  explicit operator bool() const { return e_ != nullptr; }

private:
  cudaEvent_t e_ = nullptr;
};

} // namespace dgf

#endif // DGF_DEVICE_BUFFER_HPP
