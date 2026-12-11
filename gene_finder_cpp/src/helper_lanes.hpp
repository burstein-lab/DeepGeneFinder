// Private: a small pool of persistent helper threads (InferencePipeline's
// single-pass unit prep).
#ifndef DGF_SRC_HELPER_LANES_HPP
#define DGF_SRC_HELPER_LANES_HPP

#include <condition_variable>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

namespace dgf {

/**
 * Persistent helper threads ("lanes") for the single-pass per-unit prep: a
 * lane keeps its thread, and so its OpenMP thread pool, across units, genomes
 * and the warm-up (a fresh std::async thread would build a new pool for
 * every unit's parallel token encode / sort).
 */
class HelperLanes {
public:
  explicit HelperLanes(int n) {
    try {
      start(n);
    } catch (...) {
      shutdown(); // a failed std::thread: join the lanes already running
      throw;
    }
  }
  ~HelperLanes() { shutdown(); }
  HelperLanes(const HelperLanes &) = delete;
  HelperLanes &operator=(const HelperLanes &) = delete;
  // Run f() on lane `lane % n` (FIFO per lane).
  template <class F>
  auto submit(size_t lane, F f) -> std::future<decltype(f())> {
    using R = decltype(f());
    auto task = std::make_shared<std::packaged_task<R()>>(std::move(f));
    std::future<R> fut = task->get_future();
    Lane &l = *lanes_[lane % lanes_.size()];
    {
      std::lock_guard<std::mutex> lk(l.mu);
      l.q.push([task] { (*task)(); });
    }
    l.cv.notify_one();
    return fut;
  }

private:
  struct Lane {
    std::mutex mu;
    std::condition_variable cv;
    std::queue<std::function<void()>> q;
    bool stop = false;
    std::thread th;
  };
  std::vector<std::unique_ptr<Lane>> lanes_;

  void start(int n) {
    for (int i = 0; i < n; ++i) {
      lanes_.push_back(std::make_unique<Lane>());
      Lane *l = lanes_.back().get();
      l->th = std::thread([l] {
        for (;;) {
          std::function<void()> job;
          {
            std::unique_lock<std::mutex> lk(l->mu);
            l->cv.wait(lk, [l] { return l->stop || !l->q.empty(); });
            if (l->q.empty())
              return;
            job = std::move(l->q.front());
            l->q.pop();
          }
          job();
        }
      });
    }
  }
  void shutdown() noexcept {
    for (auto &l : lanes_) {
      {
        std::lock_guard<std::mutex> lk(l->mu);
        l->stop = true;
      }
      l->cv.notify_one();
    }
    for (auto &l : lanes_)
      if (l->th.joinable())
        l->th.join();
    lanes_.clear();
  }
};

} // namespace dgf

#endif // DGF_SRC_HELPER_LANES_HPP
