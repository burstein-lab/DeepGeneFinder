// Private: the per-thread OpenMP team budget, shared by the pipeline and the
// post-processing worker.
#ifndef DGF_SRC_OMP_BUDGET_HPP
#define DGF_SRC_OMP_BUDGET_HPP

#include <algorithm>

#ifdef DGF_WITH_OPENMP
#include <omp.h>
#endif

namespace dgf {

// OpenMP team size of the calling thread (thread-local ICV; dgf_infer caps it
// to max_threads / pipelines on each pipeline thread). A new std::thread
// starts from the process default, i.e. a full machine-wide team, so helper
// threads capture the spawning (or submitting) thread's budget and adopt it.
inline int omp_budget() {
#ifdef DGF_WITH_OPENMP
  return omp_get_max_threads();
#else
  return 1;
#endif
}
// The calling thread's index in its OpenMP team, and the team's size (0 and 1
// outside a parallel region or in builds without OpenMP), so one loop body
// serves both builds.
inline int omp_thread() {
#ifdef DGF_WITH_OPENMP
  return omp_get_thread_num();
#else
  return 0;
#endif
}
inline int omp_team() {
#ifdef DGF_WITH_OPENMP
  return omp_get_num_threads();
#else
  return 1;
#endif
}
inline void omp_adopt(int budget) {
#ifdef DGF_WITH_OPENMP
  omp_set_num_threads(std::max(1, budget));
#else
  (void)budget;
#endif
}

} // namespace dgf

#endif // DGF_SRC_OMP_BUDGET_HPP
