// The weighted-interval-scheduling dynamic program shared by the engine's
// apply_wis (post_processing.cpp) and the partial-gene module's keep0 / WIS
// (partial_genes.cpp), so the two cannot drift apart.
#ifndef DGF_SRC_WIS_CORE_HPP
#define DGF_SRC_WIS_CORE_HPP

#include <algorithm>
#include <cstdint>
#include <vector>

namespace dgf {
namespace detail {

// One group sorted ascending by (gmax, gmin): keeps a maximum-weight set of
// rows in which each kept row's gmax lies at most `budget` past the next kept
// row's gmin. emit(i) is called for every kept row i (sorted index, in
// descending order). Mirrors the Python reference (numpy searchsorted +
// backtrack); an exact weight tie drops the row (strict >). j_arr / dp /
// take are scratch (resized here).
template <typename Emit>
void wis_dp_sorted(const std::vector<int> &gmin, const std::vector<int> &gmax,
                   const std::vector<double> &w, int budget,
                   std::vector<int> &j_arr, std::vector<double> &dp,
                   std::vector<uint8_t> &take, Emit emit) {
  const int m = static_cast<int>(gmin.size());
  if (m == 0)
    return;
  // j_arr[i] = largest j < i with gmax[j] <= gmin[i] + budget
  // (numpy searchsorted(side='right') - 1).
  j_arr.resize(m);
  for (int i = 0; i < m; i++) {
    const long long thr =
        static_cast<long long>(gmin[i]) + static_cast<long long>(budget);
    auto it = std::upper_bound(gmax.begin(), gmax.end(), thr);
    j_arr[i] = std::min(static_cast<int>(it - gmax.begin()) - 1, i - 1);
  }
  dp.assign(m, 0.0);
  take.assign(m, 0);
  for (int i = 0; i < m; i++) {
    const int j = j_arr[i];
    const double with_i = w[i] + (j >= 0 ? dp[j] : 0.0);
    const double without_i = i > 0 ? dp[i - 1] : 0.0;
    if (with_i > without_i) {
      dp[i] = with_i;
      take[i] = 1;
    } else {
      dp[i] = without_i;
    }
  }
  for (int i = m - 1; i >= 0;) {
    if (take[i]) {
      emit(i);
      i = j_arr[i];
    } else {
      i -= 1;
    }
  }
}

} // namespace detail
} // namespace dgf

#endif // DGF_SRC_WIS_CORE_HPP
