// Private to the partial-gene translation units (src/partial_genes*.cpp):
// the includes they share and their small file-local helpers. Those files
// are compiled with -ffp-contract=off (CMakeLists.txt), and so is every
// helper here: no multiply-add is fused into an FMA, so every double
// expression rounds exactly like numpy, which the bit-exact parity check
// requires.
#ifndef DGF_SRC_PARTIAL_GENES_INTERNAL_HPP
#define DGF_SRC_PARTIAL_GENES_INTERNAL_HPP

#include "dgf/config.hpp"
#include "dgf/partial_genes.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#include <nlohmann/json.hpp>

#ifdef DGF_WITH_ZLIB
#include <zlib.h>
#endif
#include "log.hpp"
#include "omp_budget.hpp"
#include "profiling.hpp"

namespace dgf {
namespace partial {

using json = nlohmann::json;

inline uint8_t comp_code(uint8_t c) { return c < 4 ? 3 - c : 4; }

} // namespace partial
} // namespace dgf

#endif // DGF_SRC_PARTIAL_GENES_INTERNAL_HPP
