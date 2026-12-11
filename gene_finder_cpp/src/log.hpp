// The library's diagnostics on stderr, in one format: warnings as
// "[DGF] WARNING: <message>", profiling lines as "[<tag>] <what> <ms> ms".
// (dgf_infer's own usage errors and the multi-field profile lines keep their
// own text.)
#ifndef DGF_SRC_LOG_HPP
#define DGF_SRC_LOG_HPP

#include <iostream>
#include <sstream>
#include <string>

namespace dgf {
namespace detail {

// One warning line; the parts are streamed as with std::ostream (so numbers
// format as with std::cerr) and written in one piece (concurrent pipelines do
// not interleave inside a line).
template <class... Parts> void log_warn(const Parts &...parts) {
  std::ostringstream o;
  o << "[DGF] WARNING: ";
  (o << ... << parts);
  o << '\n';
  std::cerr << o.str() << std::flush;
}

// One profiling line: "[tag] what <ms> ms".
inline void prof_line(const char *tag, const std::string &what, double ms) {
  std::ostringstream o;
  o << '[' << tag << "] " << what << ' ' << ms << " ms\n";
  std::cerr << o.str() << std::flush;
}

} // namespace detail
} // namespace dgf

#endif // DGF_SRC_LOG_HPP
