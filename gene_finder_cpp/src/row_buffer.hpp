#ifndef DGF_SRC_ROW_BUFFER_HPP
#define DGF_SRC_ROW_BUFFER_HPP

// Shared row-assembly buffer for the output writers (private to src/).
//
// Rows are formatted through a raw char* cursor into an uninitialized-on-reuse
// byte buffer that is flushed once it passes kFlushBytes. Compared with
// appending field-by-field to a std::string this drops the per-field capacity
// check and the per-row zero-fill, and it caps memory so a metagenome with
// millions of predictions never buffers its whole output.

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "dgf/output_writer.hpp"
#include "omp_budget.hpp"

namespace dgf {
namespace detail {

constexpr size_t kFlushBytes = 4u << 20;

/// Flush-bounded output buffer. Call begin_row() with an upper bound on the
/// row's size, write through the returned cursor, then end_row(). flush() must
/// be called once at the end.
class RowBuffer {
public:
  RowBuffer(FileHandle &fp, const std::string &path)
      : fp_(fp), path_(path), buf_(kFlushBytes + (64u << 10)) {}

  char *begin_row(size_t need) {
    if (len_ + need > buf_.size()) {
      flush();
      if (need > buf_.size())
        buf_.resize(need +
                    (64u << 10)); // one outsized row (huge name / protein)
    }
    return buf_.data() + len_;
  }

  void end_row(char *cursor) {
    len_ = static_cast<size_t>(cursor - buf_.data());
    if (len_ >= kFlushBytes)
      flush();
  }

  void flush() {
    if (len_ && std::fwrite(buf_.data(), 1, len_, fp_.get()) != len_)
      throw std::runtime_error("Failed to write records to " + path_);
    len_ = 0;
  }

private:
  FileHandle &fp_;
  const std::string &path_;
  std::vector<char> buf_;
  size_t len_ = 0;
};

/// A few bytes (a header line) straight to the file.
inline void write_bytes(FileHandle &fp, const std::string &path,
                        const std::string &bytes) {
  if (!bytes.empty() &&
      std::fwrite(bytes.data(), 1, bytes.size(), fp.get()) != bytes.size())
    throw std::runtime_error("Failed to write records to " + path);
}

/// Rows [0, n) formatted and written in row order, the same bytes as a
/// serial RowBuffer loop: formatted in parallel blocks of kBlockRows (a row's
/// bytes depend only on its index), one block per thread and round, each
/// round's blocks then written in order (memory: a round of blocks), since
/// formatting runs on the critical path after the run. bound(i): an upper
/// bound on row i's bytes; fmt(p, i): formats row i at p and returns the
/// advanced cursor.
template <class Bound, class Fmt>
void write_rows(FileHandle &fp, const std::string &path, size_t n,
                Bound &&bound, Fmt &&fmt) {
  constexpr size_t kBlockRows = 4096;
  const size_t n_blocks = (n + kBlockRows - 1) / kBlockRows;
  if (n_blocks == 0)
    return;
  const size_t team =
      std::min(n_blocks, static_cast<size_t>(std::max(1, omp_budget())));
  struct Block {
    std::unique_ptr<char[]> buf; // uninitialized: only the rows touch it
    size_t cap = 0, len = 0;
  };
  std::vector<Block> blocks(team);
  std::vector<size_t> need(team);
  for (size_t r0 = 0; r0 < n_blocks; r0 += team) {
    const long nb = static_cast<long>(std::min(team, n_blocks - r0));
    // the blocks' bounds in parallel, their buffers grown here (a failed
    // allocation throws to the caller, not inside the team), then the rows
#ifdef DGF_WITH_OPENMP
#pragma omp parallel for schedule(static, 1) if (nb > 1)
#endif
    for (long k = 0; k < nb; ++k) {
      const size_t i0 = (r0 + static_cast<size_t>(k)) * kBlockRows;
      const size_t i1 = std::min(n, i0 + kBlockRows);
      size_t sum = 0;
      for (size_t i = i0; i < i1; ++i)
        sum += bound(i);
      need[static_cast<size_t>(k)] = sum;
    }
    for (long k = 0; k < nb; ++k) {
      Block &b = blocks[static_cast<size_t>(k)];
      if (need[static_cast<size_t>(k)] > b.cap) {
        b.buf.reset(); // the old buffer first
        b.cap = 0;
        b.buf.reset(new char[need[static_cast<size_t>(k)]]);
        b.cap = need[static_cast<size_t>(k)];
      }
    }
#ifdef DGF_WITH_OPENMP
#pragma omp parallel for schedule(static, 1) if (nb > 1)
#endif
    for (long k = 0; k < nb; ++k) {
      const size_t i0 = (r0 + static_cast<size_t>(k)) * kBlockRows;
      const size_t i1 = std::min(n, i0 + kBlockRows);
      Block &b = blocks[static_cast<size_t>(k)];
      char *p = b.buf.get();
      for (size_t i = i0; i < i1; ++i)
        p = fmt(p, i);
      b.len = static_cast<size_t>(p - b.buf.get());
    }
    for (long k = 0; k < nb; ++k) {
      const Block &b = blocks[static_cast<size_t>(k)];
      if (b.len && std::fwrite(b.buf.get(), 1, b.len, fp.get()) != b.len)
        throw std::runtime_error("Failed to write records to " + path);
    }
  }
}

// --- field writers: each returns the advanced cursor
// ---------------------------------------

inline char *put(char *p, const char *s, size_t n) {
  std::memcpy(p, s, n);
  return p + n;
}
template <size_t N> inline char *put(char *p, const char (&s)[N]) {
  return put(p, s, N - 1); // drop the NUL
}
inline char *put(char *p, char c) {
  *p++ = c;
  return p;
}
inline char *put(char *p, const std::string &s) {
  return put(p, s.data(), s.size());
}

template <typename T> inline char *put_int(char *p, T v) {
  return std::to_chars(p, p + 24, v).ptr;
}

/// Fixed-precision float - byte-identical to snprintf("%.<precision>f"), and to
/// Python's f"{v:.<precision>f}", so both backends emit the same bytes. The
/// scratch is sized for the widest finite double in fixed notation (309 integer
/// digits + sign + point + precision), so to_chars cannot run out of room on an
/// out-of-range score.
inline char *put_fixed(char *p, double v, int precision) {
  char b[352];
  auto r =
      std::to_chars(b, b + sizeof(b), v, std::chars_format::fixed, precision);
  if (r.ec != std::errc{})
    return p; // unreachable for a double at precision <= 6; emit nothing rather
              // than garbage
  return put(p, b, static_cast<size_t>(r.ptr - b));
}

} // namespace detail
} // namespace dgf

#endif // DGF_SRC_ROW_BUFFER_HPP
