#include "dgf/fasta_reader.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef DGF_WITH_ZLIB
#include <zlib.h>
#endif

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace dgf {

// ============================================================================
// FastaReader Implementation
// ============================================================================
//
// Record rules (gene_finder/preprocess/fasta.py): a record starts at a '>' at
// the start of a line; its id is the first whitespace-separated token of the
// header ("" for an empty header); anything before the first header is
// ignored; an empty file (or one without a header) holds no records; a '>'
// inside a line is sequence data. gzip input (magic 1f 8b) is decompressed
// into memory (builds with zlib; otherwise a clear error).

std::string FastaReader::Sequence::clean_sequence() const {
  return fasta_utils::clean_sequence(data);
}

namespace {
bool is_gzip(const char *p, size_t n) {
  return n >= 2 && static_cast<unsigned char>(p[0]) == 0x1f &&
         static_cast<unsigned char>(p[1]) == 0x8b;
}
} // namespace

void FastaReader::decompress_gzip() {
#ifdef DGF_WITH_ZLIB
  // gzread over a dup of the descriptor (gzclose closes it); concatenated
  // gzip members are read through, as gzip.open does.
  const int fd = dup(fd_);
  if (fd < 0)
    throw std::runtime_error("Cannot read gzip file: " + path_);
  gzFile gz = gzdopen(fd, "rb");
  if (gz == nullptr) {
    close(fd);
    throw std::runtime_error("Cannot read gzip file: " + path_);
  }
  gzbuffer(gz, 1 << 20);
  std::vector<char> out;
  out.reserve(std::max<size_t>(file_size_ * 3, 1 << 16));
  constexpr unsigned kChunk = 1u << 22;
  for (;;) {
    const size_t at = out.size();
    out.resize(at + kChunk);
    const int got = gzread(gz, out.data() + at, kChunk);
    if (got < 0) {
      int errnum = 0;
      const std::string msg = gzerror(gz, &errnum);
      gzclose(gz);
      throw std::runtime_error("Corrupt gzip file " + path_ + ": " + msg);
    }
    out.resize(at + static_cast<size_t>(got));
    if (got == 0)
      break;
  }
  int errnum = Z_OK;
  const std::string msg = gzerror(gz, &errnum);
  if (errnum != Z_OK && errnum != Z_STREAM_END) { // e.g. a truncated stream
    gzclose(gz);
    throw std::runtime_error("Corrupt gzip file " + path_ + ": " + msg);
  }
  gzclose(gz);
  owned_ = std::move(out);
  data_ = owned_.data();
  size_ = owned_.size();
#else
  throw std::runtime_error(
      path_ + " is gzip-compressed and this build has no zlib: decompress it "
              "first (gunzip) or rebuild with zlib");
#endif
}

FastaReader::FastaReader(const std::string &path) : path_(path) {
  fd_ = open(path.c_str(), O_RDONLY);
  if (fd_ < 0)
    throw std::runtime_error("Cannot open file: " + path);

  struct stat st;
  if (fstat(fd_, &st) < 0) {
    close(fd_);
    fd_ = -1;
    throw std::runtime_error("Cannot stat file: " + path);
  }
  file_size_ = static_cast<size_t>(st.st_size);

  if (file_size_ > 0) { // an empty file holds no records
    void *m = mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (m == MAP_FAILED) {
      close(fd_);
      fd_ = -1;
      throw std::runtime_error("Cannot mmap file: " + path);
    }
    mmap_data_ = static_cast<const char *>(m);
    madvise(m, file_size_, MADV_SEQUENTIAL);
    data_ = mmap_data_;
    size_ = file_size_;
    if (is_gzip(data_, size_)) {
      try {
        decompress_gzip();
      } catch (...) {
        release();
        throw;
      }
      munmap(const_cast<char *>(mmap_data_), file_size_); // compressed bytes
      mmap_data_ = nullptr;
    }
  }
  size_t pos = 0;
  is_valid_ = next_header(pos);
}

void FastaReader::release() noexcept {
  if (mmap_data_ != nullptr)
    munmap(const_cast<char *>(mmap_data_), file_size_);
  mmap_data_ = nullptr;
  if (fd_ >= 0)
    close(fd_);
  fd_ = -1;
  owned_.clear();
  owned_.shrink_to_fit();
  data_ = nullptr;
  size_ = 0;
}

FastaReader::~FastaReader() { release(); }

FastaReader::FastaReader(FastaReader &&other) noexcept
    : path_(std::move(other.path_)), fd_(other.fd_),
      file_size_(other.file_size_), mmap_data_(other.mmap_data_),
      owned_(std::move(other.owned_)), data_(other.data_), size_(other.size_),
      is_valid_(other.is_valid_), num_sequences_(other.num_sequences_),
      sequences_counted_(other.sequences_counted_) {
  // owned_ is a vector: its buffer (and data_ into it) survives the move
  other.fd_ = -1;
  other.mmap_data_ = nullptr;
  other.data_ = nullptr;
  other.size_ = 0;
}

FastaReader &FastaReader::operator=(FastaReader &&other) noexcept {
  if (this != &other) {
    release();
    path_ = std::move(other.path_);
    fd_ = other.fd_;
    file_size_ = other.file_size_;
    mmap_data_ = other.mmap_data_;
    owned_ = std::move(other.owned_);
    data_ = other.data_;
    size_ = other.size_;
    is_valid_ = other.is_valid_;
    num_sequences_ = other.num_sequences_;
    sequences_counted_ = other.sequences_counted_;
    other.fd_ = -1;
    other.mmap_data_ = nullptr;
    other.data_ = nullptr;
    other.size_ = 0;
  }
  return *this;
}

bool FastaReader::next_header(size_t &pos) const {
  // A '>' at pos counts when pos is a line start; otherwise find "\n>".
  if (pos < size_ && data_[pos] == '>' && (pos == 0 || data_[pos - 1] == '\n'))
    return true;
  while (pos < size_) {
    const char *nl =
        static_cast<const char *>(memchr(data_ + pos, '\n', size_ - pos));
    if (nl == nullptr)
      break;
    pos = static_cast<size_t>(nl - data_) + 1;
    if (pos < size_ && data_[pos] == '>')
      return true;
  }
  pos = size_;
  return false;
}

size_t FastaReader::find_record_end(size_t start) const {
  // The next '>' at a line start ("\n>"), else the end of the data.
  size_t pos = start;
  while (pos < size_) {
    const char *gt =
        static_cast<const char *>(memchr(data_ + pos, '>', size_ - pos));
    if (gt == nullptr)
      return size_;
    const size_t at = static_cast<size_t>(gt - data_);
    if (at == 0 || data_[at - 1] == '\n')
      return at;
    pos = at + 1;
  }
  return size_;
}

FastaReader::Sequence FastaReader::parse_sequence(size_t &pos,
                                                  int64_t index) const {
  // data_[pos] == '>' at a line start
  Sequence seq;
  seq.index = index;
  ++pos;
  const char *nl =
      pos < size_
          ? static_cast<const char *>(memchr(data_ + pos, '\n', size_ - pos))
          : nullptr;
  const size_t header_end = nl ? static_cast<size_t>(nl - data_) : size_;
  const std::string_view header(data_ + pos, header_end - pos);
  seq.header = header;
  // id: the first whitespace-separated token (Python str.split())
  constexpr const char *kWs = " \t\r\v\f";
  const size_t id_begin = header.find_first_not_of(kWs);
  if (id_begin == std::string_view::npos) {
    seq.id = header.substr(header.size()); // ""
  } else {
    const size_t id_end = header.find_first_of(kWs, id_begin);
    seq.id = header.substr(id_begin, id_end == std::string_view::npos
                                         ? std::string_view::npos
                                         : id_end - id_begin);
  }
  if (header_end >= size_) { // header at end of data: empty sequence
    pos = size_;
    seq.data = std::string_view();
    return seq;
  }
  pos = header_end + 1;
  const size_t seq_end = find_record_end(pos);
  // the sequence data may include newlines (cleaned by the caller)
  seq.data = std::string_view(data_ + pos, seq_end - pos);
  pos = seq_end;
  return seq;
}

bool FastaReader::next_record(size_t &pos, int64_t index, Sequence &out) const {
  if (!next_header(pos))
    return false;
  out = parse_sequence(pos, index);
  return true;
}

std::vector<FastaReader::Sequence> FastaReader::read_all() {
  std::vector<Sequence> sequences;
  size_t pos = 0;
  Sequence seq;
  while (next_record(pos, static_cast<int64_t>(sequences.size()), seq))
    sequences.push_back(seq);
  num_sequences_ = sequences.size();
  sequences_counted_ = true;
  return sequences;
}

void FastaReader::for_each(std::function<void(const Sequence &)> callback) {
  size_t pos = 0;
  int64_t index = 0;
  Sequence seq;
  while (next_record(pos, index, seq)) {
    callback(seq);
    ++index;
  }
  num_sequences_ = static_cast<size_t>(index);
  sequences_counted_ = true;
}

void FastaReader::for_each_batch(
    std::function<void(const std::vector<Sequence> &)> callback,
    size_t batch_size) {
  std::vector<Sequence> batch;
  batch.reserve(batch_size);
  size_t pos = 0;
  int64_t index = 0;
  Sequence seq;
  while (next_record(pos, index, seq)) {
    batch.push_back(seq);
    ++index;
    if (batch.size() >= batch_size) {
      callback(batch);
      batch.clear();
    }
  }
  if (!batch.empty())
    callback(batch);
  num_sequences_ = static_cast<size_t>(index);
  sequences_counted_ = true;
}

size_t FastaReader::num_sequences() const {
  if (!sequences_counted_) {
    // headers only ('>' at a line start), no record parsing
    size_t n = 0, pos = 0;
    while (next_header(pos)) {
      ++n;
      ++pos;
    }
    num_sequences_ = n;
    sequences_counted_ = true;
  }
  return num_sequences_;
}

// ============================================================================
// Utility Functions
// ============================================================================

namespace fasta_utils {

std::string clean_sequence(std::string_view raw) {
  std::string cleaned;
  cleaned.reserve(raw.length());

  for (char c : raw) {
    if (c != '\n' && c != '\r' && c != ' ' && c != '\t') {
      cleaned += c;
    }
  }

  return cleaned;
}

} // namespace fasta_utils

} // namespace dgf
