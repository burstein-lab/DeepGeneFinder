#ifndef DGF_FASTA_READER_HPP
#define DGF_FASTA_READER_HPP

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace dgf {

/**
 * Memory-mapped FASTA file reader for zero-copy access.
 *
 * Same records as gene_finder/preprocess/fasta.py: a record starts at a '>'
 * at the start of a line, its id is the header's first whitespace-separated
 * token, text before the first header is ignored, and an empty file holds no
 * records. gzip-compressed input is decompressed into memory (builds with
 * zlib; otherwise a clear error).
 */
class FastaReader {
public:
  /**
   * Represents a single sequence with header and data views.
   * Views point into the reader's data (the mapped file, or the decompressed
   * buffer): the reader must outlive them.
   */
  struct Sequence {
    std::string_view id;     // first whitespace-separated header token
    std::string_view header; // full header line (without '>')
    std::string_view data;   // sequence data (may span multiple lines)
    int64_t index = 0;       // 0-based sequence index in file

    // Cleaned sequence (whitespace removed)
    std::string clean_sequence() const;
  };

  /**
   * Open a FASTA file for reading.
   *
   * @param path Path to FASTA file (plain or gzip)
   * @throws std::runtime_error if the file cannot be opened, mapped or
   *         decompressed
   */
  explicit FastaReader(const std::string &path);
  ~FastaReader();

  // Non-copyable
  FastaReader(const FastaReader &) = delete;
  FastaReader &operator=(const FastaReader &) = delete;

  // Movable
  FastaReader(FastaReader &&) noexcept;
  FastaReader &operator=(FastaReader &&) noexcept;

  /// All records, in file order.
  std::vector<Sequence> read_all();

  /// Stream records one at a time.
  void for_each(std::function<void(const Sequence &)> callback);

  /// Stream records in batches of `batch_size`.
  void
  for_each_batch(std::function<void(const std::vector<Sequence> &)> callback,
                 size_t batch_size = 100);

  /// Number of records (header lines; counted on first use).
  size_t num_sequences() const;

  /// Size of the file on disk in bytes.
  size_t file_size() const { return file_size_; }

  /// Whether the file holds at least one record.
  bool is_valid() const { return is_valid_; }

  /// File path.
  const std::string &path() const { return path_; }

private:
  std::string path_;
  int fd_ = -1;
  size_t file_size_ = 0;
  const char *mmap_data_ = nullptr; // the mapping (null for an empty file)
  std::vector<char> owned_;         // decompressed gzip input
  const char *data_ = nullptr;      // the FASTA text: mapping or owned_
  size_t size_ = 0;
  bool is_valid_ = false;
  mutable size_t num_sequences_ = 0;
  mutable bool sequences_counted_ = false;

  void decompress_gzip();
  void release() noexcept;
  // Advance pos to the next '>' at a line start (true) or to the end (false).
  bool next_header(size_t &pos) const;
  // The record at pos (a header '>'); pos moves to the next record.
  Sequence parse_sequence(size_t &pos, int64_t index) const;
  bool next_record(size_t &pos, int64_t index, Sequence &out) const;
  // End of the record data starting at `start`: the next "\n>" or the end.
  size_t find_record_end(size_t start) const;
};

/**
 * Utility functions for FASTA handling.
 */
namespace fasta_utils {

/**
 * Remove newlines and whitespace (\n, \r, space, tab) from sequence data.
 */
std::string clean_sequence(std::string_view raw);

} // namespace fasta_utils

} // namespace dgf

#endif // DGF_FASTA_READER_HPP
