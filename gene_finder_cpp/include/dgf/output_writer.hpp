#ifndef DGF_OUTPUT_WRITER_HPP
#define DGF_OUTPUT_WRITER_HPP

#include <cstdint>
#include <cstdio>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "types.hpp"

namespace dgf {

/**
 * RAII wrapper for FILE* handles to prevent resource leaks.
 * Automatically closes the file on destruction, even if exceptions occur.
 */
class FileHandle {
public:
  FileHandle() : fp_(nullptr) {}
  explicit FileHandle(FILE *fp) : fp_(fp) {}

  FileHandle(const std::string &path, const char *mode)
      : fp_(nullptr), path_(path) {
    fp_ = fopen(path.c_str(), mode);
    if (!fp_) {
      throw std::runtime_error("Cannot open file: " + path);
    }
    setvbuf(fp_, nullptr, _IOFBF, 256 * 1024);
  }

  // Destruction (an exception unwinding, an abandoned writer) closes
  // silently; close() is the checked one.
  ~FileHandle() {
    if (fp_)
      fclose(fp_);
  }

  // Non-copyable
  FileHandle(const FileHandle &) = delete;
  FileHandle &operator=(const FileHandle &) = delete;

  // Movable
  FileHandle(FileHandle &&other) noexcept
      : fp_(other.fp_), path_(std::move(other.path_)) {
    other.fp_ = nullptr;
  }
  FileHandle &operator=(FileHandle &&other) noexcept {
    if (this != &other) {
      if (fp_)
        fclose(fp_);
      fp_ = other.fp_;
      path_ = std::move(other.path_);
      other.fp_ = nullptr;
    }
    return *this;
  }

  FILE *get() const { return fp_; }
  explicit operator bool() const { return fp_ != nullptr; }

  /// Flush and close; false if any write or the final flush failed (disk
  /// full, I/O error). A closed handle closes as true.
  bool close_quiet() noexcept {
    if (!fp_)
      return true;
    FILE *f = fp_;
    fp_ = nullptr;
    const bool write_err = ferror(f) != 0;
    return fclose(f) == 0 && !write_err;
  }
  /// close_quiet() that throws on a failure, so a truncated output is never
  /// reported as success.
  void close() {
    if (!close_quiet())
      throw std::runtime_error(
          "write failed: " +
          (path_.empty() ? std::string("output file") : path_) +
          " (disk full or I/O error)");
  }

private:
  FILE *fp_;
  std::string path_;
};

/**
 * Output format enumeration.
 *
 * The per-gene FASTA formats - FAA (translated proteins) and FFN (nucleotide
 * CDSs) - are produced by the writers in protein.hpp. They need the contig
 * nucleotides, which OutputWriter::create() has no way to supply, so create()
 * rejects them.
 */
enum class OutputFormat { CSV, TSV, GFF3, BED, PARQUET, FAA, FFN };

/**
 * Coordinate convention for the emitted start/stop columns (delimited + Parquet
 * only).
 *
 * Internal GenePrediction coordinates are 0-based half-open [start, stop).
 * HalfOpen0 emits them verbatim; Closed1 emits 1-based inclusive [start+1,
 * stop] (the same rebasing GFF3 uses) - start is shifted +1 while stop and
 * length are unchanged. GFF3 is always 1-based, BED always 0-based.
 */
enum class CoordConvention { HalfOpen0, Closed1 };

/**
 * Base class for output writers.
 */
class OutputWriter {
public:
  virtual ~OutputWriter() = default;

  /**
   * Write predictions to output.
   *
   * @param predictions Vector of gene predictions
   * @param sequence_ids Optional sequence identifiers
   */
  virtual void write(const std::vector<GenePrediction> &predictions,
                     const std::vector<std::string> &sequence_ids = {}) = 0;

  /**
   * Write a batch of predictions (for streaming).
   */
  virtual void write_batch(const std::vector<GenePrediction> &predictions,
                           const std::vector<std::string> &sequence_ids = {}) {
    write(predictions, sequence_ids);
  }

  /**
   * Finalize and close output.
   */
  virtual void close() = 0;

  /**
   * Factory method to create appropriate writer. `table`: the NCBI genetic
   * code, written per gene as `transl_table` (GFF3 attribute, last column of
   * CSV / TSV / Parquet; BED has no place for it); 0 leaves it out.
   * `contig_tables`: the code of each contig, indexed by
   * GenePrediction::sequence_id, where they differ.
   */
  static std::unique_ptr<OutputWriter>
  create(const std::string &path, OutputFormat format,
         CoordConvention coords = CoordConvention::HalfOpen0,
         bool partial_column = false, int table = 0,
         std::vector<std::uint8_t> contig_tables = {});

  /**
   * Detect format from file extension.
   */
  static OutputFormat detect_format(const std::string &path);
  /// The format named `name` (csv, tsv, gff3 / gff, bed, parquet, faa, ffn;
  /// exact, lower case), or nullopt.
  static std::optional<OutputFormat> format_from_name(const std::string &name);

protected:
  bool has_transl_table() const { return transl_table_ > 0; }
  int transl_table(const GenePrediction &pred) const {
    return transl_tables_.empty() ? transl_table_
                                  : transl_tables_.at(pred.sequence_id);
  }

private:
  int transl_table_ = 0;
  std::vector<std::uint8_t> transl_tables_;
};

/**
 * CSV/TSV output writer.
 */
class DelimitedWriter : public OutputWriter {
public:
  /**
   * Create CSV/TSV writer.
   *
   * @param path Output file path
   * @param delimiter Column separator (',' for CSV, '\t' for TSV)
   * @param write_header Whether to write header row
   */
  /// @param partial_column  append a trailing ``partial`` column (Prodigal
  ///                        ``XY`` code, ``00`` = complete); set under
  ///                        --partial-genes only, so the default output is
  ///                        unchanged.
  DelimitedWriter(const std::string &path, char delimiter = ',',
                  bool write_header = true,
                  CoordConvention coords = CoordConvention::HalfOpen0,
                  bool partial_column = false);
  ~DelimitedWriter() override = default;

  void write(const std::vector<GenePrediction> &predictions,
             const std::vector<std::string> &sequence_ids = {}) override;

  void close() override;

private:
  std::string path_;
  char delimiter_;
  FileHandle fp_;
  bool header_written_;
  CoordConvention coords_;
  bool partial_column_;
};

/**
 * GFF3 format writer.
 */
class GFF3Writer : public OutputWriter {
public:
  /**
   * Create GFF3 writer.
   *
   * @param path Output file path
   * @param source Source field (default: "DeepGeneFinder")
   */
  GFF3Writer(const std::string &path,
             const std::string &source = "DeepGeneFinder");
  ~GFF3Writer() override = default;

  void write(const std::vector<GenePrediction> &predictions,
             const std::vector<std::string> &sequence_ids = {}) override;

  void close() override;

private:
  std::string path_;
  std::string source_;
  FileHandle fp_;
  bool header_written_;
  int64_t gene_counter_;
};

/**
 * BED format writer.
 */
class BEDWriter : public OutputWriter {
public:
  /**
   * Create BED writer.
   *
   * @param path Output file path
   * @param bed_type 6 = BED6 (default); below 6 = BED3 (no BED12)
   */
  /// @param partial_column  append a 7th column with the Prodigal ``XY``
  ///                        partial code (BED6+1; --partial-genes only).
  BEDWriter(const std::string &path, int bed_type = 6,
            bool partial_column = false);
  ~BEDWriter() override = default;

  void write(const std::vector<GenePrediction> &predictions,
             const std::vector<std::string> &sequence_ids = {}) override;

  void close() override;

private:
  std::string path_;
  int bed_type_;
  FileHandle fp_;
  bool partial_column_;
  int gene_counter_ = 0; // gene_N names, continued across write() calls
};

#ifdef DGF_WITH_PARQUET
/// Whether Parquet output works: the libdgf_parquet plugin (Arrow / Parquet)
/// is loaded on first use; false with the reason in *why when it cannot be.
bool parquet_available(std::string *why = nullptr);

/**
 * Apache Parquet output writer (optional, requires Arrow; the Arrow code is
 * the libdgf_parquet plugin, loaded on first use).
 */
class ParquetWriter : public OutputWriter {
public:
  /**
   * Create Parquet writer.
   *
   * @param path Output file path
   * @param compression Compression codec ("snappy", "gzip", "none")
   */
  ParquetWriter(const std::string &path,
                const std::string &compression = "snappy",
                CoordConvention coords = CoordConvention::HalfOpen0,
                bool partial_column = false, bool table_column = false);
  ~ParquetWriter() override;

  void write(const std::vector<GenePrediction> &predictions,
             const std::vector<std::string> &sequence_ids = {}) override;

  void write_batch(const std::vector<GenePrediction> &predictions,
                   const std::vector<std::string> &sequence_ids = {}) override;

  void close() override;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
#endif

} // namespace dgf

#endif // DGF_OUTPUT_WRITER_HPP
