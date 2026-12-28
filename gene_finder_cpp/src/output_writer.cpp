#include "dgf/output_writer.hpp"

#include <algorithm>
#include <cctype>
#include <stdexcept>

#include "row_buffer.hpp"

namespace dgf {

// Rows are formatted through a raw cursor into block buffers, in parallel, and
// written in row order (detail::write_rows, src/row_buffer.hpp) rather than
// appended field-by-field to a std::string: that drops the per-field capacity
// check and the per-row zero-fill, and caps memory so a metagenome with
// millions of predictions never buffers its whole output. Output is
// byte-identical: integers via std::to_chars match "%d"/PRId64, and the float
// fields use std::to_chars fixed-format, verified byte-for-byte against
// snprintf("%.6f"/"%.4f") over the score range.

using detail::put;
using detail::put_fixed;
using detail::put_int;

namespace {

// Upper bound on one row's bytes, excluding the sequence name. Covers every
// integer field at full width and the float fields at the widest fixed-notation
// double, so begin_row() can never under-reserve; real rows are ~90 bytes, so
// the flush cadence is unaffected.
constexpr size_t kRowSlack = 800;

// Append the sequence name: index into sequence_ids when in bounds, else the
// numeric id.
inline char *put_seq_name(char *p, const GenePrediction &pred,
                          const std::vector<std::string> &sequence_ids) {
  if (pred.sequence_id >= 0 &&
      pred.sequence_id < static_cast<int32_t>(sequence_ids.size()))
    return put(p, sequence_ids[pred.sequence_id]);
  return put_int(p, pred.sequence_id);
}

inline size_t name_bound(const GenePrediction &pred,
                         const std::vector<std::string> &sequence_ids) {
  if (pred.sequence_id >= 0 &&
      pred.sequence_id < static_cast<int32_t>(sequence_ids.size()))
    return sequence_ids[pred.sequence_id].size();
  return 16;
}

} // namespace

// ============================================================================
// OutputWriter Factory
// ============================================================================

static std::unique_ptr<OutputWriter>
make_writer(const std::string &path, OutputFormat format,
            CoordConvention coords, bool partial_column, bool table_column) {
  (void)table_column; // (Parquet only)
  switch (format) {
  case OutputFormat::CSV:
    return std::make_unique<DelimitedWriter>(path, ',', true, coords,
                                             partial_column);
  case OutputFormat::TSV:
    return std::make_unique<DelimitedWriter>(path, '\t', true, coords,
                                             partial_column);
  case OutputFormat::GFF3:
    // always 1-based closed; partial calls carry a partial= attribute
    return std::make_unique<GFF3Writer>(path);
  case OutputFormat::BED:
    // always 0-based half-open
    return std::make_unique<BEDWriter>(path, 6, partial_column);
#ifdef DGF_WITH_PARQUET
  case OutputFormat::PARQUET:
    return std::make_unique<ParquetWriter>(path, "snappy", coords,
                                           partial_column, table_column);
#endif
  case OutputFormat::FAA:
    // Translation needs the contig nucleotides, which this factory doesn't
    // have.
    throw std::runtime_error(
        "Protein FASTA output requires the contig sequences: construct "
        "dgf::FaaWriter (dgf/protein.hpp) directly");
  case OutputFormat::FFN:
    throw std::runtime_error(
        "Nucleotide FASTA output requires the contig sequences: construct "
        "dgf::FfnWriter (dgf/protein.hpp) directly");
#ifndef DGF_WITH_PARQUET
  case OutputFormat::PARQUET:
    throw std::runtime_error("Parquet output is not available in this build "
                             "(configure with -DDGF_WITH_PARQUET=ON)");
#endif
  default:
    throw std::runtime_error("Unsupported output format");
  }
}

std::unique_ptr<OutputWriter>
OutputWriter::create(const std::string &path, OutputFormat format,
                     CoordConvention coords, bool partial_column, int table,
                     std::vector<std::uint8_t> contig_tables) {
  auto writer = make_writer(path, format, coords, partial_column, table > 0);
  writer->transl_table_ = table;
  writer->transl_tables_ = std::move(contig_tables);
  return writer;
}

OutputFormat OutputWriter::detect_format(const std::string &path) {
  // Find extension
  size_t dot_pos = path.rfind('.');
  if (dot_pos == std::string::npos) {
    return OutputFormat::CSV; // Default
  }

  std::string ext = path.substr(dot_pos + 1);

  // Convert to lowercase
  std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });

  if (ext == "txt")
    return OutputFormat::TSV;
  return format_from_name(ext).value_or(OutputFormat::CSV); // default CSV
}

std::optional<OutputFormat>
OutputWriter::format_from_name(const std::string &name) {
  if (name == "csv")
    return OutputFormat::CSV;
  if (name == "tsv")
    return OutputFormat::TSV;
  if (name == "gff3" || name == "gff")
    return OutputFormat::GFF3;
  if (name == "bed")
    return OutputFormat::BED;
  if (name == "parquet")
    return OutputFormat::PARQUET;
  if (name == "faa")
    return OutputFormat::FAA;
  if (name == "ffn")
    return OutputFormat::FFN;
  return std::nullopt;
}

// ============================================================================
// DelimitedWriter Implementation
// ============================================================================

DelimitedWriter::DelimitedWriter(const std::string &path, char delimiter,
                                 bool write_header, CoordConvention coords,
                                 bool partial_column)
    : path_(path), delimiter_(delimiter), fp_(path, "w"),
      header_written_(!write_header), coords_(coords),
      partial_column_(partial_column) {}

void DelimitedWriter::write(const std::vector<GenePrediction> &predictions,
                            const std::vector<std::string> &sequence_ids) {
  if (!fp_)
    return;

  // Header
  if (!header_written_) {
    std::string h;
    const char *cols[] = {"sequence_id", "start", "stop",  "strand",
                          "frame",       "score", "length"};
    for (size_t i = 0; i < 7; i++) {
      if (i)
        h += delimiter_;
      h += cols[i];
    }
    if (partial_column_) {
      h += delimiter_;
      h += "partial";
    }
    if (has_transl_table()) {
      h += delimiter_;
      h += "transl_table";
    }
    h += '\n';
    detail::write_bytes(fp_, path_, h);
    header_written_ = true;
  }

  // Closed1 emits 1-based inclusive [start+1, stop]; stop and length unchanged.
  const int start_off = (coords_ == CoordConvention::Closed1) ? 1 : 0;
  detail::write_rows(
      fp_, path_, predictions.size(),
      [&](size_t i) {
        return name_bound(predictions[i], sequence_ids) + kRowSlack;
      },
      [&](char *p, size_t i) {
        const GenePrediction &pred = predictions[i];
        p = put_seq_name(p, pred, sequence_ids);
        p = put(p, delimiter_);
        p = put_int(p, pred.start + start_off);
        p = put(p, delimiter_);
        p = put_int(p, pred.stop);
        p = put(p, delimiter_);
        p = put(p, static_cast<char>(pred.strand == 1 ? '+' : '-'));
        p = put(p, delimiter_);
        p = put_int(p, static_cast<int>(pred.frame));
        p = put(p, delimiter_);
        p = put_fixed(p, pred.score, 6);
        p = put(p, delimiter_);
        p = put_int(p, pred.length());
        if (partial_column_) {
          p = put(p, delimiter_);
          p = put(p, partial_code(pred.partial, pred.strand), 2);
        }
        if (has_transl_table()) {
          p = put(p, delimiter_);
          p = put_int(p, transl_table(pred));
        }
        return put(p, '\n');
      });
}

void DelimitedWriter::close() { fp_.close(); }

// ============================================================================
// GFF3Writer Implementation
// ============================================================================

GFF3Writer::GFF3Writer(const std::string &path, const std::string &source)
    : path_(path), source_(source), fp_(path, "w"), header_written_(false),
      gene_counter_(0) {}

void GFF3Writer::write(const std::vector<GenePrediction> &predictions,
                       const std::vector<std::string> &sequence_ids) {
  if (!fp_)
    return;

  if (!header_written_) {
    detail::write_bytes(fp_, path_, "##gff-version 3\n");
    header_written_ = true;
  }

  const int64_t counter0 = gene_counter_;
  detail::write_rows(
      fp_, path_, predictions.size(),
      [&](size_t i) {
        return name_bound(predictions[i], sequence_ids) + source_.size() +
               kRowSlack;
      },
      [&](char *p, size_t i) {
        const GenePrediction &pred = predictions[i];
        p = put_seq_name(p, pred, sequence_ids);
        p = put(p, '\t');
        p = put(p, source_);
        p = put(p, "\tCDS\t");
        p = put_int(p, pred.start + 1); // GFF3 is 1-based
        p = put(p, '\t');
        p = put_int(p, pred.stop); // exclusive end == inclusive end in 1-based
        p = put(p, '\t');
        p = put_fixed(p, pred.score * 1000.0, 4); // GFF score 0-1000
        p = put(p, '\t');
        p = put(p, static_cast<char>(pred.strand == 1 ? '+' : '-'));
        // Column 8 is the GFF3 CDS phase, 0 for every call: a complete call
        // starts at its start codon, a partial call's open 5' end on a codon
        // boundary of its frame. The reading frame goes in an attribute.
        p = put(p, "\t0\tID=gene_");
        p = put_int(p, counter0 + 1 + static_cast<int64_t>(i));
        p = put(p, ";score=");
        p = put_fixed(p, pred.score, 6);
        p = put(p, ";frame=");
        p = put_int(p, static_cast<int>(pred.frame));
        if (pred.partial) {
          // partial call: Prodigal's convention -- partial=XY (left/right end
          // open in forward coordinates) and start_type=Edge when the call has
          // no start codon (its 5' end is the contig edge).
          p = put(p, ";partial=");
          p = put(p, partial_code(pred.partial, pred.strand), 2);
          if (pred.partial & kOpen5)
            p = put(p, ";start_type=Edge");
        }
        if (has_transl_table()) {
          p = put(p, ";transl_table=");
          p = put_int(p, transl_table(pred));
        }
        return put(p, '\n');
      });
  gene_counter_ += static_cast<int64_t>(predictions.size());
}

void GFF3Writer::close() { fp_.close(); }

// ============================================================================
// BEDWriter Implementation
// ============================================================================

BEDWriter::BEDWriter(const std::string &path, int bed_type, bool partial_column)
    : path_(path), bed_type_(bed_type), fp_(path, "w"),
      partial_column_(partial_column) {}

void BEDWriter::write(const std::vector<GenePrediction> &predictions,
                      const std::vector<std::string> &sequence_ids) {
  if (!fp_)
    return;

  // BED is 0-based, half-open (same as our internal representation). Names
  // gene_N continue across write() calls, like the GFF3 IDs.
  const int counter0 = gene_counter_;
  detail::write_rows(
      fp_, path_, predictions.size(),
      [&](size_t i) {
        return name_bound(predictions[i], sequence_ids) + kRowSlack;
      },
      [&](char *p, size_t i) {
        const GenePrediction &pred = predictions[i];
        p = put_seq_name(p, pred, sequence_ids);
        p = put(p, '\t');
        p = put_int(p, pred.start);
        p = put(p, '\t');
        p = put_int(p, pred.stop);
        if (bed_type_ >= 6) {
          // chrom, chromStart, chromEnd, name, score, strand
          int bed_score = static_cast<int>(pred.score * 1000);
          bed_score = std::min(1000, std::max(0, bed_score));
          p = put(p, "\tgene_");
          p = put_int(p,
                      static_cast<int>(counter0 + 1 + static_cast<int64_t>(i)));
          p = put(p, '\t');
          p = put_int(p, bed_score);
          p = put(p, '\t');
          p = put(p, static_cast<char>(pred.strand == 1 ? '+' : '-'));
          if (partial_column_) {
            p = put(p, '\t');
            p = put(p, partial_code(pred.partial, pred.strand), 2);
          }
        }
        return put(p, '\n');
      });
  gene_counter_ =
      static_cast<int>(counter0 + static_cast<int64_t>(predictions.size()));
}

void BEDWriter::close() { fp_.close(); }

} // namespace dgf
