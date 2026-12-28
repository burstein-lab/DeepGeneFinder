#ifndef DGF_PROTEIN_HPP
#define DGF_PROTEIN_HPP

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "output_writer.hpp"
#include "types.hpp"

namespace dgf {

/**
 * CDS translation and per-gene FASTA output (.faa proteins, .ffn nucleotides).
 *
 * Mirrors gene_finder/inference/protein.py codon-for-codon and byte-for-byte -
 * the two backends must write identical files
 * (gene_finder_cpp/tests/test_cpp_python_comparison.py asserts it). Only the
 * three prokaryotic NCBI tables the pipeline supports are handled: 11
 * (bacterial/archaeal), 4 (TGA = Trp) and 25 (TGA = Gly); they differ from the
 * standard code in TGA only.
 */

/**
 * Translate a coding sequence (start codon first, terminal stop codon last,
 * already in biological orientation) to amino acids.
 *
 * The terminal stop is dropped; internal stops stay as '*' so a mis-detected
 * table is visible. Codons containing a non-ACGTU base become 'X' and a
 * trailing 1-2 nt remainder is ignored.
 * ``force_met_start`` emits the initiator codon as 'M' (GTG/TTG starts
 * included), the NCBI / Prodigal convention.
 */
std::string translate_cds(std::string_view cds, int table = 11,
                          bool force_met_start = true);

/**
 * Translate one prediction against its contig.
 *
 * ``contig`` is the full forward-strand nucleotide sequence the prediction
 * indexes into; GenePrediction coords are 0-based half-open [start, stop) on
 * the forward strand and include the terminal stop codon, so a '-' strand CDS
 * is the reverse complement of that span. Returns an empty string when the span
 * is out of range or shorter than one codon.
 */
std::string translate_prediction(const GenePrediction &pred,
                                 std::string_view contig, int table = 11);

/**
 * The contig part of each FASTA record's per-gene id, unique across records.
 *
 * ``names`` are the FASTA record names in input order (every record, with or
 * without calls); ``stems`` is empty for a single input, else one input-file
 * stem per record for a pooled multi-file output. A label is ``{name}`` or
 * ``{stem}|{name}``; a label already taken by an earlier record becomes
 * ``{label}#{k}`` with ``k`` the occurrence index of that label (2nd
 * occurrence ``#1``, 3rd ``#2``; a ``k`` whose result is itself taken is
 * skipped), so the first occurrence keeps the plain name. ``n_renamed`` (when
 * given) receives the number of records that got a ``#k``. Mirrors
 * gene_finder.inference.protein.contig_labels.
 */
std::vector<std::string>
contig_labels(const std::vector<std::string> &names,
              const std::vector<std::string> &stems = {},
              size_t *n_renamed = nullptr);

/**
 * Base for the per-gene FASTA writers.
 *
 * Unlike the coordinate-table writers these need the nucleotides, so they take
 * the contig sequences up front (indexed by GenePrediction::sequence_id)
 * instead of being reachable through OutputWriter::create().
 *
 * Records are ``>{contig}_{rank} gene_id=gene_{N} start=.. stop=.. strand=..
 * frame=.. score=..`` plus a per-format tail. The id is contig-qualified so ids
 * stay unique when files from separate runs are pooled and so the contig
 * survives the first-whitespace truncation aligners apply to headers; ``rank``
 * numbers the genes **within a contig by position**, which makes an id depend
 * only on coordinates (stable across runs, matching Prodigal's numbering).
 * Genes are ranked per FASTA record (GenePrediction::sequence_id), and the
 * contig part is the record's contig_labels() label: ``{contig}#{k}`` for a
 * repeated record name (a warning goes to stderr), ``{stem}|{contig}`` when
 * set_file_stems() marks a pooled multi-file output.
 * ``N`` is the same 1-based counter GFF3Writer/BEDWriter use, so the FASTA
 * joins its GFF3 on it. Every record closes with ``source=<source>`` - the
 * caller name GFF3 puts in its source column. Predictions that yield no
 * sequence advance the counter but emit no record.
 */
class PerGeneFastaWriter : public OutputWriter {
public:
  /**
   * @param path Output file path
   * @param sequences Forward-strand contigs, indexed by
   * GenePrediction::sequence_id
   * @param line_width Characters per line (<= 0 writes each record on one line)
   * @param source Caller name for the trailing ``source=`` field
   */
  PerGeneFastaWriter(const std::string &path,
                     std::vector<std::string> sequences, int line_width = 60,
                     const std::string &source = "DeepGeneFinder");
  ~PerGeneFastaWriter() override = default;

  void write(const std::vector<GenePrediction> &predictions,
             const std::vector<std::string> &sequence_ids = {}) override;

  void close() override;

  /// Pooled multi-file output: the input-file stem of each record (indexed
  /// like the ``sequence_ids`` given to write()); ids become
  /// ``{stem}|{contig}_{rank}``. Empty (the default): a single input.
  void set_file_stems(std::vector<std::string> stems) {
    file_stems_ = std::move(stems);
  }

protected:
  /// Characters this record's body will occupy (0 skips the record).
  virtual size_t body_length(const unsigned char *span, size_t span_len,
                             bool reverse) const = 0;
  /// Header fields after ``score=`` (e.g. " aa_len=392 table=11").
  virtual char *put_tail(char *p, size_t body_len) const = 0;
  /// The sequence itself, already line-wrapped, terminated by a newline.
  virtual char *put_body(char *p, const unsigned char *span, size_t span_len,
                         bool reverse, size_t body_len) const = 0;

  std::string path_;
  std::vector<std::string> sequences_;
  int line_width_;
  std::string source_;
  std::vector<std::string> file_stems_;
  FileHandle fp_;
  int64_t gene_counter_;
  // The record being written is a 5'-open partial call: put_body must not
  // force the first residue to Met. Set by write() before put_body.
  bool open5_ = false;
  // Its contig (GenePrediction::sequence_id). Set before body_length.
  std::size_t contig_ = 0;
};

/// Protein FASTA (.faa): each CDS translated under ``genetic_code``, or its
/// contig's table (set_contig_tables).
class FaaWriter : public PerGeneFastaWriter {
public:
  FaaWriter(const std::string &path, std::vector<std::string> sequences,
            int genetic_code = 11, int line_width = 60,
            const std::string &source = "DeepGeneFinder");

  /// A table per contig, indexed by GenePrediction::sequence_id (empty: the
  /// constructor's for all).
  void set_contig_tables(std::vector<std::uint8_t> tables);

protected:
  size_t body_length(const unsigned char *span, size_t span_len,
                     bool reverse) const override;
  char *put_tail(char *p, size_t body_len) const override;
  char *put_body(char *p, const unsigned char *span, size_t span_len,
                 bool reverse, size_t body_len) const override;

private:
  int table() const {
    return contig_tables_.empty() ? genetic_code_ : contig_tables_.at(contig_);
  }
  int genetic_code_;
  std::vector<std::uint8_t> contig_tables_;
};

/// Nucleotide CDS FASTA (.ffn): the [start, stop) span including the terminal
/// stop codon, reverse-complemented on the '-' strand. Case is preserved from
/// the input.
class FfnWriter : public PerGeneFastaWriter {
public:
  FfnWriter(const std::string &path, std::vector<std::string> sequences,
            int line_width = 60, const std::string &source = "DeepGeneFinder");

protected:
  size_t body_length(const unsigned char *span, size_t span_len,
                     bool reverse) const override;
  char *put_tail(char *p, size_t body_len) const override;
  char *put_body(char *p, const unsigned char *span, size_t span_len,
                 bool reverse, size_t body_len) const override;
};

} // namespace dgf

#endif // DGF_PROTEIN_HPP
