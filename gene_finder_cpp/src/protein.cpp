#include "dgf/protein.hpp"

#include <algorithm>
#include <array>
#include <iostream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "log.hpp"
#include "row_buffer.hpp"

namespace dgf {

namespace {

using detail::put;
using detail::put_fixed;
using detail::put_int;

// NCBI codon order: base1 slowest, base3 fastest, each cycling T,C,A,G.
constexpr const char *kStandardAAs =
    "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG";

// Base codes are T=0, C=1, A=2, G=3 and 4 for everything else (N and the other
// ambiguity letters). Codons pack base-5 as 25*b1 + 5*b2 + b3, so any codon
// holding a 4 lands in a slot no clean codon can reach: one 256-entry table
// then covers translation *and* the 'X' rule with no branch per codon.
// gene_finder/inference/protein.py uses the identical packing.
constexpr uint8_t kNCode = 4;
constexpr int kTgaPacked =
    25 * 0 + 5 * 3 + 2; // TGA: an amino acid in tables 4 and 25
constexpr size_t kTagPacked = 25 * 0 + 5 * 2 + 3; // TAG: one in table 15

struct CodeTable {
  std::array<uint8_t, 256> code{}; // ASCII base -> 0..4
  std::array<uint8_t, 256>
      ccode{}; // ASCII base -> complement's code (one lookup, not two)
  std::array<char, 256>
      comp_base{}; // ASCII base -> complement letter, case preserved (.ffn)
  constexpr CodeTable() {
    const uint8_t comp[5] = {2, 3, 0, 1,
                             kNCode}; // T<->A, C<->G; ambiguous stays ambiguous
    for (size_t i = 0; i < 256; i++) {
      code[i] = kNCode;
      ccode[i] = kNCode;
    }
    const char *bases = "TCAG";
    for (uint8_t i = 0; i < 4; i++) {
      code[static_cast<unsigned char>(bases[i])] = i;
      code[static_cast<unsigned char>(bases[i] + 32)] = i; // lowercase
    }
    code['U'] = code['T'];
    code['u'] = code['T'];
    for (size_t i = 0; i < 256; i++)
      ccode[i] = comp[code[i]];
    // Nucleotide complement for .ffn output: ACGT/acgt swap, U->A (as Python's
    // str.maketrans does), anything else (N and the ambiguity codes) passes
    // through unchanged.
    for (size_t i = 0; i < 256; i++)
      comp_base[i] = static_cast<char>(i);
    const char *from = "ACGTUacgtu";
    const char *to = "TGCAAtgcaa";
    for (size_t i = 0; from[i]; i++)
      comp_base[static_cast<unsigned char>(from[i])] = to[i];
  }
};

constexpr CodeTable kC{};

// Packed-codon -> amino acid, per translation table. Built once per table on
// first use.
const std::array<char, 256> &aa_table(int table) {
  auto build = [](int tbl) {
    std::array<char, 256> t{};
    t.fill('X');
    for (int i = 0; i < 4; i++)
      for (int j = 0; j < 4; j++)
        for (int k = 0; k < 4; k++)
          t[25 * i + 5 * j + k] = kStandardAAs[i * 16 + j * 4 + k];
    if (tbl == 4)
      t[kTgaPacked] = 'W';
    else if (tbl == 25)
      t[kTgaPacked] = 'G';
    else if (tbl == 15)
      t[kTagPacked] = 'Q';
    return t;
  };
  static const std::array<char, 256> t11 = build(11);
  static const std::array<char, 256> t4 = build(4);
  static const std::array<char, 256> t15 = build(15);
  static const std::array<char, 256> t25 = build(25);
  switch (table) {
  case 11:
    return t11;
  case 4:
    return t4;
  case 15:
    return t15;
  case 25:
    return t25;
  default:
    throw std::runtime_error("Unsupported translation table " +
                             std::to_string(table) +
                             "; expected 11, 4, 15 or 25");
  }
}

// Amino acid of codon `i`, reading `span` forwards or as its reverse
// complement. `reverse` walks the span backwards with the complement folded
// into the lookup table, so a '-' strand gene never needs a reverse-complement
// copy.
inline char aa_at(const unsigned char *p, size_t span_len,
                  const std::array<char, 256> &aa, bool reverse, size_t i) {
  if (!reverse) {
    const unsigned char *q = p + i * 3;
    return aa[25 * kC.code[q[0]] + 5 * kC.code[q[1]] + kC.code[q[2]]];
  }
  const unsigned char *q = p + span_len - 1 - i * 3;
  return aa[25 * kC.ccode[q[0]] + 5 * kC.ccode[q[-1]] + kC.ccode[q[-2]]];
}

/// Amino acids a span yields: one per codon, less the terminal stop. Internal
/// stops are kept (they only appear when the table was mis-detected, and
/// staying visible is the point).
inline size_t aa_count(const unsigned char *p, size_t span_len,
                       const std::array<char, 256> &aa, bool reverse) {
  const size_t n = span_len / 3;
  if (n == 0)
    return 0;
  return aa_at(p, span_len, aa, reverse, n - 1) == '*' ? n - 1 : n;
}

/// Write `n_aa` residues at `out`. `width > 0` breaks lines every `width`
/// residues and terminates the last one; `width <= 0` writes them unbroken. The
/// initiator codon is emitted as 'M' when `force_met` (GTG/TTG starts
/// included), patched in after the branch-free loop.
inline char *write_aa(char *out, const unsigned char *p, size_t span_len,
                      const std::array<char, 256> &aa, bool reverse,
                      size_t n_aa, bool force_met, int width) {
  char *const body = out;
  const size_t w = width > 0 ? static_cast<size_t>(width) : n_aa;
  size_t i = 0;
  while (i < n_aa) {
    const size_t end = std::min(i + w, n_aa);
    for (; i < end; i++)
      *out++ = aa_at(p, span_len, aa, reverse, i);
    if (width > 0)
      *out++ = '\n';
  }
  if (force_met && n_aa)
    body[0] = 'M';
  return out;
}

inline void translate_into(std::string_view span, bool reverse, int table,
                           bool force_met_start, std::string &out) {
  const std::array<char, 256> &aa = aa_table(table);
  const unsigned char *p = reinterpret_cast<const unsigned char *>(span.data());
  const size_t n_aa = aa_count(p, span.size(), aa, reverse);
  out.resize(n_aa);
  if (n_aa)
    write_aa(out.data(), p, span.size(), aa, reverse, n_aa, force_met_start, 0);
}

} // namespace

std::string translate_cds(std::string_view cds, int table,
                          bool force_met_start) {
  std::string out;
  translate_into(cds, /*reverse=*/false, table, force_met_start, out);
  return out;
}

std::string translate_prediction(const GenePrediction &pred,
                                 std::string_view contig, int table) {
  std::string out;
  if (pred.start < 0 || pred.stop <= pred.start ||
      static_cast<size_t>(pred.stop) > contig.size())
    return out;
  translate_into(contig.substr(static_cast<size_t>(pred.start),
                               static_cast<size_t>(pred.stop - pred.start)),
                 pred.strand != 1, table, /*force_met_start=*/true, out);
  return out;
}

// ============================================================================
// PerGeneFastaWriter
// ============================================================================

namespace {

// Fixed part of a record header: field names, separators, and the widest
// numbers they hold.
constexpr size_t kHeaderSlack = 224;

/// 1-based index of each prediction within its contig, ordered by position.
///
/// Ranking by coordinates rather than by emission order makes an id depend only
/// on the gene, so it is reproducible even though the prediction vector's order
/// is not. The strand tiebreak compares '+' before '-' to match the character
/// ordering Python's contig_ranks() sorts on.
///
/// The sort runs over packed keys rather than an indirect comparator over
/// `preds`: chasing two random GenePredictions per comparison costs more in
/// cache misses than the sort itself.
std::vector<int64_t> contig_ranks(const std::vector<GenePrediction> &preds) {
  struct Key {
    uint64_t primary; // sequence_id, then start
    uint64_t tie;     // stop, then '+' before '-'
    uint32_t index;
    bool operator<(const Key &o) const {
      if (primary != o.primary)
        return primary < o.primary;
      if (tie != o.tie)
        return tie < o.tie;
      return index < o.index;
    }
  };
  const size_t n = preds.size();
  std::vector<Key> keys(n);
  for (size_t i = 0; i < n; i++) {
    const GenePrediction &p = preds[i];
    // Bias the signed fields into unsigned so the ordering survives the pack.
    const uint64_t seq = static_cast<uint32_t>(p.sequence_id) ^ 0x8000'0000u;
    const uint64_t start = static_cast<uint32_t>(p.start) ^ 0x8000'0000u;
    const uint64_t stop = static_cast<uint32_t>(p.stop) ^ 0x8000'0000u;
    keys[i] = {(seq << 32) | start, (stop << 1) | (p.strand == 1 ? 0u : 1u),
               static_cast<uint32_t>(i)};
  }
  std::sort(keys.begin(), keys.end());

  std::vector<int64_t> rank(n);
  int64_t k = 0;
  uint64_t current_seq = 0;
  for (size_t i = 0; i < n; i++) {
    const uint64_t seq = keys[i].primary >> 32;
    k = (i && seq == current_seq) ? k + 1 : 1;
    current_seq = seq;
    rank[keys[i].index] = k;
  }
  return rank;
}

} // namespace

std::vector<std::string> contig_labels(const std::vector<std::string> &names,
                                       const std::vector<std::string> &stems,
                                       size_t *n_renamed) {
  if (!stems.empty() && stems.size() != names.size())
    throw std::invalid_argument(
        "contig_labels: stems must be empty or one per record");
  std::vector<std::string> labels;
  labels.reserve(names.size());
  std::unordered_set<std::string> used;
  used.reserve(names.size());
  std::unordered_map<std::string, int64_t> next_k;
  size_t renamed = 0;
  for (size_t i = 0; i < names.size(); i++) {
    std::string base = stems.empty() ? names[i] : stems[i] + "|" + names[i];
    std::string label = base;
    if (used.count(label)) {
      auto it = next_k.find(base);
      int64_t k = it == next_k.end() ? 1 : it->second;
      while (used.count(base + "#" + std::to_string(k)))
        k++;
      label = base + "#" + std::to_string(k);
      next_k[base] = k + 1;
      renamed++;
    }
    used.insert(label);
    labels.push_back(std::move(label));
  }
  if (n_renamed)
    *n_renamed = renamed;
  return labels;
}

PerGeneFastaWriter::PerGeneFastaWriter(const std::string &path,
                                       std::vector<std::string> sequences,
                                       int line_width,
                                       const std::string &source)
    : path_(path), sequences_(std::move(sequences)), line_width_(line_width),
      source_(source), fp_(path, "w"), gene_counter_(0) {}

void PerGeneFastaWriter::write(const std::vector<GenePrediction> &predictions,
                               const std::vector<std::string> &sequence_ids) {
  if (!fp_)
    return;

  const std::vector<int64_t> rank = contig_ranks(predictions);
  // The contig part of each id: the record name, made unique per record
  // (`#k` for a repeated name, `stem|` when pooled). Ranks are already per
  // record, since contig_ranks() groups on the record index.
  size_t n_renamed = 0;
  const std::vector<std::string> labels =
      contig_labels(sequence_ids, file_stems_, &n_renamed);
  if (n_renamed)
    detail::log_warn(n_renamed,
                     " FASTA record(s) repeat an earlier contig name; their "
                     "per-gene FASTA ids in ",
                     path_, " are disambiguated as {contig}#{k}_{rank}");
  detail::RowBuffer rows(fp_, path_);

  for (size_t i = 0; i < predictions.size(); i++) {
    const GenePrediction &pred = predictions[i];
    gene_counter_++;
    if (pred.sequence_id < 0 ||
        static_cast<size_t>(pred.sequence_id) >= sequences_.size())
      continue;
    const std::string &contig = sequences_[pred.sequence_id];
    if (pred.start < 0 || pred.stop <= pred.start ||
        static_cast<size_t>(pred.stop) > contig.size())
      continue;

    const unsigned char *span =
        reinterpret_cast<const unsigned char *>(contig.data()) + pred.start;
    const size_t span_len = static_cast<size_t>(pred.stop - pred.start);
    const bool reverse = pred.strand != 1;
    contig_ = static_cast<size_t>(pred.sequence_id);
    // Sizing the body up front lets the header be written before the sequence,
    // so the body lands straight in the output buffer instead of an
    // intermediate string.
    const size_t body_len = body_length(span, span_len, reverse);
    if (body_len == 0)
      continue;

    const std::string *name =
        pred.sequence_id < static_cast<int32_t>(labels.size())
            ? &labels[pred.sequence_id]
            : nullptr;
    const size_t wrapped =
        line_width_ > 0
            ? body_len + body_len / static_cast<size_t>(line_width_) + 2
            : body_len + 2;
    char *p = rows.begin_row((name ? name->size() : 16) + source_.size() +
                             kHeaderSlack + wrapped);

    p = put(p, '>');
    p = name ? put(p, *name) : put_int(p, pred.sequence_id);
    p = put(p, '_');
    p = put_int(p, rank[i]);
    p = put(p, " gene_id=gene_");
    p = put_int(p, gene_counter_);
    p = put(p, " start=");
    p = put_int(p, pred.start + 1); // 1-based inclusive, matching GFF3
    p = put(p, " stop=");
    p = put_int(p, pred.stop);
    p = put(p, " strand=");
    p = put(p, static_cast<char>(pred.strand == 1 ? '+' : '-'));
    p = put(p, " frame=");
    p = put_int(p, static_cast<int>(pred.frame));
    p = put(p, " score=");
    p = put_fixed(p, pred.score, 6);
    if (pred.partial) { // partial call (Prodigal-style partial=XY)
      p = put(p, " partial=");
      p = put(p, partial_code(pred.partial, pred.strand), 2);
    }
    p = put_tail(p, body_len);
    p = put(p, " source=");
    p = put(p, source_);
    p = put(p, '\n');
    open5_ = (pred.partial & kOpen5) != 0;
    p = put_body(p, span, span_len, reverse, body_len);
    rows.end_row(p);
  }
  rows.flush();
}

void PerGeneFastaWriter::close() { fp_.close(); }

// ============================================================================
// FaaWriter
// ============================================================================

FaaWriter::FaaWriter(const std::string &path,
                     std::vector<std::string> sequences, int genetic_code,
                     int line_width, const std::string &source)
    : PerGeneFastaWriter(path, std::move(sequences), line_width, source),
      genetic_code_(genetic_code) {
  (void)aa_table(genetic_code_); // fail fast on an unsupported table
}

void FaaWriter::set_contig_tables(std::vector<std::uint8_t> tables) {
  for (const std::uint8_t t : tables)
    (void)aa_table(t); // fail fast, as the constructor
  contig_tables_ = std::move(tables);
}

size_t FaaWriter::body_length(const unsigned char *span, size_t span_len,
                              bool reverse) const {
  return aa_count(span, span_len, aa_table(table()), reverse);
}

char *FaaWriter::put_tail(char *p, size_t body_len) const {
  p = put(p, " aa_len=");
  p = put_int(p, body_len);
  p = put(p, " table=");
  return put_int(p, table());
}

char *FaaWriter::put_body(char *p, const unsigned char *span, size_t span_len,
                          bool reverse, size_t body_len) const {
  // The initiator codon reads as Met -- except on a 5'-open partial call,
  // whose first codon is an internal codon at the contig edge.
  return write_aa(p, span, span_len, aa_table(table()), reverse, body_len,
                  /*force_met=*/!open5_,
                  line_width_ > 0 ? line_width_ : static_cast<int>(body_len));
}

// ============================================================================
// FfnWriter
// ============================================================================

FfnWriter::FfnWriter(const std::string &path,
                     std::vector<std::string> sequences, int line_width,
                     const std::string &source)
    : PerGeneFastaWriter(path, std::move(sequences), line_width, source) {}

size_t FfnWriter::body_length(const unsigned char *, size_t span_len,
                              bool) const {
  return span_len;
}

char *FfnWriter::put_tail(char *p, size_t body_len) const {
  p = put(p, " length=");
  return put_int(p, body_len);
}

char *FfnWriter::put_body(char *p, const unsigned char *span, size_t span_len,
                          bool reverse, size_t body_len) const {
  const size_t w =
      line_width_ > 0 ? static_cast<size_t>(line_width_) : body_len;
  size_t i = 0;
  while (i < body_len) {
    const size_t end = std::min(i + w, body_len);
    if (!reverse) {
      // Forward: a straight copy, so the record is a lossless slice of the
      // genome.
      p = put(p, reinterpret_cast<const char *>(span) + i, end - i);
    } else {
      const unsigned char *q = span + span_len - 1 - i;
      for (size_t j = i; j < end; j++)
        *p++ = kC.comp_base[*q--];
    }
    i = end;
    *p++ = '\n';
  }
  return p;
}

} // namespace dgf
