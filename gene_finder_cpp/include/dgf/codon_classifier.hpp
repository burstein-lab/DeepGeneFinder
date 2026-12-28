#ifndef DGF_CODON_CLASSIFIER_HPP
#define DGF_CODON_CLASSIFIER_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace dgf {

// Execution backend for the classifier's 6-frame scan. Both produce identical
// ClassifierResults; they differ only in where the scan runs.
enum class ClassifyBackend {
  GPU, // CUDA, parallelized within each contig (one thread per chunk of
       // codons of a strand/frame); falls back to CPU if no device (default)
  CPU, // serial CPU - the parity reference / fallback
};

/**
 * NCBI prokaryotic translation tables we differentiate at runtime:
 *
 *   11 - Bacterial / Archaeal / Plastid                (TGA = stop)
 *   4  - Mycoplasma / Spiroplasma                       (TGA = Trp)
 *   25 - Candidate SR1 / Gracilibacteria                (TGA = Gly)
 *
 * Mirrors ``gene_finder.codon_table.PROKARYOTIC_TABLES``. Same algorithm
 * and decision thresholds - see ``codon_classifier.cpp`` for parity notes.
 */

constexpr int kCodonClassifierLongOrfCodons = 300;
constexpr double kCodonClassifierRatioT11Hi = 0.55;
constexpr double kCodonClassifierTgaRateT11Max = 0.003;
constexpr double kCodonClassifierGlyTgaRate = 0.012;
constexpr int kCodonClassifierLongCdsMult =
    5; // a_max >= 5x long_threshold => T11 (unless a table-4 signature)
// Table-4 signature (suppresses the a_max override): long_ratio < 0.43 AND
// tga_rate < 0.0103 (Python RATIO_T4_SIG_MAX / TGA_RATE_T4_SIG_MAX).
constexpr double kCodonClassifierRatioT4SigMax = 0.43;
constexpr double kCodonClassifierTgaRateT4SigMax = 0.0103;

// TGA read-through test (second stage, runs only when the rule picks 4/25 or
// picks 11 only via the a_max override while the TGA stats say 4/25).
// Mirrors gene_finder.codon_table.classifier.READTHROUGH_* - see
// readthrough_test() below and the Python module comment for the method.
constexpr int kReadthroughWindowCodons = 80;
constexpr int kReadthroughMaxOrfs = 512;
constexpr double kReadthroughPSense = 0.7;
constexpr double kReadthroughPStop = 0.2;
constexpr double kReadthroughScale = 256.0;
// Three-zone decision (Python _apply_readthrough): LLR >= ln(1000) keeps 4/25
// (>= 1000:1 odds for TGA = sense); LLR <= -ln(5) calls 11 (>= 5:1 for TGA =
// stop); in between the rule's pick stands when it rests on at least
// kReadthroughMinRuleLongOrfs long set-B ORFs, else 11.
constexpr double kReadthroughMinLlr = 6.907755278982137;
constexpr double kReadthroughStopLlr = -1.6094379124341003;
constexpr std::int64_t kReadthroughMinRuleLongOrfs = 2;

// One table per contig (classify_contigs, Python CONTIG_*). A contig leaves the
// file's table only on strong evidence of its own: at least
// kContigMinLongCodons codons in long set-B ORFs and >= 1000:1 odds from the
// read-through test over that contig alone. The same test runs for TAG = sense
// (table 15; long ORFs under the stops TAA / TGA); the stronger one decides.
// The switch to a recoded table also needs GC <= 1/2: GC-rich non-coding frames
// are long and stop-free, so they imitate read-through. Tuned on fragments of
// the training genomes.
constexpr std::int64_t kContigMinLongCodons = 1000;
constexpr double kContigMinLlr = kReadthroughMinLlr;

// Two-table scoring (PipelineConfig::two_table_scoring, Python TWO_TABLE_*): in
// a table-11 file, a contig that keeps table 11 although its read-through test
// leans the other way (kTwoTableMinLlr; GC <= 1/2 and a long set-B ORF) is
// scored under tables 11 and 4. It gets table 4 when that raises the summed
// score x length of its genes by kTwoTableMinGain (relative; a table-11 sum
// below kTwoTableMinSum counts as that) and by kTwoTableMinBases.
constexpr double kTwoTableMinLlr = 1.0;
constexpr double kTwoTableMinGain = 0.5;
constexpr double kTwoTableMinSum = 300.0;
constexpr double kTwoTableMinBases = 500.0;

// Statistics of one stop set, from the classifier's 6-frame scan
// (src/codon_scan_core.hpp, host + device). The GPU backend adds into it as 9
// consecutive 64-bit counters, so the field order is fixed (static_assert in
// src/codon_classifier_gpu.cu).
struct StopSetStats {
  std::int64_t n_orfs = 0;
  std::int64_t n_long = 0;
  std::int64_t sum_codons = 0;
  std::int64_t long_total_codons = 0;
  std::int64_t max_codons = 0;
  std::int64_t in_frame_tga_count_in_long = 0;
  // Indexed by terminal-stop codon: 0 = TAA, 1 = TAG, 2 = TGA.
  std::int64_t terminal_stop_counts[3] = {0, 0, 0};
};

struct ClassifierResult {
  int best_table = 11;
  double confidence = 0.0;
  double long_ratio = 0.0;
  std::int64_t n_long_t11_set = 0;
  std::int64_t n_long_t4_25_set = 0;
  double in_frame_tga_rate = 0.0;
  std::int64_t nt_scanned = 0;
  int long_threshold_codons = kCodonClassifierLongOrfCodons;
  StopSetStats t11_stats{};
  StopSetStats t4_25_stats{};
  // true when the TGA read-through test decided best_table (Python
  // ClassifierResult.method == "readthrough"); rule_table is the decision
  // tree's own pick.
  bool readthrough = false;
  int rule_table = 11;
  std::int64_t readthrough_sites = 0;
  std::int64_t readthrough_continued = 0;
  double readthrough_llr = 0.0;
};

struct OrfSpan {
  int seq_idx = 0;
  int start = 0;
  int stop = 0;
  int8_t strand = 1;
};

/**
 * Drive the codon-table classifier off ORFs already produced by
 * ``ORFFinder`` with the *set-B* stop set ``{TAA, TAG}``.
 *
 * @param sequences  Forward-strand contig sequences. ``orfs`` reference
 *                   these by ``seq_idx``.
 * @param orfs       (seq_idx, start, stop, strand) tuples on the forward
 *                   strand of ``sequences[seq_idx]``. ``stop - start ==
 *                   orf_length``. ``strand`` is +1 or -1.
 * @param set_a_orfs Output vector - set-A sub-spans (forward-strand
 *                   coordinates): the set-B ORFs split at internal TGAs. Not
 *                   the full table-11 candidate set: a TGA-terminated ORF
 *                   whose set-B ORF runs past the contig end is missing.
 * @param long_threshold Codon-length cutoff for "long" ORFs.
 * @param nt_scanned     Total bases scanned (for reporting). When <=0,
 *                       defaults to ``2 * sum(len(s) for s in sequences)``,
 *                       as Python ``classify_from_set_b_orfs`` does.
 */
ClassifierResult
classify_from_set_b_orfs(const std::vector<std::string> &sequences,
                         const std::vector<OrfSpan> &orfs,
                         std::vector<OrfSpan> &set_a_orfs,
                         int long_threshold = kCodonClassifierLongOrfCodons,
                         std::int64_t nt_scanned = -1);

/**
 * Optional caller-owned buffers for the GPU scan's contig upload (e.g. the
 * inference pipeline's pinned N-mask staging + its device N-mask buffer, which
 * are overwritten right after classification anyway). Used when both hold at
 * least the total base count; otherwise the scan allocates its own. The
 * buffers must not be in use by pending GPU work.
 */
struct ClassifyStaging {
  char *host_pinned = nullptr; // page-locked host memory
  std::size_t host_bytes = 0;
  char *device = nullptr;
  std::size_t device_bytes = 0;
};

/// Bytes [lo, hi) of the back-to-back concatenation of ``sequences``
/// (``offsets`` = prefix sums, size n + 1) into dst + lo; OpenMP over 1 MiB
/// blocks.
void gather_contigs(const std::vector<std::string> &sequences,
                    const std::vector<long long> &offsets, long long lo,
                    long long hi, char *dst);

/**
 * One-shot "classify a FASTA file": reads and cleans ``path`` (FastaReader)
 * and runs ``classify_scan`` (the direct 6-frame scan) on its contigs.
 * Mirrors ``gene_finder.codon_table.classify_fasta`` in Python.
 */
ClassifierResult
classify_fasta(const std::string &path,
               int long_threshold = kCodonClassifierLongOrfCodons,
               ClassifyBackend backend = ClassifyBackend::GPU);

/**
 * Classify already-loaded contigs via the direct 6-frame scan (no ORF-span
 * materialization). This is the shared entry point for both backends;
 * ``classify_fasta`` reads the FASTA and calls this. Sequences must be
 * forward-strand; upper-casing is applied internally.
 */
ClassifierResult
classify_scan(const std::vector<std::string> &sequences,
              ClassifyBackend backend = ClassifyBackend::GPU,
              int long_threshold = kCodonClassifierLongOrfCodons,
              const ClassifyStaging *staging = nullptr);

/// The genetic code of a set of contigs: the file's table and, when at least
/// one contig differs from it, one table per contig (else empty).
struct TableChoice {
  int table = 11;
  std::vector<std::uint8_t> contig_tables;
  int of(std::size_t i) const {
    return contig_tables.empty() ? table : contig_tables[i];
  }
};

/// A contig's read-through evidence for one stop codon: the codons in its long
/// ORFs that read through it, and the test's LLR over them.
struct ReadthroughEvidence {
  std::int64_t long_codons = 0;
  double llr = 0.0;
};

/// One contig's table from its own evidence (Python contig_table): `file_table`
/// unless the read-through LLR clears kContigMinLlr the other way. `tga` is the
/// evidence on TGA (tables 4 / 25), `tag` the one on TAG (table 15).
int contig_table(int file_table, bool low_gc, const ReadthroughEvidence &tga,
                 const ReadthroughEvidence &tag = {});

/**
 * classify_scan plus a table per contig (Python classify_contigs), from the
 * same scan: the long set-B ORFs of each contig go through the read-through
 * test on their own. A contig's evidence depends on its sequence only, not on
 * its place in the file. Contigs without enough evidence keep the file's
 * table. When every contig ends up under one table, that is `table` and
 * `contig_tables` is empty. `unclear` receives the contigs two-table scoring
 * looks at (kTwoTableMinLlr above; ascending).
 */
TableChoice classify_contigs(const std::vector<std::string> &sequences,
                             ClassifyBackend backend = ClassifyBackend::GPU,
                             int long_threshold = kCodonClassifierLongOrfCodons,
                             const ClassifyStaging *staging = nullptr,
                             std::vector<std::size_t> *unclear = nullptr);

/// The two-table decision from a contig's summed score x length under tables
/// 11 and 4: whether it gets table 4.
bool two_table_switch(double sum_11, double sum_4);

/// A table per contig as a TableChoice (one table: an empty list).
TableChoice table_choice(int file_table, std::vector<std::uint8_t> tables);

/**
 * TGA read-through test over oriented long set-B ORF sequences (start codon
 * ... TAA/TAG stop, upper-case); with `tag_sense` the same for TAG, over ORFs
 * that end at TAA/TGA. Returns {internal TGAs examined, TGAs whose
 * left AND right flanks (<= window codons each, inside the ORF) score best in
 * the ORF's own frame} under six frame models + a noncoding model learned from
 * the same ORFs, with integer-quantised log-probabilities. Bit-identical to
 * gene_finder.codon_table.classifier.readthrough_test.
 */
std::pair<std::int64_t, std::int64_t>
readthrough_test(const std::vector<std::string> &orf_seqs,
                 int window = kReadthroughWindowCodons, bool tag_sense = false);

/// Binomial LLR, TGA = sense vs TGA = stop (Python readthrough_llr).
double readthrough_llr(std::int64_t n_sites, std::int64_t n_continued);

/// Confidence of a read-through decision (Python readthrough_confidence):
/// sigmoid(llr) for a 4/25 call, sigmoid(-llr) for 11.
double readthrough_confidence(double llr, bool sense);

/// Sampling hash of a long set-B ORF (Python _orf_hash): splitmix64 of
/// (contig << 40) ^ (fwd_start << 1) ^ (strand < 0).
std::uint64_t readthrough_orf_hash(std::int64_t contig, std::int64_t fwd_start,
                                   int strand);

/// Smallest power of two s with n_long <= max_orfs * s.
std::int64_t readthrough_stride(std::int64_t n_long,
                                int max_orfs = kReadthroughMaxOrfs);

/**
 * GPU collector (the classify scan kernel's span output): the long set-B ORFs
 * (>= long_threshold codons) whose readthrough_orf_hash is a multiple of
 * ``stride``, as forward-strand spans (unordered; the test is
 * order-independent). Returns false when no CUDA device is usable (caller
 * falls back to the CPU collector). Lower-case bases are folded to upper case
 * on the device.
 */
bool collect_long_set_b_orfs_gpu(const std::vector<std::string> &sequences,
                                 int long_threshold, std::int64_t stride,
                                 std::vector<OrfSpan> &out);

/// CPU reference collector (same spans as the GPU one, in scan order).
/// ``sequences`` must be upper-cased. ``tag_sense``: the ORFs of the stops
/// TAA / TGA instead (table 15).
std::vector<OrfSpan>
collect_long_set_b_orfs_cpu(const std::vector<std::string> &sequences,
                            int long_threshold, std::int64_t stride,
                            bool tag_sense = false);

/**
 * GPU backend launcher (defined in ``codon_classifier_gpu.cu``): one thread per
 * (contig, strand, frame, chunk of codons), stats reduced per warp into global
 * counters. Returns
 * ``false`` when no CUDA device is usable, so the caller falls back to a CPU
 * backend. Lower-case bases are folded to upper case on the device.
 */
bool classify_scan_gpu(const std::vector<std::string> &sequences,
                       int long_threshold, StopSetStats &t11,
                       StopSetStats &t425);

/**
 * classify_scan_gpu that also emits every long set-B ORF span from the same
 * kernel; when ``gate_stride`` returns a stride > 0 for the scan's stats, the
 * spans are copied back and hash-sampled into ``spans`` (the read-through
 * test input; same selection as collect_long_set_b_orfs_cpu). ``spans_ok`` is
 * false when the span buffer could not be allocated or read (caller collects
 * on the CPU). ``tag_spans`` receives the long ORFs of the stops TAA / TGA
 * (table 15) from a second scan of the same upload, ``tag_spans_ok`` like
 * ``spans_ok``. Returns false when no CUDA device is usable.
 */
bool classify_scan_gpu(const std::vector<std::string> &sequences,
                       int long_threshold, StopSetStats &t11,
                       StopSetStats &t425,
                       std::int64_t (*gate_stride)(const StopSetStats &,
                                                   const StopSetStats &, int),
                       std::vector<OrfSpan> *spans, bool *spans_ok,
                       const ClassifyStaging *staging = nullptr,
                       std::vector<OrfSpan> *tag_spans = nullptr,
                       bool *tag_spans_ok = nullptr);

} // namespace dgf

#endif // DGF_CODON_CLASSIFIER_HPP
