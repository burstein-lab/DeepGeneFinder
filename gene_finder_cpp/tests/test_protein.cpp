// Tests for CDS translation and the protein-FASTA (.faa) writer.
//
// These must stay byte-compatible with gene_finder/inference/protein.py - same
// codon table, same 'M' initiator / dropped terminal stop / 'X' ambiguity
// rules, same header layout and gene_N numbering (shared with GFF3Writer).
// tests/test_cpp_python_comparison.py checks the two backends against each
// other end-to-end.
#include "dgf/protein.hpp"
#include "test_preds.hpp"
#include "test_tmp.hpp"

#include <cctype>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

using dgf::FaaWriter;
using dgf::FfnWriter;
using dgf::GenePrediction;
using dgf::translate_cds;
using dgf::translate_prediction;

namespace {

// Forward CDS at [10, 25): ATG AAA GGG CCC TAA -> "MKGP".
const std::string kFwdCds = "ATGAAAGGGCCCTAA";
// Reverse CDS at [30, 42): the contig holds revcomp("ATGTGGTGCTAA"), which
// reads M W C + stop.
const std::string kRevOnContig = "TTAGCACCACAT";
const std::string kContig = std::string(10, 'N') + kFwdCds +
                            std::string(5, 'N') + kRevOnContig +
                            std::string(5, 'N');

using dgf_test::make_pred;

std::vector<std::string> read_lines(const std::string &path) {
  std::vector<std::string> lines;
  std::ifstream f(path);
  std::string line;
  while (std::getline(f, line))
    lines.push_back(line);
  return lines;
}

std::vector<std::string>
write_and_read(const std::vector<GenePrediction> &preds, int table = 11,
               int line_width = 60) {
  const dgf_test::TempFile path(".faa");
  {
    FaaWriter w(path, {kContig}, table, line_width);
    w.write(preds, {"c1"});
    w.close();
  }
  auto lines = read_lines(path);
  return lines;
}

std::vector<std::string>
write_and_read_ffn(const std::vector<GenePrediction> &preds,
                   int line_width = 60) {
  const dgf_test::TempFile path(".ffn");
  {
    FfnWriter w(path, {kContig}, line_width);
    w.write(preds, {"c1"});
    w.close();
  }
  auto lines = read_lines(path);
  return lines;
}

} // namespace

TEST(TranslateCds, Basic) { EXPECT_EQ(translate_cds(kFwdCds), "MKGP"); }

TEST(TranslateCds, TerminalStopDroppedInternalKept) {
  // ATG TGA AAA TAA
  EXPECT_EQ(translate_cds("ATGTGAAAATAA", 11), "M*K");
  EXPECT_EQ(translate_cds("ATGTGAAAATAA", 4), "MWK");
  EXPECT_EQ(translate_cds("ATGTGAAAATAA", 25), "MGK");
  // ATG TAG TGA AAA TGA
  EXPECT_EQ(translate_cds("ATGTAGTGAAAATGA", 15), "MQ*K");
}

TEST(TranslateCds, AlternativeStartBecomesMet) {
  EXPECT_EQ(translate_cds("GTGAAATAA"), "MK");
  EXPECT_EQ(translate_cds("TTGAAATAA"), "MK");
  EXPECT_EQ(translate_cds("GTGAAATAA", 11, /*force_met_start=*/false), "VK");
  EXPECT_EQ(translate_cds("TTGAAATAA", 11, /*force_met_start=*/false), "LK");
}

TEST(TranslateCds, AmbiguousCodonIsX) {
  EXPECT_EQ(translate_cds("ATGNAAGGGTAA"), "MXG");
}

TEST(TranslateCds, PartialTrailingCodonIgnored) {
  EXPECT_EQ(translate_cds("ATGAAAGG"), "MK");
}

TEST(TranslateCds, LowercaseAndRna) {
  EXPECT_EQ(translate_cds("atgaaagggccctaa"), "MKGP");
  EXPECT_EQ(translate_cds("AUGAAAGGGCCCUAA"), "MKGP");
}

TEST(TranslateCds, EmptyAndUnsupportedTable) {
  EXPECT_EQ(translate_cds(""), "");
  EXPECT_THROW(translate_cds("ATGTAA", 1), std::runtime_error);
}

TEST(TranslatePrediction, ForwardAndReverse) {
  EXPECT_EQ(translate_prediction(make_pred(10, 25, 1), kContig), "MKGP");
  EXPECT_EQ(translate_prediction(make_pred(30, 42, -1), kContig), "MWC");
}

TEST(TranslatePrediction, OutOfRangeYieldsEmpty) {
  EXPECT_EQ(translate_prediction(make_pred(10, 10'000, 1), kContig), "");
  EXPECT_EQ(translate_prediction(make_pred(-1, 25, 1), kContig), "");
  EXPECT_EQ(translate_prediction(make_pred(10, 10, 1), kContig), "");
}

TEST(FaaWriter, RecordsAndHeader) {
  auto lines = write_and_read(
      {make_pred(10, 25, 1, 0.9f), make_pred(30, 42, -1, 0.8f, 0, 0)});
  ASSERT_EQ(lines.size(), 4u); // two headers + two one-line proteins
  // Id is contig-qualified and ranked by position; gene_id keeps the GFF3 join.
  // 0-based start 10 -> 1-based 11, matching GFF3.
  EXPECT_EQ(lines[0], ">c1_1 gene_id=gene_1 start=11 stop=25 strand=+ frame=1 "
                      "score=0.900000 aa_len=4 table=11 source=DeepGeneFinder");
  EXPECT_EQ(lines[1], "MKGP");
  EXPECT_EQ(lines[2], ">c1_2 gene_id=gene_2 start=31 stop=42 strand=- frame=0 "
                      "score=0.800000 aa_len=3 table=11 source=DeepGeneFinder");
  EXPECT_EQ(lines[3], "MWC");
}

TEST(FaaWriter, ContigRankFollowsPositionNotRowOrder) {
  // Rows out of genomic order: the later gene is emitted first but must still
  // rank 2.
  auto lines = write_and_read(
      {make_pred(30, 42, -1, 0.8f, 0, 0), make_pred(10, 25, 1, 0.9f)});
  ASSERT_EQ(lines.size(), 4u);
  EXPECT_EQ(lines[0].rfind(">c1_2 gene_id=gene_1 ", 0), 0u);
  EXPECT_EQ(lines[2].rfind(">c1_1 gene_id=gene_2 ", 0), 0u);
}

TEST(FaaWriter, LineWrapping) {
  std::string long_cds = "ATG";
  for (int i = 0; i < 199; i++)
    long_cds += "AAA";
  long_cds += "TAA";
  const dgf_test::TempFile path(".faa");
  {
    FaaWriter w(path, {long_cds}, 11, 60);
    w.write({make_pred(0, static_cast<int32_t>(long_cds.size()), 1)}, {"c1"});
    w.close();
  }
  auto lines = read_lines(path);
  ASSERT_EQ(lines.size(), 5u); // header + 60/60/60/20
  EXPECT_EQ(lines[1].size(), 60u);
  EXPECT_EQ(lines[4].size(), 20u);
  std::string aa;
  for (size_t i = 1; i < lines.size(); i++)
    aa += lines[i];
  EXPECT_EQ(aa, "M" + std::string(199, 'K'));
}

TEST(FaaWriter, UntranslatableRowsSkippedButNumberingPreserved) {
  // sequence_id 7 has no contig -> no record, but it still consumes gene_1.
  auto lines = write_and_read(
      {make_pred(10, 25, 1, 0.9f, /*seq_id=*/7), make_pred(10, 25, 1)});
  ASSERT_EQ(lines.size(), 2u);
  EXPECT_NE(lines[0].find("gene_id=gene_2"), std::string::npos);
}

TEST(FaaWriter, RejectsUnsupportedTable) {
  const dgf_test::TempFile path(".faa");
  EXPECT_THROW(FaaWriter(path, {kContig}, 1), std::runtime_error);
}

TEST(OutputWriter, DetectsFaaExtensionAndRefusesFactory) {
  EXPECT_EQ(dgf::OutputWriter::detect_format("out.faa"),
            dgf::OutputFormat::FAA);
  EXPECT_THROW(dgf::OutputWriter::create("out.faa", dgf::OutputFormat::FAA),
               std::runtime_error);
}

TEST(FfnWriter, RecordsAndHeader) {
  auto lines = write_and_read_ffn(
      {make_pred(10, 25, 1, 0.9f), make_pred(30, 42, -1, 0.8f, 0, 0)});
  ASSERT_EQ(lines.size(), 4u);
  EXPECT_EQ(lines[0], ">c1_1 gene_id=gene_1 start=11 stop=25 strand=+ frame=1 "
                      "score=0.900000 length=15 source=DeepGeneFinder");
  EXPECT_EQ(lines[1], kFwdCds); // includes the terminal stop codon
  EXPECT_EQ(lines[2], ">c1_2 gene_id=gene_2 start=31 stop=42 strand=- frame=0 "
                      "score=0.800000 length=12 source=DeepGeneFinder");
  EXPECT_EQ(lines[3], "ATGTGGTGCTAA"); // reverse-complemented
}

TEST(FfnWriter, TranslatingTheBodyReproducesTheFaa) {
  auto faa = write_and_read(
      {make_pred(10, 25, 1, 0.9f), make_pred(30, 42, -1, 0.8f, 0, 0)});
  auto ffn = write_and_read_ffn(
      {make_pred(10, 25, 1, 0.9f), make_pred(30, 42, -1, 0.8f, 0, 0)});
  EXPECT_EQ(translate_cds(ffn[1]), faa[1]);
  EXPECT_EQ(translate_cds(ffn[3]), faa[3]);
}

TEST(FfnWriter, PreservesCaseAndWraps) {
  std::string lower = kContig;
  for (auto &c : lower)
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  const dgf_test::TempFile path(".ffn");
  {
    FfnWriter w(path, {lower}, 6);
    w.write({make_pred(10, 25, 1)}, {"c1"});
    w.close();
  }
  auto lines = read_lines(path);
  ASSERT_EQ(lines.size(), 4u); // header + 6/6/3
  EXPECT_EQ(lines[1], "atgaaa");
  EXPECT_EQ(lines[3], "taa");
}

TEST(OutputWriter, DetectsFfnExtension) {
  EXPECT_EQ(dgf::OutputWriter::detect_format("out.ffn"),
            dgf::OutputFormat::FFN);
  EXPECT_THROW(dgf::OutputWriter::create("out.ffn", dgf::OutputFormat::FFN),
               std::runtime_error);
}

TEST(FaaWriter, SourceIsConfigurable) {
  const dgf_test::TempFile path(".faa");
  {
    FaaWriter w(path, {kContig}, 11, 60, "MyCaller");
    w.write({make_pred(10, 25, 1)}, {"c1"});
    w.close();
  }
  auto lines = read_lines(path);
  ASSERT_EQ(lines.size(), 2u);
  EXPECT_NE(lines[0].find(" source=MyCaller"), std::string::npos);
}

// ---------------------------------------------------------------------------
// Per-record ids: repeated contig names and pooled multi-file outputs.
// gene_finder/inference/protein.py contig_labels() must give the same labels.
// ---------------------------------------------------------------------------

TEST(ContigLabels, UniqueNamesUnchanged) {
  size_t n = 99;
  EXPECT_EQ(dgf::contig_labels({"a", "b", "c"}, {}, &n),
            (std::vector<std::string>{"a", "b", "c"}));
  EXPECT_EQ(n, 0u);
}

TEST(ContigLabels, RepeatedNamesGetOccurrenceIndex) {
  size_t n = 0;
  EXPECT_EQ(
      dgf::contig_labels({"k141_1", "k141_2", "k141_1", "k141_1"}, {}, &n),
      (std::vector<std::string>{"k141_1", "k141_2", "k141_1#1", "k141_1#2"}));
  EXPECT_EQ(n, 2u);
}

TEST(ContigLabels, GeneratedLabelThatIsTakenIsSkipped) {
  // A record literally named "x#1" holds the label the 2nd "x" would get.
  size_t n = 0;
  EXPECT_EQ(dgf::contig_labels({"x", "x#1", "x"}, {}, &n),
            (std::vector<std::string>{"x", "x#1", "x#2"}));
  EXPECT_EQ(n, 1u);
}

TEST(ContigLabels, PooledFilesPrefixStem) {
  size_t n = 0;
  // Same contig name in two files: the stems keep them apart; a stem shared by
  // two inputs (a.fa / a.fasta) still collides and falls back to #k.
  EXPECT_EQ(dgf::contig_labels({"c", "c", "c", "c"}, {"a", "a", "b", "a"}, &n),
            (std::vector<std::string>{"a|c", "a|c#1", "b|c", "a|c#2"}));
  EXPECT_EQ(n, 2u);
  EXPECT_THROW(dgf::contig_labels({"c"}, {"a", "b"}), std::invalid_argument);
}

namespace {
std::vector<std::string>
headers_of(const std::vector<std::string> &contigs,
           const std::vector<std::string> &names,
           const std::vector<GenePrediction> &preds,
           const std::vector<std::string> &stems = {}) {
  const dgf_test::TempFile path(".faa");
  {
    FaaWriter w(path, contigs, 11);
    w.set_file_stems(stems);
    w.write(preds, names);
    w.close();
  }
  std::vector<std::string> ids;
  for (const auto &line : read_lines(path))
    if (!line.empty() && line[0] == '>')
      ids.push_back(line.substr(0, line.find(' ')));
  return ids;
}
} // namespace

TEST(FaaWriter, RepeatedContigNamesRankPerRecord) {
  // Records 0 and 2 share the name "c1" (same coordinates on both): each
  // record ranks its own genes, so the ids stay unique.
  const std::vector<GenePrediction> preds = {
      make_pred(10, 25, 1, 0.9f, 0), make_pred(30, 42, -1, 0.8f, 2, 0),
      make_pred(10, 25, 1, 0.7f, 2), make_pred(10, 25, 1, 0.6f, 1)};
  EXPECT_EQ(headers_of({kContig, kContig, kContig}, {"c1", "c2", "c1"}, preds),
            (std::vector<std::string>{">c1_1", ">c1#1_2", ">c1#1_1", ">c2_1"}));
}

TEST(FaaWriter, PooledFilesPrefixStem) {
  const std::vector<GenePrediction> preds = {make_pred(10, 25, 1, 0.9f, 0),
                                             make_pred(10, 25, 1, 0.8f, 1)};
  EXPECT_EQ(headers_of({kContig, kContig}, {"c1", "c1"}, preds, {"a", "b"}),
            (std::vector<std::string>{">a|c1_1", ">b|c1_1"}));
}

TEST(FaaWriter, UniqueNamesWithoutStemsUnchanged) {
  // One input with unique contig names: plain {contig}_{rank} ids.
  const std::vector<GenePrediction> preds = {make_pred(30, 42, -1, 0.8f, 0, 0),
                                             make_pred(10, 25, 1, 0.9f, 0),
                                             make_pred(10, 25, 1, 0.9f, 1)};
  EXPECT_EQ(headers_of({kContig, kContig}, {"c1", "c2"}, preds),
            (std::vector<std::string>{">c1_2", ">c1_1", ">c2_1"}));
}

// set_contig_tables: each record under its contig's table (the header too).
TEST(FaaWriter, ContigTables) {
  const std::string cds = "ATGAAATGACCCTAA"; // ATG AAA TGA CCC TAA
  const dgf_test::TempFile path(".faa");
  std::vector<GenePrediction> preds;
  for (int i = 0; i < 3; ++i) {
    preds.push_back(make_pred(0, 15, 1, 0.9f));
    preds.back().sequence_id = i;
  }
  FaaWriter w(path, {cds, cds, cds}, 11);
  w.set_contig_tables({11, 4, 25});
  w.write(preds, {"a", "b", "c"});
  w.close();
  const auto lines = read_lines(path);
  ASSERT_EQ(lines.size(), 6u);
  const char *aa[] = {"MK*P", "MKWP", "MKGP"};
  const char *table[] = {" table=11 ", " table=4 ", " table=25 "};
  for (int i = 0; i < 3; ++i) {
    EXPECT_NE(lines[2 * i].find(table[i]), std::string::npos) << lines[2 * i];
    EXPECT_EQ(lines[2 * i + 1], aa[i]);
  }
  EXPECT_THROW(w.set_contig_tables({2}), std::runtime_error);
}
