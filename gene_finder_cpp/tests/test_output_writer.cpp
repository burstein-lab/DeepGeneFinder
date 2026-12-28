// Tests for the output writers' coordinate conventions (CSV/TSV/Parquet
// start/stop rebasing).
//
// Internal GenePrediction coords are 0-based half-open [start, stop). The
// delimited/Parquet writers emit them verbatim under CoordConvention::HalfOpen0
// and 1-based inclusive [start+1, stop] under Closed1 (matching GFF3). GFF3 is
// always closed, BED always half-open.
#include "dgf/output_writer.hpp"
#include "test_preds.hpp"
#include "test_tmp.hpp"

#include <cstdio>
#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

using dgf::CoordConvention;
using dgf::GenePrediction;
using dgf::OutputFormat;
using dgf::OutputWriter;

namespace {

std::vector<std::string> read_lines(const std::string &path) {
  std::vector<std::string> lines;
  std::ifstream f(path);
  std::string line;
  while (std::getline(f, line)) {
    if (!line.empty())
      lines.push_back(line);
  }
  return lines;
}

std::vector<std::string> split(const std::string &s, char delim) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, delim))
    out.push_back(item);
  return out;
}

// One prediction at 0-based half-open [100, 500): length 400.
std::vector<GenePrediction> sample() {
  return {dgf_test::make_pred(100, 500, 1, 0.9f)};
}

std::string write_and_read_data_line(OutputFormat fmt, CoordConvention coords,
                                     char delim, bool has_header) {
  const dgf_test::TempFile path(".out");
  {
    auto w = OutputWriter::create(path, fmt, coords);
    w->write(sample(), {"contig0"});
    w->close();
  }
  auto lines = read_lines(path);
  EXPECT_FALSE(lines.empty());
  // Data row is the first non-header, non-comment line.
  for (const auto &ln : lines) {
    if (has_header && (ln.rfind("sequence_id", 0) == 0 || ln[0] == '#'))
      continue;
    return ln;
  }
  return {};
}

} // namespace

TEST(OutputWriterCoords, CsvHalfOpenEmitsRawCoords) {
  auto f = split(write_and_read_data_line(
                     OutputFormat::CSV, CoordConvention::HalfOpen0, ',', true),
                 ',');
  ASSERT_EQ(f.size(), 7u);
  EXPECT_EQ(f[1], "100"); // start unchanged
  EXPECT_EQ(f[2], "500"); // stop unchanged
  EXPECT_EQ(f[6], "400"); // length unchanged
}

TEST(OutputWriterCoords, CsvClosedShiftsStartPlusOne) {
  auto f = split(write_and_read_data_line(OutputFormat::CSV,
                                          CoordConvention::Closed1, ',', true),
                 ',');
  ASSERT_EQ(f.size(), 7u);
  EXPECT_EQ(f[1], "101"); // start + 1
  EXPECT_EQ(f[2], "500"); // stop unchanged
  EXPECT_EQ(f[6], "400"); // length unchanged
}

TEST(OutputWriterCoords, TsvClosedShiftsStartPlusOne) {
  auto f = split(write_and_read_data_line(OutputFormat::TSV,
                                          CoordConvention::Closed1, '\t', true),
                 '\t');
  ASSERT_EQ(f.size(), 7u);
  EXPECT_EQ(f[1], "101");
  EXPECT_EQ(f[2], "500");
}

TEST(OutputWriterCoords, Gff3AlwaysClosedRegardlessOfFlag) {
  // GFF3 ignores the coords flag: always 1-based inclusive (start+1, stop).
  for (auto c : {CoordConvention::HalfOpen0, CoordConvention::Closed1}) {
    auto f = split(write_and_read_data_line(OutputFormat::GFF3, c, '\t', true),
                   '\t');
    ASSERT_GE(f.size(), 5u);
    EXPECT_EQ(f[3], "101"); // start + 1
    EXPECT_EQ(f[4], "500"); // stop
  }
}

TEST(OutputWriterGff3, PhaseIsZeroAndFrameIsAnAttribute) {
  // Column 8 is the CDS phase (0 for a CDS starting at its start codon), not
  // the reading frame; the frame (1 in sample()) is the last attribute.
  auto f = split(write_and_read_data_line(OutputFormat::GFF3,
                                          CoordConvention::Closed1, '\t', true),
                 '\t');
  ASSERT_EQ(f.size(), 9u);
  EXPECT_EQ(f[7], "0");
  EXPECT_EQ(f[8], "ID=gene_1;score=0.900000;frame=1");
}

TEST(OutputWriterTranslTable, OneFieldPerGeneItsContigsTable) {
  std::vector<GenePrediction> genes(2, sample()[0]);
  genes[0].sequence_id = 0;
  genes[1].sequence_id = 1;
  genes[1].partial = dgf::kOpen5;
  const auto lines = [&](OutputFormat fmt, std::vector<std::uint8_t> tables) {
    const dgf_test::TempFile path(".out");
    auto w = OutputWriter::create(path, fmt, CoordConvention::Closed1, true, 11,
                                  std::move(tables));
    w->write(genes, {"a", "b"});
    w->close();
    std::ifstream in(path);
    std::vector<std::string> out;
    for (std::string l; std::getline(in, l);)
      out.push_back(l);
    return out;
  };
  const auto ends = [](const std::string &s, const std::string &end) {
    return s.size() >= end.size() &&
           s.compare(s.size() - end.size(), end.size(), end) == 0;
  };
  auto gff = lines(OutputFormat::GFF3, {4, 15});
  ASSERT_EQ(gff.size(), 3u);
  EXPECT_TRUE(ends(gff[1], ";frame=1;transl_table=4")) << gff[1];
  EXPECT_TRUE(ends(gff[2], ";start_type=Edge;transl_table=15")) << gff[2];
  gff = lines(OutputFormat::GFF3, {}); // one table for the file
  EXPECT_TRUE(ends(gff[2], ";transl_table=11")) << gff[2];
  const auto tsv = lines(OutputFormat::TSV, {4, 15});
  EXPECT_TRUE(ends(tsv[0], "\tpartial\ttransl_table")) << tsv[0];
  EXPECT_TRUE(ends(tsv[1], "\t00\t4")) << tsv[1];
  EXPECT_TRUE(ends(tsv[2], "\t15")) << tsv[2];
  EXPECT_EQ(lines(OutputFormat::BED, {4, 15})[0].find("15\t"),
            std::string::npos);
}

TEST(OutputWriterCoords, BedAlwaysHalfOpenRegardlessOfFlag) {
  // BED ignores the coords flag: always 0-based half-open.
  for (auto c : {CoordConvention::HalfOpen0, CoordConvention::Closed1}) {
    auto f = split(write_and_read_data_line(OutputFormat::BED, c, '\t', false),
                   '\t');
    ASSERT_GE(f.size(), 3u);
    EXPECT_EQ(f[1], "100"); // start unchanged
    EXPECT_EQ(f[2], "500"); // stop unchanged
  }
}

// CSV starts with its header row, GFF3 with the version pragma.
TEST(OutputWriterHeaders, CsvHeaderAndGff3Pragma) {
  for (auto [fmt, first] :
       {std::pair{OutputFormat::CSV, std::string("sequence_id,")},
        std::pair{OutputFormat::GFF3, std::string("##gff-version 3")}}) {
    const dgf_test::TempFile path(".out");
    {
      auto w = OutputWriter::create(path, fmt);
      w->write(sample(), {"contig0"});
      w->close();
    }
    const auto lines = read_lines(path);
    ASSERT_GE(lines.size(), 2u);
    EXPECT_EQ(lines[0].rfind(first, 0), 0u) << lines[0];
  }
}

// BED6: chrom, start, stop, gene_<n>, score x 1000, strand.
TEST(OutputWriterBed, ReverseStrandRow) {
  const dgf_test::TempFile path(".bed");
  {
    auto w = OutputWriter::create(path, OutputFormat::BED);
    w->write({dgf_test::make_pred(100, 500, -1, 0.75f, 0, 2)}, {"chr1"});
    w->close();
  }
  EXPECT_EQ(read_lines(path),
            (std::vector<std::string>{"chr1\t100\t500\tgene_1\t750\t-"}));
}

#ifdef DGF_WITH_PARQUET
// Parquet goes through the libdgf_parquet plugin (loaded on first use): a
// file with rows comes out (Parquet magic at both ends); writes after close
// are refused.
TEST(OutputWriterParquet, PluginWritesAFile) {
  std::string why;
  ASSERT_TRUE(dgf::parquet_available(&why)) << why;
  const dgf_test::TempFile path(".parquet");
  {
    auto w = OutputWriter::create(path, OutputFormat::PARQUET,
                                  CoordConvention::Closed1, true);
    w->write({dgf_test::make_pred(100, 500, -1, 0.75f, 0, 2),
              dgf_test::make_pred(7, 97, 1, 0.5f, 3, 0)},
             {"chr1"}); // the second row's contig has no name: its number
    w->close();
    EXPECT_THROW(w->write({dgf_test::make_pred(1, 91, 1, 0.5f, 0, 0)}, {}),
                 std::runtime_error);
  }
  std::ifstream f(static_cast<const std::string &>(path), std::ios::binary);
  const std::string bytes((std::istreambuf_iterator<char>(f)),
                          std::istreambuf_iterator<char>());
  ASSERT_GT(bytes.size(), 8u);
  EXPECT_EQ(bytes.substr(0, 4), "PAR1");
  EXPECT_EQ(bytes.substr(bytes.size() - 4), "PAR1");
}
#endif

TEST(OutputWriter, FormatFromExtension) {
  EXPECT_EQ(OutputWriter::detect_format("output.csv"), OutputFormat::CSV);
  EXPECT_EQ(OutputWriter::detect_format("output.tsv"), OutputFormat::TSV);
  EXPECT_EQ(OutputWriter::detect_format("output.gff3"), OutputFormat::GFF3);
  EXPECT_EQ(OutputWriter::detect_format("output.gff"), OutputFormat::GFF3);
  EXPECT_EQ(OutputWriter::detect_format("output.bed"), OutputFormat::BED);
  EXPECT_EQ(OutputWriter::detect_format("output.parquet"),
            OutputFormat::PARQUET);
  EXPECT_EQ(OutputWriter::detect_format("output.unknown"),
            OutputFormat::CSV); // default
}

// The name table shared by --format and detect_format: exact lower-case names;
// "txt" and upper case are extension-only (detect_format lowercases).
TEST(OutputWriter, FormatFromName) {
  EXPECT_EQ(OutputWriter::format_from_name("gff"), OutputFormat::GFF3);
  EXPECT_EQ(OutputWriter::format_from_name("ffn"), OutputFormat::FFN);
  EXPECT_FALSE(OutputWriter::format_from_name("txt").has_value());
  EXPECT_FALSE(OutputWriter::format_from_name("CSV").has_value());
  EXPECT_EQ(OutputWriter::detect_format("out.TXT"), OutputFormat::TSV);
  EXPECT_EQ(OutputWriter::detect_format("out.FAA"), OutputFormat::FAA);
}

// Large outputs are formatted in parallel blocks (detail::write_rows): one
// write() of several rounds of blocks gives the bytes of the same rows written
// by small (single-block) calls, gene IDs continuing, for the text formats.
TEST(OutputWriter, ParallelBlocksMatchSmallWrites) {
  std::vector<std::string> ids;
  for (int c = 0; c < 50; ++c)
    ids.push_back("contig_" + std::to_string(c) + std::string(c % 7, 'x'));
  std::vector<GenePrediction> preds;
  uint64_t x = 0x9E3779B97F4A7C15ull;
  auto next = [&x] {
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return x;
  };
  const size_t n = 4096 * 70 + 123;
  for (size_t i = 0; i < n; ++i) {
    const int32_t start = static_cast<int32_t>(next() % 5000000);
    GenePrediction p = dgf_test::make_pred(
        start, start + 90 + static_cast<int32_t>(next() % 3000),
        (next() & 1) ? 1 : -1, static_cast<float>(next() % 1000001) / 1e6f,
        static_cast<int32_t>(i % 51), // 50: an id past sequence_ids
        static_cast<int8_t>(next() % 3));
    p.partial = static_cast<uint8_t>(i % 13 == 0 ? 1 + next() % 3 : 0);
    preds.push_back(p);
  }
  auto slurp = [](const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(f), {});
  };
  for (OutputFormat fmt : {OutputFormat::GFF3, OutputFormat::TSV,
                           OutputFormat::CSV, OutputFormat::BED})
    for (bool partial : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "format " << static_cast<int>(fmt)
                                        << " partial " << partial);
      const dgf_test::TempFile one(".out"), many(".out");
      {
        auto w =
            OutputWriter::create(one, fmt, CoordConvention::Closed1, partial);
        w->write(preds, ids);
        w->close();
      }
      {
        auto w =
            OutputWriter::create(many, fmt, CoordConvention::Closed1, partial);
        for (size_t i = 0; i < n; i += 1000)
          w->write(std::vector<GenePrediction>(preds.begin() + i,
                                               preds.begin() +
                                                   std::min(n, i + 1000)),
                   ids);
        w->close();
      }
      const std::string a = slurp(one);
      EXPECT_GT(a.size(), n * 20);
      EXPECT_EQ(a, slurp(many));
    }
}
