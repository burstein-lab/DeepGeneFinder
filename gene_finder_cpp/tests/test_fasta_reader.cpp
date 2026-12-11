// FastaReader edge cases, mirroring gene_finder/preprocess/fasta.py: records
// start at a '>' at a line start, ids are the header's first token, text
// before the first header is ignored, an empty file holds no records, gzip
// input is read. CPU only.
#include "dgf/fasta_reader.hpp"
#include "dgf/pipeline.hpp"
#include "test_tmp.hpp"

#include <cstdio>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#ifdef DGF_TEST_HAVE_ZLIB
#include <zlib.h>
#endif

#include <gtest/gtest.h>

using dgf::FastaReader;

namespace {

using Records = std::vector<std::pair<std::string, std::string>>;

dgf_test::TempFile write_file(const std::string &bytes,
                              const std::string &suffix = ".fa") {
  dgf_test::TempFile path(suffix);
  std::ofstream(path.path(), std::ios::binary) << bytes;
  return path;
}

// (id, cleaned sequence) per record, through read_all, for_each and
// for_each_batch (all three must agree).
Records read(const std::string &path) {
  FastaReader r(path);
  Records all;
  for (const auto &s : r.read_all())
    all.emplace_back(std::string(s.id), s.clean_sequence());
  Records each;
  FastaReader r2(path);
  r2.for_each([&](const FastaReader::Sequence &s) {
    each.emplace_back(std::string(s.id), s.clean_sequence());
  });
  EXPECT_EQ(each, all);
  Records batched;
  FastaReader r3(path);
  r3.for_each_batch(
      [&](const std::vector<FastaReader::Sequence> &b) {
        for (const auto &s : b)
          batched.emplace_back(std::string(s.id), s.clean_sequence());
      },
      2);
  EXPECT_EQ(batched, all);
  FastaReader r4(path);
  EXPECT_EQ(r4.num_sequences(), all.size());
  EXPECT_EQ(r4.is_valid(), !all.empty());
  return all;
}

Records read_bytes(const std::string &bytes) { return read(write_file(bytes)); }

} // namespace

TEST(FastaReaderEdge, NormalMultiRecord) {
  EXPECT_EQ(read_bytes(">c1 desc\nACGT\nAC\n>c2\nGGG\n"),
            (Records{{"c1", "ACGTAC"}, {"c2", "GGG"}}));
}

TEST(FastaReaderEdge, EmptyFileHasNoRecords) {
  EXPECT_TRUE(read_bytes("").empty());
}

TEST(FastaReaderEdge, OnlyBlankLinesOrJunk) {
  EXPECT_TRUE(read_bytes("\n\n  \n").empty());
  EXPECT_TRUE(read_bytes("no header here\nACGT\n").empty());
}

TEST(FastaReaderEdge, TextBeforeFirstHeaderIgnored) {
  EXPECT_EQ(read_bytes("; comment\nACGT\n \t\n>c1\nAAA\n"),
            (Records{{"c1", "AAA"}}));
  EXPECT_EQ(read_bytes("   \n>c1\nAAA\n"), (Records{{"c1", "AAA"}}));
}

TEST(FastaReaderEdge, CrlfAndNoFinalNewline) {
  EXPECT_EQ(read_bytes(">c1 x\r\nAC\r\nGT\r\n>c2\r\nTT"),
            (Records{{"c1", "ACGT"}, {"c2", "TT"}}));
}

TEST(FastaReaderEdge, EmptyRecordsAndHeaders) {
  EXPECT_EQ(read_bytes(">c1\n>c2\nAC\n>c3"),
            (Records{{"c1", ""}, {"c2", "AC"}, {"c3", ""}}));
  EXPECT_EQ(read_bytes(">\nAC\n>"), (Records{{"", "AC"}, {"", ""}}));
  EXPECT_EQ(read_bytes(">  lead\tx\nAC\n"), (Records{{"lead", "AC"}}));
}

TEST(FastaReaderEdge, GreaterThanMidLineIsSequence) {
  // only a '>' at a line start begins a record
  EXPECT_EQ(read_bytes(">c1\nAC>GT\nA>\n>c2\nT\n"),
            (Records{{"c1", "AC>GTA>"}, {"c2", "T"}}));
  EXPECT_EQ(read_bytes(">c1 a>b\nAC\n"), (Records{{"c1", "AC"}}));
}

TEST(FastaReaderEdge, MoveKeepsViews) {
  const auto path = write_file(">c1\nACGT\n");
  FastaReader a(path);
  FastaReader b(std::move(a));
  auto recs = b.read_all();
  ASSERT_EQ(recs.size(), 1u);
  EXPECT_EQ(recs[0].clean_sequence(), "ACGT");
}

// Records are numbered in file order; file_size() is the size on disk.
TEST(FastaReaderEdge, IndexAndFileSize) {
  const std::string text = ">s1 x\nACGT\n>s2\nNNACGTNN\n";
  const auto path = write_file(text);
  FastaReader r(path);
  EXPECT_EQ(r.file_size(), text.size());
  const auto recs = r.read_all();
  ASSERT_EQ(recs.size(), 2u);
  EXPECT_EQ(recs[0].index, 0);
  EXPECT_EQ(recs[1].index, 1);
  EXPECT_EQ(recs[1].clean_sequence(), "NNACGTNN");
}

// fasta_utils::clean_sequence drops line breaks (LF and CRLF).
TEST(FastaUtils, CleanSequence) {
  EXPECT_EQ(dgf::fasta_utils::clean_sequence("ACGT\nACGT\r\nACGT"),
            "ACGTACGTACGT");
}

TEST(FastaReaderEdge, MissingFileThrows) {
  EXPECT_THROW(FastaReader("/nonexistent/dir/x.fa"), std::runtime_error);
}

#ifdef DGF_TEST_HAVE_ZLIB
TEST(FastaReaderEdge, GzipInput) {
  const std::string text = "junk\n>c1 d\nAC\nGT\n>c2\nTTT\n";
  const dgf_test::TempFile path(".fa.gz");
  {
    gzFile gz = gzopen(path.c_str(), "wb");
    ASSERT_NE(gz, nullptr);
    gzwrite(gz, text.data(), static_cast<unsigned>(text.size()));
    gzclose(gz);
  }
  EXPECT_EQ(read(path), (Records{{"c1", "ACGT"}, {"c2", "TTT"}}));
  // a corrupt gzip stream is an error, not an empty genome
  {
    std::ofstream f(path.path(), std::ios::binary);
    f << std::string("\x1f\x8b\x08\x00garbage", 12);
  }
  EXPECT_THROW(FastaReader r(path); r.read_all(), std::runtime_error);
}
#endif

#ifdef DGF_WITH_TENSORRT // InferencePipeline is built only with TensorRT
// A prefetched input drops its raw records and mapped file once cleaned
// (dgf_infer's prefetch thread): the cleaned contigs, names, indices and the
// record count stay as load_fasta_input left them.
TEST(FastaInput, ReleaseRawKeepsTheCleanedInput) {
  const auto path = write_file(">s1 x\nAC GT\nAC\n>s2\n\n>s3\nNNac\r\ngt\n");
  auto in = dgf::InferencePipeline::load_fasta_input(path);
  const auto clean = in.clean;
  const auto names = in.names;
  const auto indices = in.indices;
  EXPECT_EQ(in.num_records, 3u);
  EXPECT_EQ(in.sequences.size(), 3u);
  in.release_raw();
  EXPECT_TRUE(in.sequences.empty());
  EXPECT_EQ(in.reader, nullptr);
  EXPECT_EQ(in.num_records, 3u);
  EXPECT_EQ(in.clean, clean);
  EXPECT_EQ(in.names, names);
  EXPECT_EQ(in.indices, indices);
  EXPECT_EQ(in.clean, (std::vector<std::string>{"ACGTAC", "", "NNacgt"}));
  EXPECT_EQ(in.names, (std::vector<std::string>{"s1", "s2", "s3"}));
}
#endif
