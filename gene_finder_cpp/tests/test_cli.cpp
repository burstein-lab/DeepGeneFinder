// dgf_infer argument parsing and output helpers (apps/dgf_infer_args.cpp,
// apps/dgf_infer_output.cpp). CPU only.
#include "dgf_infer_cli.hpp"
#include "test_tmp.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <getopt.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

using namespace dgf_infer;

namespace {

struct Parsed {
  int rc;
  dgf::PipelineConfig config;
  CliOptions cli;
  std::vector<GenomeJob> jobs;
  std::string model;
  int resolve_rc = -2;
};

// parse_args + resolve_jobs over {"dgf_infer", args...} (getopt reset).
Parsed parse(std::vector<std::string> args) {
  args.insert(args.begin(), "dgf_infer");
  std::vector<char *> argv;
  for (auto &a : args)
    argv.push_back(a.data());
  argv.push_back(nullptr);
  optind = 0; // GNU getopt: full re-initialisation
  opterr = 0; // no "unrecognized option" noise in the test log
  Parsed p;
  const int argc = static_cast<int>(args.size());
  p.rc = parse_args(argc, argv.data(), p.config, p.cli);
  if (p.rc < 0)
    p.resolve_rc = resolve_jobs(argc, argv.data(), p.cli, p.jobs, p.model);
  return p;
}

} // namespace

TEST(CliNumbers, StrictIntegers) {
  EXPECT_EQ(parse_int_arg("2048"), 2048);
  EXPECT_EQ(parse_int_arg("+7"), 7);
  EXPECT_EQ(parse_int_arg("-3"), -3);
  EXPECT_THROW(parse_int_arg("2k"), std::invalid_argument);
  EXPECT_THROW(parse_int_arg("11x"), std::invalid_argument);
  EXPECT_THROW(parse_int_arg(""), std::invalid_argument);
  EXPECT_THROW(parse_int_arg(" 5"), std::invalid_argument);
  EXPECT_THROW(parse_int_arg("1.5"), std::invalid_argument);
  EXPECT_THROW(parse_int_arg("99999999999"), std::out_of_range);
}

TEST(CliNumbers, StrictFloats) {
  EXPECT_FLOAT_EQ(parse_float_arg("0.5"), 0.5f);
  EXPECT_FLOAT_EQ(parse_float_arg("1e-3"), 1e-3f);
  EXPECT_FLOAT_EQ(parse_float_arg("+0.25"), 0.25f);
  EXPECT_THROW(parse_float_arg("0.5x"), std::invalid_argument);
  EXPECT_THROW(parse_float_arg("nan"), std::invalid_argument);
  EXPECT_THROW(parse_float_arg("inf"), std::invalid_argument);
  EXPECT_THROW(parse_float_arg(""), std::invalid_argument);
}

TEST(CliParse, SingleGenomeDefaults) {
  const auto p = parse({"g.fa", "e.singlepass.json", "out.gff3"});
  ASSERT_EQ(p.rc, -1);
  ASSERT_EQ(p.resolve_rc, -1);
  ASSERT_EQ(p.jobs.size(), 1u);
  EXPECT_EQ(p.jobs[0].fasta, "g.fa");
  EXPECT_EQ(p.jobs[0].output, "out.gff3");
  EXPECT_EQ(p.model, "e.singlepass.json");
  EXPECT_EQ(p.cli.n_pipelines, 1);
  EXPECT_EQ(p.config.genetic_code, dgf::kGeneticCodeContig);
  EXPECT_TRUE(p.config.post_process.wis_enabled);
  EXPECT_EQ(p.config.post_process.wis_overlap_budget, 60);
  EXPECT_EQ(p.config.min_orf_len, 90);
  EXPECT_EQ(p.config.max_orf_len, 100000);
}

TEST(CliParse, Options) {
  const auto p = parse({"-M",
                        "5000",
                        "-t",
                        "0.4",
                        "-m",
                        "60",
                        "--genetic-code",
                        "4",
                        "--pipelines",
                        "auto",
                        "--overlap-budget",
                        "30",
                        "--wis-weight",
                        "score",
                        "--no-wis",
                        "--coords",
                        "half-open",
                        "--faa",
                        "--ffn",
                        "--devices",
                        "0,1",
                        "--shard-contigs",
                        "on",
                        "g.fa",
                        "e",
                        "o"});
  ASSERT_EQ(p.rc, -1);
  EXPECT_EQ(p.config.max_orf_len, 5000);
  EXPECT_FLOAT_EQ(p.config.score_threshold, 0.4f);
  EXPECT_TRUE(p.cli.threshold_explicit);
  EXPECT_EQ(p.config.min_orf_len, 60);
  EXPECT_EQ(p.config.genetic_code, 4);
  EXPECT_EQ(p.cli.n_pipelines, 0);
  EXPECT_EQ(p.config.post_process.wis_overlap_budget, 30);
  EXPECT_EQ(p.config.post_process.wis_weight_fn, "score");
  EXPECT_FALSE(p.config.post_process.wis_enabled);
  EXPECT_EQ(p.cli.coords, dgf::CoordConvention::HalfOpen0);
  EXPECT_TRUE(p.cli.want_faa_sidecar);
  EXPECT_TRUE(p.cli.want_ffn_sidecar);
  EXPECT_EQ(p.cli.devices, (std::vector<int>{0, 1}));
  EXPECT_EQ(p.cli.shard_mode, 1);
  EXPECT_FALSE(p.cli.stats);
  EXPECT_TRUE(p.cli.extra_formats.empty());
  EXPECT_TRUE(parse({"--stats", "g.fa", "e", "o"}).cli.stats);
}

TEST(CliParse, FormatList) {
  auto p = parse({"-f", "gff3,tsv,bed", "g.fa", "e", "o"});
  ASSERT_EQ(p.rc, -1);
  EXPECT_EQ(p.cli.output_format_str, "gff3");
  EXPECT_EQ(p.cli.extra_formats,
            (std::vector<dgf::OutputFormat>{dgf::OutputFormat::TSV,
                                            dgf::OutputFormat::BED}));
  p = parse({"-f", "tsv", "g.fa", "e", "o"}); // one format
  EXPECT_EQ(p.cli.output_format_str, "tsv");
  EXPECT_TRUE(p.cli.extra_formats.empty());
  p = parse({"-f", "faa,gff3", "g.fa", "e", "o"}); // FASTA first, then a table
  ASSERT_EQ(p.rc, -1);
  EXPECT_EQ(p.cli.output_format_str, "faa");
  for (const char *bad : {"gff3,faa", "gff3,ffn", "gff3,gff", "gff3,xml",
                          "auto,tsv", "gff3,", ",tsv"})
    EXPECT_EQ(parse({"-f", bad, "g.fa", "e", "o"}).rc, 1) << bad;
}

TEST(CliParse, GeneticCode) {
  for (const auto &[text, code] :
       std::vector<std::pair<std::string, int>>{{"contig", -1},
                                                {"file", 0},
                                                {"0", 0},
                                                {"4", 4},
                                                {"11", 11},
                                                {"15", 15},
                                                {"25", 25}}) {
    const auto p = parse({"--genetic-code", text, "g", "e", "o"});
    ASSERT_EQ(p.rc, -1) << text;
    EXPECT_EQ(p.config.genetic_code, code) << text;
  }
}

TEST(CliParse, TwoTableScoringNeedsContig) {
  EXPECT_FALSE(parse({"--genetic-code", "contig", "g", "e", "o"})
                   .config.two_table_scoring);
  const auto p =
      parse({"--two-table-scoring", "--genetic-code", "contig", "g", "e", "o"});
  ASSERT_EQ(p.rc, -1);
  EXPECT_TRUE(p.config.two_table_scoring);
  for (const char *code : {"file", "11", "4", "25"})
    EXPECT_EQ(
        parse({"--two-table-scoring", "--genetic-code", code, "g", "e", "o"})
            .rc,
        1)
        << code;
}

TEST(CliParse, BadValuesExitOne) {
  for (const std::vector<std::string> &bad :
       std::vector<std::vector<std::string>>{
           {"-m", "2k", "g", "e", "o"},
           {"--genetic-code", "11x", "g", "e", "o"},
           {"--genetic-code", "auto", "g", "e", "o"},  // renamed "file" in 0.3.0
           {"--genetic-code", "5", "g", "e", "o"},
           {"--genetic-code", "-1", "g", "e", "o"},
           {"--pipelines", "0", "g", "e", "o"},
           {"--pipelines", "-2", "g", "e", "o"},
           {"--wis-weight", "foo", "g", "e", "o"},
           {"--overlap-budget", "-1", "g", "e", "o"},
           {"--coords", "zero", "g", "e", "o"},
           {"--shard-contigs", "maybe", "g", "e", "o"},
           {"--devices", "0,x", "g", "e", "o"},
           {"--partial-dump-level", "3", "g", "e", "o"},
           {"--length-bins", "[[150,0.8],[null,0.2x]]", "g", "e", "o"},
           {"--bogus", "g", "e", "o"}}) {
    EXPECT_EQ(parse(bad).rc, 1) << bad[0] << " " << bad[1];
  }
}

TEST(CliParse, PartialGenesOnByDefault) {
  const auto on = dgf::PartialGenesMethod::On;
  auto r = parse({"g", "e", "o"});
  EXPECT_TRUE(r.cli.partial_method == on && r.cli.partial_by_default);
  r = parse({"--partial-genes", "g", "e", "o"});
  EXPECT_TRUE(r.cli.partial_method == on && !r.cli.partial_by_default);
  r = parse({"--partial-assets", "d", "g", "e", "o"});
  EXPECT_TRUE(r.cli.partial_method == on && !r.cli.partial_by_default);
  r = parse({"--no-partial-genes", "g", "e", "o"});
  EXPECT_TRUE(r.cli.partial_method == dgf::PartialGenesMethod::None);
}

TEST(CliParse, PartialOptionsNeedPartialGenes) {
  for (const std::vector<std::string> &bad :
       std::vector<std::vector<std::string>>{
           {"--partial-assets", "d", "g", "e", "o"},
           {"--partial-dump-level", "1", "g", "e", "o"},
           {"--partial-dump", "x.tsv", "g", "e", "o"},
           {"--partial-param", "stream=0", "g", "e", "o"},
           {"--partial-backend", "cpu", "g", "e", "o"}}) {
    EXPECT_EQ(parse(bad).rc, -1) << bad[0];
    std::vector<std::string> off = bad;
    off.insert(off.begin(), "--no-partial-genes");
    EXPECT_EQ(parse(off).rc, 1) << bad[0];
  }
}

TEST(CliParse, HelpAndVersionExitZero) {
  EXPECT_EQ(parse({"--help"}).rc, 0);
  EXPECT_EQ(parse({"-h"}).rc, 0);
  EXPECT_EQ(parse({"--version"}).rc, 0);
}

TEST(CliParse, PositionalCount) {
  EXPECT_EQ(parse({"g", "e"}).resolve_rc, 1);
  EXPECT_EQ(parse({"g", "e", "o", "extra"}).resolve_rc, 1);
  EXPECT_EQ(parse({"--serve", "g.fa", "e"}).resolve_rc, 1);
  EXPECT_EQ(parse({"--serve"}).resolve_rc, 1);
  const auto s = parse({"--serve", "e.json"});
  EXPECT_EQ(s.resolve_rc, -1);
  EXPECT_EQ(s.model, "e.json");
  EXPECT_TRUE(s.cli.quiet);
  EXPECT_EQ(parse({"--manifest", "m.tsv", "e", "out.gff"}).resolve_rc, 1);
  EXPECT_EQ(parse({"--serve", "--manifest", "m.tsv", "e"}).resolve_rc, 1);
}

TEST(CliParse, ManifestJobs) {
  const dgf_test::TempFile path(".tsv");
  {
    std::ofstream f(path);
    f << "# comment\n\n"
      << "a.fa\ta.gff3\n"
      << "dir with space/b.fa\tb out.tsv\r\n"
      << "  c.fa   c.bed  \n";
  }
  const auto p = parse({"--manifest", path, "e.json"});
  ASSERT_EQ(p.resolve_rc, -1);
  ASSERT_EQ(p.jobs.size(), 3u);
  EXPECT_EQ(p.jobs[0].fasta, "a.fa");
  EXPECT_EQ(p.jobs[0].output, "a.gff3");
  EXPECT_EQ(p.jobs[1].fasta, "dir with space/b.fa");
  EXPECT_EQ(p.jobs[1].output, "b out.tsv");
  EXPECT_EQ(p.jobs[2].fasta, "c.fa");
  EXPECT_EQ(p.jobs[2].output, "c.bed");
  EXPECT_EQ(p.model, "e.json");
}

TEST(CliParse, ManifestErrors) {
  const dgf_test::TempFile path(".tsv");
  {
    std::ofstream f(path.path());
    f << "only_one_field\n";
  }
  EXPECT_THROW(parse_manifest(path), std::runtime_error);
  {
    std::ofstream f(path);
    f << "# nothing\n";
  }
  EXPECT_THROW(parse_manifest(path), std::runtime_error);
  std::remove(path.c_str());
  EXPECT_THROW(parse_manifest(path), std::runtime_error); // missing file
}

TEST(CliJobs, SplitLineAndProtocolField) {
  GenomeJob j;
  EXPECT_TRUE(split_job_line("x.fa\ty.gff", j));
  EXPECT_EQ(j.fasta, "x.fa");
  EXPECT_EQ(j.output, "y.gff");
  EXPECT_TRUE(split_job_line("x.fa y.gff", j));
  EXPECT_EQ(j.output, "y.gff");
  EXPECT_FALSE(split_job_line("x.fa", j));
  EXPECT_FALSE(split_job_line("x.fa\t", j));
  EXPECT_EQ(protocol_field("a\nb\tc\rd"), "a\\nb\\tc\\rd");
  EXPECT_EQ(protocol_field("plain"), "plain");
}

TEST(CliLengthBins, Parse) {
  const auto p =
      parse({"--length-bins", "[[150, 0.80], [null,2e-1]]", "g", "e", "o"});
  ASSERT_EQ(p.rc, -1);
  EXPECT_TRUE(p.cli.length_bins_explicit);
  const auto &b = p.config.post_process.length_threshold_bins;
  ASSERT_EQ(b.size(), 2u);
  EXPECT_EQ(b[0].max_length, 150);
  EXPECT_FLOAT_EQ(b[0].threshold, 0.80f);
  EXPECT_EQ(b[1].max_length, std::numeric_limits<int>::max());
  for (const char *bad : {"[[150,0.8]", "[150,0.8]", "[[15x,0.8]]"})
    EXPECT_EQ(parse({"--length-bins", bad, "g", "e", "o"}).rc, 1) << bad;
}

// The command line over the sidecar (dgf_infer: parse_args, then
// merge_sidecar with sidecar_overrides): explicit flag > sidecar > default.
namespace {
dgf::PipelineConfig deployed_sidecar() {
  dgf::PipelineConfig l;
  l.model_path = "e";
  l.score_threshold = 0.3f;
  l.post_process.length_threshold_bins = {{150, 0.7f}, {500, 0.4f}};
  l.post_process.length_threshold_bins_gbm = {{500, 0.2f}};
  l.post_process.length_threshold_enabled = true;
  l.gbm_reranker_enabled = true;
  l.gbm_reranker_path = "e.reranker.bin";
  return l;
}
dgf::PipelineConfig merged(const std::vector<std::string> &args) {
  auto p = parse(args);
  EXPECT_EQ(p.rc, -1);
  p.config.merge_sidecar(deployed_sidecar(), true, sidecar_overrides(p.cli));
  return p.config;
}
} // namespace

TEST(CliSidecar, Overrides) {
  auto o = sidecar_overrides(parse({"g", "e", "o"}).cli);
  EXPECT_FALSE(o.threshold || o.length_bins || o.length_threshold ||
               o.no_reranker);
  o = sidecar_overrides(
      parse({"-t", "0.4", "--length-bins", "[[null,0.1]]",
             "--no-length-threshold", "--no-gbm", "g", "e", "o"})
          .cli);
  EXPECT_TRUE(o.threshold && o.length_bins && o.length_threshold &&
              o.no_reranker);
}

TEST(CliSidecar, SidecarBeatsDefault) {
  const auto c = merged({"g", "e", "o"});
  EXPECT_FLOAT_EQ(c.score_threshold, 0.3f);
  EXPECT_EQ(c.post_process.length_threshold_bins.size(), 2u);
  EXPECT_TRUE(c.post_process.length_threshold_enabled);
  EXPECT_TRUE(c.gbm_reranker_enabled);
  EXPECT_EQ(c.gbm_reranker_path, "e.reranker.bin");
}

TEST(CliSidecar, FlagsBeatSidecar) {
  auto c = merged({"-t", "0.45", "g", "e", "o"});
  EXPECT_FLOAT_EQ(c.score_threshold, 0.45f);
  c = merged({"--length-bins", "[[200,0.6],[null,0.1]]", "g", "e", "o"});
  ASSERT_EQ(c.post_process.length_threshold_bins.size(), 2u);
  EXPECT_EQ(c.post_process.length_threshold_bins[0].max_length, 200);
  EXPECT_TRUE(c.post_process.length_threshold_bins_gbm.empty());
  c = merged({"--no-length-threshold", "g", "e", "o"});
  EXPECT_FALSE(c.post_process.length_threshold_enabled);
  EXPECT_EQ(c.post_process.length_threshold_bins.size(), 2u);
  c = merged({"--no-gbm", "g", "e", "o"});
  EXPECT_TRUE(c.gbm_reranker_path.empty()); // no re-ranker
}

TEST(CliOutput, FormatAndSidecarPath) {
  EXPECT_EQ(output_format_for("auto", "x.gff3"), dgf::OutputFormat::GFF3);
  EXPECT_EQ(output_format_for("auto", "x.tsv"), dgf::OutputFormat::TSV);
  EXPECT_EQ(output_format_for("auto", "x.faa"), dgf::OutputFormat::FAA);
  EXPECT_EQ(output_format_for("gff", "x.csv"), dgf::OutputFormat::GFF3);
  EXPECT_EQ(output_format_for("bed", "x"), dgf::OutputFormat::BED);
  EXPECT_THROW(output_format_for("xml", "x"), std::runtime_error);
  EXPECT_EQ(sidecar_path("out/x.gff3", ".faa"), "out/x.faa");
  EXPECT_EQ(sidecar_path("out/x", ".faa"), "out/x.faa");
  EXPECT_EQ(sidecar_path("out.d/x", ".ffn"), "out.d/x.ffn");
  EXPECT_STREQ(format_extension(dgf::OutputFormat::GFF3), ".gff3");
  EXPECT_STREQ(format_extension(dgf::OutputFormat::TSV), ".tsv");
  EXPECT_STREQ(format_extension(dgf::OutputFormat::PARQUET), ".parquet");
}

TEST(CliOutput, ExtraFormatPaths) {
  CliOptions cli;
  cli.extra_formats = {dgf::OutputFormat::TSV, dgf::OutputFormat::BED};
  EXPECT_NO_THROW(check_extra_paths("out/x.gff3", cli));
  EXPECT_THROW(check_extra_paths("out/x.tsv", cli), std::runtime_error);
  EXPECT_THROW(check_extra_paths("out/x.bed", cli), std::runtime_error);
  cli.extra_formats.clear();
  EXPECT_NO_THROW(check_extra_paths("out/x.tsv", cli));
}

TEST(CliOutput, EnsureOutputDirCreatesParents) {
  const dgf_test::TempDir d;
  const std::string out = d.file("a/b/x.gff3");
  ensure_output_dir(out);
  EXPECT_TRUE(std::filesystem::is_directory(d.file("a/b")));
  ensure_output_dir(out);                       // existing: no-op
  EXPECT_NO_THROW(ensure_output_dir("x.gff3")); // no directory part
  // a regular file where a directory is needed
  { std::ofstream(d.file("f")) << "x"; }
  EXPECT_THROW(ensure_output_dir(d.file("f/x.gff3")), std::runtime_error);
}
