// dgf_infer: command-line parsing (options, positional arguments, the
// --manifest file, --length-bins) and the usage text.
#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <exception>
#include <fstream>
#include <getopt.h>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "dgf/config.hpp"
#include "dgf/defaults.hpp"
#include "dgf/output_writer.hpp"
#include "dgf/post_processing.hpp"

#include "dgf_infer_cli.hpp"

namespace dgf_infer {

namespace {

// Long-only option codes.
enum LongOnly {
  OPT_WIS = 0x100,
  OPT_NO_WIS,
  OPT_OVERLAP_BUDGET,
  OPT_WIS_WEIGHT,
  OPT_WIS_PER_STRAND,
  OPT_LENGTH_THRESHOLD,
  OPT_NO_LENGTH_THRESHOLD,
  OPT_LENGTH_BINS,
  OPT_MANIFEST,
  OPT_GENETIC_CODE,
  OPT_TWO_TABLE,
  OPT_COORDS,
  OPT_KEEP_ARGMAX_WITH_WIS,
  OPT_NO_KEEP_ARGMAX_WITH_WIS,
  OPT_NO_GBM,
  OPT_FAA,
  OPT_FFN,
  OPT_PIPELINES,
  OPT_DEVICES,
  OPT_SHARD,
  OPT_SERVE,
  OPT_PARTIAL_GENES,
  OPT_NO_PARTIAL_GENES,
  OPT_PARTIAL_ASSETS,
  OPT_PARTIAL_PARAM,
  OPT_PARTIAL_BACKEND,
  OPT_DUMP_RAW,
  OPT_DUMP_LEVEL,
  OPT_VERSION,
  OPT_STATS,
};

// The long option name of `code` (for error messages).
std::string option_name(int code, const struct option *long_options) {
  if (code < 0x100 && code > 0)
    return std::string("-") + static_cast<char>(code);
  for (const struct option *o = long_options; o->name; ++o)
    if (o->val == code)
      return std::string("--") + o->name;
  return "?";
}

} // namespace

int parse_int_arg(const std::string &text) {
  const char *b = text.data(), *e = text.data() + text.size();
  if (b != e && *b == '+')
    ++b;
  int v = 0;
  const auto r = std::from_chars(b, e, v);
  if (r.ec == std::errc::result_out_of_range)
    throw std::out_of_range("'" + text + "' is out of range");
  if (b == e || r.ec != std::errc() || r.ptr != e)
    throw std::invalid_argument("'" + text + "' is not an integer");
  return v;
}

float parse_float_arg(const std::string &text) {
  const char *b = text.data(), *e = text.data() + text.size();
  if (b != e && *b == '+')
    ++b;
  float v = 0.0f;
  const auto r = std::from_chars(b, e, v);
  if (r.ec == std::errc::result_out_of_range)
    throw std::out_of_range("'" + text + "' is out of range");
  if (b == e || r.ec != std::errc() || r.ptr != e || !std::isfinite(v))
    throw std::invalid_argument("'" + text + "' is not a number");
  return v;
}

bool split_job_line(const std::string &line, GenomeJob &job) {
  // A tab-separated line splits at tabs (paths may contain spaces); a line
  // without a tab at any whitespace (space-separated form).
  auto trim = [](std::string v) {
    const auto a = v.find_first_not_of(" \t\r\n");
    if (a == std::string::npos)
      return std::string();
    const auto z = v.find_last_not_of(" \t\r\n");
    return v.substr(a, z - a + 1);
  };
  std::string fasta, output;
  if (line.find('\t') != std::string::npos) {
    std::vector<std::string> fields;
    std::stringstream ss(line);
    for (std::string f; std::getline(ss, f, '\t');)
      if (!trim(f).empty())
        fields.push_back(trim(f));
    if (fields.size() < 2)
      return false;
    fasta = fields[0];
    output = fields[1];
  } else {
    std::istringstream iss(line);
    if (!(iss >> fasta >> output))
      return false;
  }
  job.fasta = std::move(fasta);
  job.output = std::move(output);
  return true;
}

std::string protocol_field(const std::string &text) {
  std::string out;
  out.reserve(text.size());
  for (char c : text) {
    if (c == '\n')
      out += "\\n";
    else if (c == '\t')
      out += "\\t";
    else if (c == '\r')
      out += "\\r";
    else
      out += c;
  }
  return out;
}

// Parse a manifest file containing one ``<fasta>\t<output>`` per line (or
// space-separated). Comments start with '#'. Empty lines are skipped.
std::vector<GenomeJob> parse_manifest(const std::string &path) {
  std::ifstream f(path);
  if (!f.is_open())
    throw std::runtime_error("Cannot open manifest file: " + path);

  std::vector<GenomeJob> jobs;
  std::string line;
  int line_no = 0;
  while (std::getline(f, line)) {
    line_no++;
    auto first = line.find_first_not_of(" \t\r\n");
    if (first == std::string::npos || line[first] == '#')
      continue;
    GenomeJob job;
    if (!split_job_line(line, job)) {
      throw std::runtime_error("Manifest " + path + " line " +
                               std::to_string(line_no) +
                               ": expected '<fasta>\\t<output>'");
    }
    jobs.push_back(std::move(job));
  }
  if (jobs.empty())
    throw std::runtime_error("Manifest " + path + " contains no jobs");
  return jobs;
}

dgf::SidecarOverrides sidecar_overrides(const CliOptions &cli) {
  dgf::SidecarOverrides o;
  o.threshold = cli.threshold_explicit;
  o.length_bins = cli.length_bins_explicit;
  o.length_threshold = cli.length_threshold_explicit;
  o.no_reranker = cli.no_gbm;
  return o;
}

void print_usage(const char *program_name, std::ostream &os) {
  // the program's file name (the help reads the same however it is invoked)
  std::string prog = program_name ? program_name : "dgf_infer";
  if (const auto slash = prog.rfind('/'); slash != std::string::npos)
    prog = prog.substr(slash + 1);
  os << "Usage: " << prog
     << " [OPTIONS] <fasta_file> <model_engine> <output_file>\n"
     << "       " << prog << " [OPTIONS] --manifest <jobs.tsv> <model_engine>\n"
     << "       " << prog << " [OPTIONS] --serve <model_engine>\n\n"
     << "DeepGeneFinder C++/CUDA Inference Engine\n\n"
     << "Single-genome positional arguments:\n"
     << "  fasta_file      Input FASTA file (plain or gzip-compressed)\n"
     << "  model_engine    Engine sidecar <stem>.singlepass.json (gene-finder "
        "deploy)\n"
     << "  output_file     Output predictions file\n\n"
     << "Multi-genome streaming (--manifest):\n"
     << "  Pass a TSV file with one '<fasta>\\t<output>' per line. The CLI\n"
     << "  loads the model once, scores genomes sequentially on the GPU, and\n"
     << "  overlaps each genome's CPU post-processing with GPU scoring of\n"
     << "  the next genome via a background worker thread.\n\n"
     << "Persistent server (--serve):\n"
     << "  Loads the engines once, then reads one '<fasta>\\t<output>' job "
        "per\n"
     << "  stdin line and prints 'DONE\\t<output>\\t<genes>\\t<ms>' or\n"
     << "  'ERROR\\t<output>\\t<message>' per job on stdout; EOF exits.\n\n"
     << "Options:\n"
     << "  -h, --help              Show this help message\n"
     << "      --version           Print the engine version and exit\n"
     << "  -t, --threshold F       Scalar score threshold (default: from "
        "the sidecar,\n"
     << "                          else " << dgf::defaults::kScoreThreshold
     << "); implies --no-length-threshold "
        "unless\n"
     << "                          --length-threshold is given (then an "
        "error)\n"
     << "  -m, --min-orf N         Minimum ORF length (default: "
     << dgf::defaults::kMinOrfLen << ")\n"
     << "  -M, --max-orf N         Maximum ORF length (default: "
     << dgf::defaults::kMaxOrfLen << ")\n"
     << "  -d, --device N          CUDA device ID (default: 0)\n"
     << "  -f, --format FMT        Output format: csv, tsv, gff3, bed, "
        "parquet, faa,\n"
     << "                          ffn (default: auto, from the extension; "
        "parquet\n"
     << "                          needs a -DDGF_WITH_PARQUET=ON build). A "
        "list, e.g.\n"
     << "                          gff3,tsv: the output in the first, the "
        "others next\n"
     << "                          to it as <output-without-extension>.<fmt>"
        "\n"
     << "      --faa               Also write the predicted proteins as\n"
     << "                          <output-without-extension>.faa\n"
     << "      --ffn               Also write the predicted CDS nucleotides "
        "as\n"
     << "                          <output-without-extension>.ffn\n"
     << "      --coords CONV       CSV/TSV/Parquet coordinates: closed "
        "(1-based, default) | half-open (0-based)\n"
     << "  -a, --all-orfs          Keep candidates below the scalar -t gate "
        "(per-stop\n"
     << "                          argmax, WIS and length thresholds still "
        "apply)\n"
     << "  -K, --top-k-per-stop-frame N  Pre-scoring: keep K longest ORFs\n"
     << "                          per (seq, strand, frame, bio_stop) group\n"
     << "                          (default: 0 = off)\n"
     << "      --wis               Enable genome-wide WIS overlap resolver "
        "(default)\n"
     << "      --no-wis            Disable WIS\n"
     << "      --overlap-budget N  WIS overlap budget in bp (default: "
     << dgf::defaults::kWisOverlapBudget << ")\n"
     << "      --wis-weight FN     WIS weight: score_x_length | score | "
        "length\n"
     << "                          (default: score_x_length)\n"
     << "      --wis-per-strand    Per-strand WIS (default: cross-strand)\n"
     << "      --no-keep-argmax-with-wis  WIS over every candidate start "
        "(default:\n"
     << "                          per-stop argmax, then WIS; "
        "--keep-argmax-with-wis\n"
     << "                          is accepted and is the default; needs "
        "--no-gbm:\n"
     << "                          the re-ranker requires the argmax)\n"
     << "      --no-gbm            Turn the coding re-ranker off on every "
        "contig\n"
     << "                          (default: it runs on contigs >= 100 kb; "
        "= Python\n"
     << "                          predict --reranker off); uses the base "
        "length\n"
     << "                          thresholds\n"
     << "      --length-threshold  Enable length-conditional thresholds "
        "(default)\n"
     << "      --no-length-threshold  Disable length-conditional thresholds\n"
     << "      --length-bins JSON  Override bins (default: the sidecar's)\n"
     << "      --manifest FILE     Multi-genome manifest TSV (<fasta> "
        "<output>;\n"
     << "                          one genome at a time per pipeline)\n"
     << "      --pipelines N|auto  GPU pipelines per device: genomes run in "
        "parallel,\n"
     << "                          a large FASTA's contigs are split across "
        "them\n"
     << "                          (auto: tuned record in the sidecar + free "
        "VRAM)\n"
     << "      --devices LIST      CUDA devices to use, e.g. 0,1 (default: "
        "-d)\n"
     << "      --serve             Keep engines loaded; read '<fasta> "
        "<output>' jobs\n"
     << "                          from stdin, print DONE/ERROR per job (EOF "
        "exits)\n"
     << "      --shard-contigs M   auto|on|off: split one genome's contigs "
        "over the\n"
     << "                          pipelines (auto: when genomes < "
        "pipelines)\n"
     << "      --genetic-code C    contig (default): one NCBI table per file, "
        "and its own for\n"
     << "                          a contig with strong evidence; file (or 0): "
        "one per\n"
     << "                          file; 4, 11, 15 or 25: that table\n"
     << "      --two-table-scoring Score the contigs whose table is unclear "
        "under tables 11\n"
     << "                          and 4, keep the better (with "
        "--genetic-code contig)\n"
     << "      --stats             Print a line per genome once its files "
        "are written:\n"
     << "                          STATS, then tab-separated fasta=, output=, "
        "contigs=,\n"
     << "                          bp=, genetic_code=, genes=, partial_genes=, "
        "ms=\n"
     << "                          (--genetic-code contig: and contig_tables=, "
        "the contigs\n"
     << "                          per table)\n"
     << "                          (also with -q)\n"
     << "  -q, --quiet             Suppress progress output\n"
     << "  -v, --verbose           Verbose output\n"
     << "\n"
     << "Partial genes (on by default):\n"
     << "      --no-partial-genes  Complete genes only, without the 'partial' "
        "column\n"
     << "      --partial-genes     Also call genes cut by a contig edge: "
        "5'-open,\n"
     << "                          3'-open and both-open. GFF3 "
        "marks them\n"
     << "                          partial=XY (Prodigal convention) + "
        "start_type=Edge\n"
     << "                          when the 5' end is open; CSV/TSV/BED/"
        "Parquet gain a\n"
     << "                          'partial' column; .faa/.ffn headers gain "
        "partial=XY.\n"
     << "                          Needs the model the assets were fitted "
        "to (<stem>.partial/),\n"
     << "                          length thresholds, WIS and -m at their "
        "defaults, no\n"
     << "                          smaller -M, the per-stop argmax, no "
        "--all-orfs /\n"
     << "                          --top-k-per-stop-frame.\n"
     << "                          Without the option, partial genes are off, "
        "with a\n"
     << "                          warning, where these do not hold; with it "
        "that is an\n"
     << "                          error.\n"
     << "      --partial-assets DIR  Partial-gene assets (v3_bundle.json + "
        "v3_hexamer.bin).\n"
     << "                          Default: the dir recorded in the sidecar "
        "by\n"
     << "                          'gene-finder deploy', else "
        "<engine-stem>.partial/\n"
     << "\n"
     << "Developer options (partial genes; not needed for normal use):\n"
     << "      --partial-param K=V   Override a bundle parameter (tp5, s5, "
        "dc, tp3, use_p3,\n"
     << "                          s53, t53, lock_min_len); repeatable. "
        "Changes the calls.\n"
     << "      --partial-dump FILE   Parity dump vs the Python reference "
        "(JSON Lines,\n"
     << "                          .gz = gzip; one input FASTA only)\n"
     << "      --partial-dump-level N  Dump detail 0|1|2 (default 2: + "
        "feature rows)\n"
     << "      --partial-backend B   auto (default) | cpu | cuda: where the "
        "GBM "
        "scoring\n"
     << "                          (auto: CUDA for >= 4096 rows, else CPU) "
        "and "
        "the 3'-open\n"
     << "                          scan (auto: CUDA) run. Identical output.\n"
     << "\n"
     << "Examples (<stem>.singlepass.json: the engine sidecar 'gene-finder "
        "deploy'\n"
     << "writes):\n"
     << "  " << prog << " genome.fasta <stem>.singlepass.json out.gff3\n"
     << "  " << prog << " --faa genome.fasta <stem>.singlepass.json out.tsv\n"
     << "  " << prog << " --manifest genomes.tsv <stem>.singlepass.json\n"
     << "  " << prog
     << " --pipelines auto contigs.fa <stem>.singlepass.json out.gff3\n"
     << "  " << prog
     << " --no-partial-genes contigs.fa <stem>.singlepass.json out.gff3\n"
     << "  " << prog << " --serve <stem>.singlepass.json < jobs.tsv\n";
}

namespace {

// -f FMT or -f FMT1,FMT2,...: the first is the output's format, the others
// table formats written next to it (--faa / --ffn for the per-gene FASTA).
void parse_formats(const std::string &text, CliOptions &cli) {
  cli.extra_formats.clear();
  if (text.find(',') == std::string::npos) {
    cli.output_format_str = text;
    return;
  }
  std::vector<dgf::OutputFormat> all;
  size_t pos = 0;
  for (;;) {
    const size_t comma = text.find(',', pos);
    const std::string name = text.substr(pos, comma - pos);
    const auto fmt = dgf::OutputWriter::format_from_name(name);
    if (!fmt)
      throw std::invalid_argument("unknown format '" + name + "'");
    if (std::find(all.begin(), all.end(), *fmt) != all.end())
      throw std::invalid_argument("'" + name + "' is listed twice");
    if (!all.empty() &&
        (*fmt == dgf::OutputFormat::FAA || *fmt == dgf::OutputFormat::FFN))
      throw std::invalid_argument("'" + name +
                                  "' after the first format: use --" + name);
    all.push_back(*fmt);
    if (comma == std::string::npos)
      break;
    pos = comma + 1;
  }
  cli.output_format_str = text.substr(0, text.find(','));
  cli.extra_formats.assign(all.begin() + 1, all.end());
}

} // namespace

int parse_args(int argc, char *argv[], dgf::PipelineConfig &config,
               CliOptions &cli) {
  static struct option long_options[] = {
      {"help", no_argument, nullptr, 'h'},
      {"version", no_argument, nullptr, OPT_VERSION},
      {"threshold", required_argument, nullptr, 't'},
      {"min-orf", required_argument, nullptr, 'm'},
      {"max-orf", required_argument, nullptr, 'M'},
      {"device", required_argument, nullptr, 'd'},
      {"format", required_argument, nullptr, 'f'},
      {"all-orfs", no_argument, nullptr, 'a'},
      {"top-k-per-stop-frame", required_argument, nullptr, 'K'},
      {"quiet", no_argument, nullptr, 'q'},
      {"verbose", no_argument, nullptr, 'v'},
      {"wis", no_argument, nullptr, OPT_WIS},
      {"pipelines", required_argument, nullptr, OPT_PIPELINES},
      {"devices", required_argument, nullptr, OPT_DEVICES},
      {"shard-contigs", required_argument, nullptr, OPT_SHARD},
      {"serve", no_argument, nullptr, OPT_SERVE},
      {"stats", no_argument, nullptr, OPT_STATS},
      {"no-wis", no_argument, nullptr, OPT_NO_WIS},
      {"overlap-budget", required_argument, nullptr, OPT_OVERLAP_BUDGET},
      {"wis-weight", required_argument, nullptr, OPT_WIS_WEIGHT},
      {"wis-per-strand", no_argument, nullptr, OPT_WIS_PER_STRAND},
      {"keep-argmax-with-wis", no_argument, nullptr, OPT_KEEP_ARGMAX_WITH_WIS},
      {"no-keep-argmax-with-wis", no_argument, nullptr,
       OPT_NO_KEEP_ARGMAX_WITH_WIS},
      {"no-gbm", no_argument, nullptr, OPT_NO_GBM},
      {"faa", no_argument, nullptr, OPT_FAA},
      {"ffn", no_argument, nullptr, OPT_FFN},
      {"length-threshold", no_argument, nullptr, OPT_LENGTH_THRESHOLD},
      {"no-length-threshold", no_argument, nullptr, OPT_NO_LENGTH_THRESHOLD},
      {"length-bins", required_argument, nullptr, OPT_LENGTH_BINS},
      {"manifest", required_argument, nullptr, OPT_MANIFEST},
      {"genetic-code", required_argument, nullptr, OPT_GENETIC_CODE},
      {"two-table-scoring", no_argument, nullptr, OPT_TWO_TABLE},
      {"coords", required_argument, nullptr, OPT_COORDS},
      {"partial-genes", no_argument, nullptr, OPT_PARTIAL_GENES},
      {"no-partial-genes", no_argument, nullptr, OPT_NO_PARTIAL_GENES},
      {"partial-assets", required_argument, nullptr, OPT_PARTIAL_ASSETS},
      // developer options
      {"partial-param", required_argument, nullptr, OPT_PARTIAL_PARAM},
      {"partial-dump", required_argument, nullptr, OPT_DUMP_RAW},
      {"partial-dump-level", required_argument, nullptr, OPT_DUMP_LEVEL},
      {"partial-backend", required_argument, nullptr, OPT_PARTIAL_BACKEND},
      {nullptr, 0, nullptr, 0}};

  int opt;
  int option_index = 0;

  while ((opt = getopt_long(argc, argv, "ht:m:M:d:f:aK:qv", long_options,
                            &option_index)) != -1) {
    try {
      switch (opt) {
      case 'h':
        print_usage(argv[0], std::cout);
        return 0;
      case OPT_VERSION:
        std::cout << "dgf_infer " << DGF_VERSION << " (CUDA runtime "
                  << CUDART_VERSION / 1000 << "."
                  << (CUDART_VERSION % 1000) / 10 << ")" << std::endl;
        return 0;
      case 't':
        config.score_threshold = parse_float_arg(optarg);
        cli.threshold_explicit = true;
        break;
      case 'm':
        config.min_orf_len = parse_int_arg(optarg);
        break;
      case 'M':
        config.max_orf_len = parse_int_arg(optarg);
        break;
      case 'd':
        config.device_id = parse_int_arg(optarg);
        break;
      case 'f':
        parse_formats(optarg, cli);
        break;
      case 'a':
        config.save_all_orfs = true;
        break;
      case 'K':
        config.top_k_per_stop_frame = parse_int_arg(optarg);
        break;
      case 'q':
        cli.quiet = true;
        break;
      case 'v':
        cli.verbose = true;
        break;
      case OPT_WIS:
        config.post_process.wis_enabled = true;
        break;
      case OPT_PIPELINES:
        // "auto" (0): sized per device from the engine's tuned record + free
        // VRAM
        if (std::string(optarg) == "auto") {
          cli.n_pipelines = 0;
        } else {
          cli.n_pipelines = parse_int_arg(optarg);
          if (cli.n_pipelines < 1) {
            std::cerr << "Error: --pipelines must be 'auto' or >= 1\n";
            return 1;
          }
        }
        break;
      case OPT_SERVE:
        cli.serve_mode = true;
        break;
      case OPT_SHARD: {
        const std::string v = optarg;
        if (v != "auto" && v != "on" && v != "off") {
          std::cerr << "Error: --shard-contigs must be 'auto', 'on' or 'off'\n";
          return 1;
        }
        cli.shard_mode = v == "on" ? 1 : (v == "off" ? -1 : 0);
        break;
      }
      case OPT_DEVICES: {
        cli.devices.clear();
        std::stringstream ss(optarg);
        for (std::string tok; std::getline(ss, tok, ',');)
          if (!tok.empty())
            cli.devices.push_back(parse_int_arg(tok));
        break;
      }
      case OPT_NO_WIS:
        config.post_process.wis_enabled = false;
        break;
      case OPT_OVERLAP_BUDGET:
        config.post_process.wis_overlap_budget = parse_int_arg(optarg);
        if (config.post_process.wis_overlap_budget < 0) {
          std::cerr << "Error: --overlap-budget must be >= 0\n";
          return 1;
        }
        break;
      case OPT_WIS_WEIGHT:
        // checked now, not after the genome has been scored
        if (!dgf::wis_weight_fn_valid(optarg)) {
          std::cerr << "Error: --wis-weight must be score_x_length, score or "
                       "length (got '"
                    << optarg << "')\n";
          return 1;
        }
        config.post_process.wis_weight_fn = optarg;
        break;
      case OPT_WIS_PER_STRAND:
        config.post_process.wis_cross_strand = false;
        break;
      case OPT_KEEP_ARGMAX_WITH_WIS:
        config.keep_argmax_with_wis = true;
        break;
      case OPT_NO_KEEP_ARGMAX_WITH_WIS:
        config.keep_argmax_with_wis = false;
        break;
      case OPT_NO_GBM:
        cli.no_gbm = true;
        break;
      case OPT_FAA:
        cli.want_faa_sidecar = true;
        break;
      case OPT_STATS:
        cli.stats = true;
        break;
      case OPT_FFN:
        cli.want_ffn_sidecar = true;
        break;
      case OPT_LENGTH_THRESHOLD:
        cli.length_threshold_explicit = true;
        config.post_process.length_threshold_enabled = true;
        break;
      case OPT_NO_LENGTH_THRESHOLD:
        cli.length_threshold_explicit = true;
        config.post_process.length_threshold_enabled = false;
        break;
      case OPT_LENGTH_BINS:
        cli.length_bins_explicit = true;
        config.post_process.length_threshold_bins =
            dgf::parse_length_bins(optarg);
        break;
      case OPT_MANIFEST:
        cli.manifest_path = optarg;
        break;
      case OPT_GENETIC_CODE: {
        const std::string text = optarg;
        const int code = text == "contig"  ? dgf::kGeneticCodeContig
                         : text == "file" ? dgf::kGeneticCodeFile
                                          : parse_int_arg(text);
        if (code != dgf::kGeneticCodeFile && text != "contig" &&
            !dgf::is_genetic_table(code)) {
          std::cerr << "Error: --genetic-code must be contig, file (or 0), 4, "
                       "11, 15, or 25\n";
          return 1;
        }
        config.genetic_code = code;
        break;
      }
      case OPT_COORDS: {
        std::string c = optarg;
        if (c == "closed") {
          cli.coords = dgf::CoordConvention::Closed1;
        } else if (c == "half-open" || c == "half_open") {
          cli.coords = dgf::CoordConvention::HalfOpen0;
        } else {
          std::cerr << "Error: --coords must be 'closed' or 'half-open'\n";
          return 1;
        }
        break;
      }
      case OPT_TWO_TABLE:
        config.two_table_scoring = true;
        break;
      case OPT_PARTIAL_GENES:
        cli.partial_method = dgf::PartialGenesMethod::On;
        cli.partial_by_default = false;
        break;
      case OPT_NO_PARTIAL_GENES:
        cli.partial_method = dgf::PartialGenesMethod::None;
        cli.partial_by_default = false;
        break;
      case OPT_PARTIAL_ASSETS:
        cli.partial_assets = optarg;
        break;
      case OPT_PARTIAL_PARAM:
        cli.partial_params.push_back(optarg);
        break;
      case OPT_PARTIAL_BACKEND: { // GBM + 3'-open backend: auto | cpu | cuda
        const std::string b = optarg;
        if (b != "auto" && b != "cpu" && b != "cuda") {
          std::cerr << "Error: --partial-backend must be 'auto', 'cpu' or "
                       "'cuda' (got '"
                    << b << "')\n";
          return 1;
        }
        cli.partial_params.push_back("gbm_backend=" + b);
        cli.partial_params.push_back("open3_backend=" + b);
        break;
      }
      case OPT_DUMP_RAW:
        cli.dump_raw_path = optarg;
        break;
      case OPT_DUMP_LEVEL:
        cli.dump_level = parse_int_arg(optarg);
        cli.dump_level_set = true;
        if (cli.dump_level < 0 || cli.dump_level > 2) {
          std::cerr << "Error: --partial-dump-level must be 0, 1 or 2\n";
          return 1;
        }
        break;
      default: // getopt has printed what is wrong
        print_usage(argv[0], std::cerr);
        return 1;
      }
    } catch (const std::exception &e) {
      std::cerr << "Error: invalid value for " << option_name(opt, long_options)
                << ": " << e.what() << "\n";
      return 1;
    }
  }
  if (config.two_table_scoring &&
      config.genetic_code != dgf::kGeneticCodeContig) {
    std::cerr << "Error: --two-table-scoring needs --genetic-code contig\n";
    return 1;
  }
  if (!cli.dump_raw_path.empty() || !cli.partial_params.empty() ||
      !cli.partial_assets.empty() || cli.dump_level_set) {
    if (cli.partial_method != dgf::PartialGenesMethod::On) {
      std::cerr << "Error: --partial-assets / --partial-dump / "
                   "--partial-dump-level / --partial-param / --partial-backend "
                   "cannot be combined with --no-partial-genes\n";
      return 1;
    }
    cli.partial_by_default = false; // these options ask for partial genes
  }
  return -1;
}

int resolve_jobs(int argc, char *argv[], CliOptions &cli,
                 std::vector<GenomeJob> &jobs, std::string &model_path) {
  const int n_pos = argc - optind;
  const bool single = cli.serve_mode || !cli.manifest_path.empty();
  const int want = single ? 1 : 3;
  if (n_pos != want) {
    if (cli.serve_mode)
      std::cerr << "Error: --serve takes exactly one positional argument, "
                   "<model_engine>";
    else if (single)
      std::cerr << "Error: --manifest takes exactly one positional argument, "
                   "<model_engine>";
    else
      std::cerr << "Error: expected 3 positional arguments, <fasta_file> "
                   "<model_engine> <output_file>";
    std::cerr << " (got " << n_pos << (n_pos == 1 ? " argument" : " arguments");
    for (int k = optind; k < argc; ++k)
      std::cerr << (k == optind ? ": " : " ") << argv[k];
    std::cerr << ")\n\n";
    print_usage(argv[0], std::cerr);
    return 1;
  }
  if (cli.serve_mode) {
    if (!cli.manifest_path.empty()) {
      std::cerr << "Error: --serve and --manifest are mutually exclusive\n";
      return 1;
    }
    model_path = argv[optind];
    cli.quiet = true; // stdout carries only DONE/ERROR lines
  } else if (!cli.manifest_path.empty()) {
    model_path = argv[optind];
    try {
      jobs = parse_manifest(cli.manifest_path);
    } catch (const std::exception &e) {
      std::cerr << "Error: " << e.what() << std::endl;
      return 1;
    }
  } else {
    jobs.push_back({argv[optind], argv[optind + 2]});
    model_path = argv[optind + 1];
  }
  return -1;
}

} // namespace dgf_infer
