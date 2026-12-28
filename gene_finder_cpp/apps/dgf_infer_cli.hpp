// dgf_infer internals shared by its translation units (dgf_infer.cpp: main;
// dgf_infer_run.cpp: the driver steps, dgf_infer_run.hpp; dgf_infer_args.cpp:
// argument parsing; dgf_infer_output.cpp: output writers;
// dgf_infer_teardown.cpp: deferred driver teardown at exit).
#ifndef DGF_APPS_DGF_INFER_CLI_HPP
#define DGF_APPS_DGF_INFER_CLI_HPP

#include <functional>
#include <iosfwd>
#include <memory>
#include <string>
#include <vector>

#include "dgf/config.hpp"
#include "dgf/output_writer.hpp"
#include "dgf/post_processing.hpp"

namespace dgf_infer {

struct GenomeJob {
  std::string fasta;
  std::string output;
};

// Command-line options that do not live in dgf::PipelineConfig.
struct CliOptions {
  std::string output_format_str = "auto";
  // -f a,b,...: the formats after the first, each written next to the output
  // as <output-without-extension>.<format>, from the same scoring pass
  std::vector<dgf::OutputFormat> extra_formats;
  // Coordinate convention for CSV/TSV/Parquet start/stop. Default closed
  // (1-based inclusive, matching GFF3 and the Python CLI); GFF3/BED are
  // unaffected.
  dgf::CoordConvention coords = dgf::CoordConvention::Closed1;
  bool quiet = false;
  bool verbose = false;
  bool threshold_explicit = false;
  bool length_bins_explicit = false;
  bool length_threshold_explicit = false; // --[no-]length-threshold given
  bool no_gbm = false;
  bool want_faa_sidecar = false;
  bool want_ffn_sidecar = false;
  std::string manifest_path;
  int n_pipelines = 1;      // GPU pipelines per device; 0 = auto
  std::vector<int> devices; // --devices 0,1,... (default: -d)
  int shard_mode = 0;       // --shard-contigs: 0 auto, 1 on, -1 off
  bool serve_mode = false;  // --serve: jobs from stdin, engines stay loaded
  bool stats = false;       // --stats: a STATS line per genome on stdout
  // --partial-genes (partial_genes.hpp)
  dgf::PartialGenesMethod partial_method = dgf::PartialGenesMethod::On;
  // Not asked for on the command line: without assets, or with settings they
  // were not fitted under, the run goes on with complete genes only.
  bool partial_by_default = true;
  std::string partial_assets;
  std::vector<std::string> partial_params;
  std::string dump_raw_path;
  int dump_level = 2;
  bool dump_level_set = false; // --partial-dump-level given
};

// Parse the options (getopt) into `config` + `cli`. Returns -1 to go on, else
// the exit code (--help, --version, a bad value).
int parse_args(int argc, char *argv[], dgf::PipelineConfig &config,
               CliOptions &cli);
// The positional arguments (after parse_args): the jobs and the engine.
// Returns -1 to go on, else the exit code.
int resolve_jobs(int argc, char *argv[], CliOptions &cli,
                 std::vector<GenomeJob> &jobs, std::string &model_path);
// The help text (std::cout for --help, std::cerr on a usage error).
void print_usage(const char *program_name, std::ostream &os);
// Strict numbers: the whole text must be one int / finite float (std::stoi
// took "2k" as 2); throws std::invalid_argument / std::out_of_range.
int parse_int_arg(const std::string &text);
float parse_float_arg(const std::string &text);
// One '<fasta>\t<output>' job line (manifest or --serve stdin): split at tabs
// when the line has one (paths may hold spaces), else at whitespace. False
// when it has fewer than two fields.
bool split_job_line(const std::string &line, GenomeJob &job);
// A --serve protocol field: newline / tab / CR escaped as \n, \t, \r.
std::string protocol_field(const std::string &text);
std::vector<GenomeJob> parse_manifest(const std::string &path);
// The flags PipelineConfig::merge_sidecar keeps over the sidecar.
dgf::SidecarOverrides sidecar_overrides(const CliOptions &cli);

// Output (dgf_infer_output.cpp).
// The format of `output_path`: from its extension when `format` is "auto".
dgf::OutputFormat output_format_for(const std::string &format,
                                    const std::string &output_path);
std::string sidecar_path(const std::string &output, const char *ext);
// The file extension of a table format (".csv", ".tsv", ".gff3", ".bed",
// ".parquet"): the -f a,b,... side-cars are named with it.
const char *format_extension(dgf::OutputFormat fmt);
// Whether a job in format `fmt` writes a per-gene FASTA (.faa / .ffn as the
// output or as --faa / --ffn side-cars), i.e. needs the contigs.
bool writes_gene_fasta(dgf::OutputFormat fmt, const CliOptions &cli);
// Create the output file's parent directory (and its parents) if missing,
// like `mkdir -p`; throws std::runtime_error when that fails.
void ensure_output_dir(const std::string &output);
// -f a,b,...: throws std::runtime_error when a side-car format's file would be
// the output itself (an output named with a side-car format's extension).
void check_extra_paths(const std::string &output, const CliOptions &cli);

// The writers of one job: the main output (unless it is itself .faa / .ffn)
// and the per-gene FASTA ones. `contigs()` (the cleaned contigs by FASTA
// index, owned by the writers) is called only when a per-gene FASTA is
// written, before any output file is opened; `table` is the NCBI table
// (transl_table in the outputs, and what the proteins are translated with),
// `contig_tables` the one of each contig when they differ
// (InferencePipeline::contig_genetic_codes).
std::vector<std::shared_ptr<dgf::OutputWriter>>
make_writers(const std::string &output, dgf::OutputFormat fmt,
             const CliOptions &cli, bool partial, int table,
             const std::vector<std::uint8_t> &contig_tables,
             const std::function<std::vector<std::string>()> &contigs);

// Exit (dgf_infer_teardown.cpp).
void defer_driver_teardown(const std::vector<int> &devs);

} // namespace dgf_infer

#endif // DGF_APPS_DGF_INFER_CLI_HPP
