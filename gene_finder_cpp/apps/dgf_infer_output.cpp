// dgf_infer: output helpers (format resolution, per-gene FASTA side-car paths).
#include <filesystem>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include "dgf/output_writer.hpp"
#include "dgf/protein.hpp"

#include "dgf_infer_cli.hpp"

namespace dgf_infer {

dgf::OutputFormat output_format_for(const std::string &output_format_str,
                                    const std::string &output_path) {
  if (output_format_str == "auto")
    return dgf::OutputWriter::detect_format(output_path);
  if (const auto fmt = dgf::OutputWriter::format_from_name(output_format_str))
    return *fmt;
  throw std::runtime_error("Unknown output format: " + output_format_str);
}

// Replace the output path's extension with `ext` (appends when there is none).
// Used for the --faa / --ffn side-cars so each manifest job gets its own
// per-gene FASTA.
std::string sidecar_path(const std::string &output, const char *ext) {
  const size_t slash = output.find_last_of('/');
  const size_t dot = output.rfind('.');
  if (dot == std::string::npos || (slash != std::string::npos && dot < slash))
    return output + ext;
  return output.substr(0, dot) + ext;
}

const char *format_extension(dgf::OutputFormat fmt) {
  switch (fmt) {
  case dgf::OutputFormat::CSV:
    return ".csv";
  case dgf::OutputFormat::TSV:
    return ".tsv";
  case dgf::OutputFormat::GFF3:
    return ".gff3";
  case dgf::OutputFormat::BED:
    return ".bed";
  case dgf::OutputFormat::PARQUET:
    return ".parquet";
  case dgf::OutputFormat::FAA:
    return ".faa";
  case dgf::OutputFormat::FFN:
    return ".ffn";
  }
  return "";
}

void check_extra_paths(const std::string &output, const CliOptions &cli) {
  for (const dgf::OutputFormat extra : cli.extra_formats)
    if (sidecar_path(output, format_extension(extra)) == output)
      throw std::runtime_error(
          "-f: the " + std::string(format_extension(extra) + 1) +
          " output would overwrite " + output +
          "; name the output with the first format's extension");
}

void ensure_output_dir(const std::string &output) {
  const std::filesystem::path dir = std::filesystem::path(output).parent_path();
  if (dir.empty())
    return;
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  if (ec)
    throw std::runtime_error("Cannot create output directory '" + dir.string() +
                             "': " + ec.message());
}

bool writes_gene_fasta(dgf::OutputFormat fmt, const CliOptions &cli) {
  return fmt == dgf::OutputFormat::FAA || fmt == dgf::OutputFormat::FFN ||
         cli.want_faa_sidecar || cli.want_ffn_sidecar;
}

std::vector<std::shared_ptr<dgf::OutputWriter>>
make_writers(const std::string &output, dgf::OutputFormat fmt,
             const CliOptions &cli, bool partial, int table,
             const std::vector<std::uint8_t> &contig_tables,
             const std::function<std::vector<std::string>()> &contigs_fn) {
  ensure_output_dir(output); // (the side-cars share its directory)
  const bool faa_main = fmt == dgf::OutputFormat::FAA;
  const bool ffn_main = fmt == dgf::OutputFormat::FFN;
  const bool want_faa = faa_main || cli.want_faa_sidecar;
  const bool want_ffn = ffn_main || cli.want_ffn_sidecar;
  std::vector<std::shared_ptr<dgf::OutputWriter>> writers;
  if (want_faa || want_ffn) {
    // Each per-gene FASTA writer owns its contigs: only .faa + .ffn together
    // need a second copy.
    auto contigs = contigs_fn();
    if (!faa_main && !ffn_main)
      writers.push_back(dgf::OutputWriter::create(
          output, fmt, cli.coords, partial, table, contig_tables));
    if (want_faa) {
      auto faa = std::make_shared<dgf::FaaWriter>(
          faa_main ? output : sidecar_path(output, ".faa"),
          want_ffn ? contigs : std::move(contigs), table);
      faa->set_contig_tables(contig_tables);
      writers.push_back(std::move(faa));
    }
    if (want_ffn)
      writers.push_back(std::make_shared<dgf::FfnWriter>(
          ffn_main ? output : sidecar_path(output, ".ffn"),
          std::move(contigs)));
  } else {
    writers.push_back(dgf::OutputWriter::create(output, fmt, cli.coords,
                                                partial, table, contig_tables));
  }
  for (const dgf::OutputFormat extra : cli.extra_formats) // -f a,b,...
    writers.push_back(dgf::OutputWriter::create(
        sidecar_path(output, format_extension(extra)), extra, cli.coords,
        partial, table, contig_tables));
  return writers;
}

} // namespace dgf_infer
