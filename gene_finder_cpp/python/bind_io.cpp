// dgf_cpp bindings: output formats, the prediction / protein writers.
#include "bind_common.hpp"

namespace dgf_py {

void bind_io(py::module_ &m) {
  // ========================================================================
  // Output Writers
  // ========================================================================

  py::enum_<dgf::OutputFormat>(m, "OutputFormat")
      .value("CSV", dgf::OutputFormat::CSV)
      .value("TSV", dgf::OutputFormat::TSV)
      .value("GFF3", dgf::OutputFormat::GFF3)
      .value("BED", dgf::OutputFormat::BED)
      .value("PARQUET", dgf::OutputFormat::PARQUET)
      .value("FAA", dgf::OutputFormat::FAA)
      .value("FFN", dgf::OutputFormat::FFN);

  py::enum_<dgf::CoordConvention>(m, "CoordConvention")
      .value("HalfOpen0", dgf::CoordConvention::HalfOpen0)
      .value("Closed1", dgf::CoordConvention::Closed1);

  // ========================================================================
  // Utility Functions
  // ========================================================================

  m.def(
      "write_predictions",
      [](const std::vector<dgf::GenePrediction> &predictions,
         const std::string &output_path,
         const std::vector<std::string> &sequence_ids, dgf::OutputFormat format,
         dgf::CoordConvention coords) {
        auto writer = dgf::OutputWriter::create(output_path, format, coords);
        writer->write(predictions, sequence_ids);
        writer->close();
      },
      py::arg("predictions"), py::arg("output_path"),
      py::arg("sequence_ids") = std::vector<std::string>(),
      py::arg("format") = dgf::OutputFormat::CSV,
      py::arg("coords") = dgf::CoordConvention::HalfOpen0,
      py::call_guard<py::gil_scoped_release>(),
      "Write predictions to file. CSV/TSV/Parquet coordinates default to "
      "coords=HalfOpen0 (0-based half-open) here, unlike dgf_infer's "
      "--coords default (closed, 1-based); GFF3 is always 1-based closed and "
      "BED 0-based half-open.");

  m.def("detect_output_format", &dgf::OutputWriter::detect_format,
        py::arg("path"), "Detect output format from file extension.");

  m.def("translate_cds", &dgf::translate_cds, py::arg("cds"),
        py::arg("table") = 11, py::arg("force_met_start") = true,
        py::call_guard<py::gil_scoped_release>(),
        "Translate a CDS (start codon first, terminal stop last, biological "
        "orientation) under NCBI table 11/4/25. Mirrors "
        "gene_finder.inference.protein.translate_cds.");

  m.def(
      "write_faa",
      [](const std::vector<dgf::GenePrediction> &predictions,
         const std::string &output_path,
         const std::vector<std::string> &sequence_ids,
         std::vector<std::string> sequences, int genetic_code, int line_width,
         std::vector<std::string> file_stems,
         std::vector<std::uint8_t> contig_tables) {
        dgf::FaaWriter writer(output_path, std::move(sequences), genetic_code,
                              line_width);
        writer.set_contig_tables(std::move(contig_tables));
        writer.set_file_stems(std::move(file_stems));
        writer.write(predictions, sequence_ids);
        writer.close();
      },
      py::arg("predictions"), py::arg("output_path"),
      py::arg("sequence_ids") = std::vector<std::string>(),
      py::arg("sequences") = std::vector<std::string>(),
      py::arg("genetic_code") = 11, py::arg("line_width") = 60,
      py::arg("file_stems") = std::vector<std::string>(),
      py::arg("contig_tables") = std::vector<std::uint8_t>(),
      py::call_guard<py::gil_scoped_release>(),
      "Write the predicted proteins as FASTA. `sequences` holds the "
      "forward-strand contigs indexed by GenePrediction.sequence_id; "
      "`contig_tables` (one per record) replaces `genetic_code`; "
      "`file_stems` (one per record) marks a pooled multi-file output "
      "({stem}|{contig}_{rank} ids).");

  m.def(
      "write_ffn",
      [](const std::vector<dgf::GenePrediction> &predictions,
         const std::string &output_path,
         const std::vector<std::string> &sequence_ids,
         std::vector<std::string> sequences, int line_width,
         std::vector<std::string> file_stems) {
        dgf::FfnWriter writer(output_path, std::move(sequences), line_width);
        writer.set_file_stems(std::move(file_stems));
        writer.write(predictions, sequence_ids);
        writer.close();
      },
      py::arg("predictions"), py::arg("output_path"),
      py::arg("sequence_ids") = std::vector<std::string>(),
      py::arg("sequences") = std::vector<std::string>(),
      py::arg("line_width") = 60,
      py::arg("file_stems") = std::vector<std::string>(),
      py::call_guard<py::gil_scoped_release>(),
      "Write the predicted CDSs as nucleotide FASTA. `sequences` holds the "
      "forward-strand contigs indexed by GenePrediction.sequence_id; "
      "`file_stems` as in write_faa.");

  m.def(
      "contig_labels",
      [](const std::vector<std::string> &names,
         const std::vector<std::string> &stems) {
        size_t n = 0;
        auto labels = dgf::contig_labels(names, stems, &n);
        return py::make_tuple(labels, n);
      },
      py::arg("names"), py::arg("stems") = std::vector<std::string>(),
      "Per-gene FASTA id labels of the records: (labels, n_renamed). Mirrors "
      "gene_finder.inference.protein.contig_labels.");
}

} // namespace dgf_py
