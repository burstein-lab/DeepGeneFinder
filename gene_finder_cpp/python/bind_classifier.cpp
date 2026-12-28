// dgf_cpp bindings: The NCBI codon-table classifier (tables 11 / 4 / 25).
#include "bind_common.hpp"

namespace dgf_py {

void bind_classifier(py::module_ &m) {
  // ========================================================================
  // Codon-table classifier (NCBI tables 11 / 4 / 25)
  // ========================================================================

  py::class_<dgf::StopSetStats>(
      m, "StopSetStats",
      "Per-stop-set summary stats from the codon-table classifier.")
      .def_readonly("n_orfs", &dgf::StopSetStats::n_orfs)
      .def_readonly("n_long", &dgf::StopSetStats::n_long)
      .def_readonly("sum_codons", &dgf::StopSetStats::sum_codons)
      .def_readonly("long_total_codons", &dgf::StopSetStats::long_total_codons)
      .def_readonly("max_codons", &dgf::StopSetStats::max_codons)
      .def_readonly("in_frame_tga_count_in_long",
                    &dgf::StopSetStats::in_frame_tga_count_in_long)
      .def_property_readonly(
          "terminal_stop_counts", [](const dgf::StopSetStats &s) {
            return std::array<std::int64_t, 3>{s.terminal_stop_counts[0],
                                               s.terminal_stop_counts[1],
                                               s.terminal_stop_counts[2]};
          });

  py::class_<dgf::ClassifierResult>(
      m, "ClassifierResult",
      "Result of running the codon-table classifier on a genome.")
      .def_readonly("best_table", &dgf::ClassifierResult::best_table)
      .def_readonly("confidence", &dgf::ClassifierResult::confidence)
      .def_readonly("long_ratio", &dgf::ClassifierResult::long_ratio)
      .def_readonly("n_long_t11_set", &dgf::ClassifierResult::n_long_t11_set)
      .def_readonly("n_long_t4_25_set",
                    &dgf::ClassifierResult::n_long_t4_25_set)
      .def_readonly("in_frame_tga_rate",
                    &dgf::ClassifierResult::in_frame_tga_rate)
      .def_readonly("nt_scanned", &dgf::ClassifierResult::nt_scanned)
      .def_readonly("long_threshold_codons",
                    &dgf::ClassifierResult::long_threshold_codons)
      .def_readonly("t11_stats", &dgf::ClassifierResult::t11_stats)
      .def_readonly("t4_25_stats", &dgf::ClassifierResult::t4_25_stats)
      .def_readonly("readthrough", &dgf::ClassifierResult::readthrough)
      .def_readonly("rule_table", &dgf::ClassifierResult::rule_table)
      .def_readonly("readthrough_sites",
                    &dgf::ClassifierResult::readthrough_sites)
      .def_readonly("readthrough_continued",
                    &dgf::ClassifierResult::readthrough_continued)
      .def_readonly("readthrough_llr", &dgf::ClassifierResult::readthrough_llr);

  py::enum_<dgf::ClassifyBackend>(
      m, "ClassifyBackend",
      "Execution backend for the codon-table classifier scan.")
      .value("GPU", dgf::ClassifyBackend::GPU)
      .value("CPU", dgf::ClassifyBackend::CPU);

  m.def(
      "classify_fasta", &dgf::classify_fasta, py::arg("path"),
      py::arg("long_threshold") = dgf::kCodonClassifierLongOrfCodons,
      py::arg("backend") = dgf::ClassifyBackend::GPU,
      "Run the NCBI codon-table classifier on a FASTA file. Returns a "
      "ClassifierResult with the predicted table (11, 4, or 25) and "
      "supporting statistics. Mirrors gene_finder.codon_table.classify_fasta. "
      "backend selects GPU (default, within-contig CUDA) or CPU (serial); both "
      "are identical.");

  m.def(
      "classify_contigs",
      [](const std::vector<std::string> &sequences,
         dgf::ClassifyBackend backend) {
        const auto r = dgf::classify_contigs(sequences, backend);
        std::vector<int> t(sequences.size());
        for (std::size_t i = 0; i < t.size(); ++i)
          t[i] = r.of(i);
        return std::make_pair(r.table, t);
      },
      py::arg("sequences"), py::arg("backend") = dgf::ClassifyBackend::GPU,
      py::call_guard<py::gil_scoped_release>(),
      "The NCBI table of each contig (--genetic-code contig): (file table, "
      "[table per contig]). Mirrors "
      "gene_finder.codon_table.classify_contigs.");
}

} // namespace dgf_py
