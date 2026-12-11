// dgf_cpp bindings: the GenePrediction type.
#include "bind_common.hpp"

namespace dgf_py {

void bind_types(py::module_ &m) {
  // ========================================================================
  // Types
  // ========================================================================

  py::class_<dgf::GenePrediction>(
      m, "GenePrediction",
      "Represents a single gene prediction with genomic coordinates and score.")
      .def(py::init<>())
      .def(py::init([](int32_t sequence_id, int32_t start, int32_t stop,
                       int8_t strand, int8_t frame, float score) {
             dgf::GenePrediction p;
             p.sequence_id = sequence_id;
             p.start = start;
             p.stop = stop;
             p.strand = strand;
             p.frame = frame;
             p.score = score;
             return p;
           }),
           py::arg("sequence_id"), py::arg("start"), py::arg("stop"),
           py::arg("strand"), py::arg("frame"), py::arg("score") = 1.0f)
      .def_readonly("sequence_id", &dgf::GenePrediction::sequence_id,
                    "Index into the input sequence list")
      .def_readonly("start", &dgf::GenePrediction::start,
                    "0-based start position (inclusive)")
      .def_readonly("stop", &dgf::GenePrediction::stop,
                    "0-based stop position (exclusive, includes stop codon)")
      .def_readonly("strand", &dgf::GenePrediction::strand,
                    "+1 for forward, -1 for reverse")
      .def_readonly("frame", &dgf::GenePrediction::frame,
                    "Reading frame: 0, 1, or 2")
      .def_readonly("score", &dgf::GenePrediction::score,
                    "Prediction confidence [0, 1]")
      .def_readonly("reranked", &dgf::GenePrediction::reranked,
                    "1 if the GBM re-ranker re-scored this call")
      .def_readonly("partial_kind", &dgf::GenePrediction::partial,
                    "Partial-gene kind (biological orientation): 0 complete, "
                    "1 5'-open, 2 3'-open, 3 both ends open")
      .def_property_readonly(
          "partial",
          [](const dgf::GenePrediction &p) {
            return std::string(dgf::partial_code(p.partial, p.strand));
          },
          "Prodigal-style partial code in forward coordinates: '00' "
          "complete, '10' left end open, '01' right end open, '11' both")
      .def_readonly("raw_score", &dgf::GenePrediction::raw_score,
                    "Network score before the GBM re-ranker overwrote score "
                    "(== score on contigs the re-ranker skipped)")
      .def_readonly("open3_row", &dgf::GenePrediction::open3_row,
                    "1 on the internal 3'-open candidate rows of a raw "
                    "partial-gene pipeline output (not calls)")
      .def("length", &dgf::GenePrediction::length,
           "Length of the ORF in nucleotides")
      .def("aa_length", &dgf::GenePrediction::aa_length,
           "Length in amino acids (excluding stop codon)")
      .def("__repr__", [](const dgf::GenePrediction &p) {
        return "<GenePrediction seq=" + std::to_string(p.sequence_id) +
               " start=" + std::to_string(p.start) +
               " stop=" + std::to_string(p.stop) +
               " strand=" + (p.strand == 1 ? "+" : "-") +
               " score=" + std::to_string(p.score) + ">";
      });
}

} // namespace dgf_py
