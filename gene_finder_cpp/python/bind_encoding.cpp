// dgf_cpp bindings: the k=1 nucleotide encoder and the codon-GC features
// (testing / validation).
#include "bind_common.hpp"

namespace dgf_py {

void bind_encoding(py::module_ &m) {
  // ========================================================================
  // Sequence Encoding (for testing/validation)
  // ========================================================================

  py::class_<dgf::NucleotideEncoder>(
      m, "NucleotideEncoder",
      "K=1 nucleotide encoder matching Python BioEnc.\n\n"
      "Token mapping: PAD=0, UNK=1, A=2, C=3, G=4, T=5")
      .def(py::init<>())
      .def("encode_base", &dgf::NucleotideEncoder::encode_base, py::arg("c"),
           "Encode single base to token ID (A=2, C=3, G=4, T=5, N/other=1)")
      .def(
          "encode",
          [](const dgf::NucleotideEncoder &enc, const std::string &seq) {
            py::array_t<int64_t> result(seq.length());
            auto buf = result.mutable_data();
            enc.encode(seq, buf, seq.length());
            return result;
          },
          py::arg("sequence"),
          "Encode DNA sequence to numpy array of token IDs")
      .def(
          "encode_padded",
          [](const dgf::NucleotideEncoder &enc, const std::string &seq,
             size_t padded_len) {
            py::array_t<int64_t> result(padded_len);
            auto buf = result.mutable_data();
            enc.encode_padded(seq, buf, padded_len);
            return result;
          },
          py::arg("sequence"), py::arg("padded_len"),
          "Encode with padding to fixed length (content at start, PAD at end)")
      .def_readonly_static("PAD_TOKEN", &dgf::NucleotideEncoder::PAD_TOKEN)
      .def_readonly_static("UNK_TOKEN", &dgf::NucleotideEncoder::UNK_TOKEN)
      .def_readonly_static("A_TOKEN", &dgf::NucleotideEncoder::A_TOKEN)
      .def_readonly_static("C_TOKEN", &dgf::NucleotideEncoder::C_TOKEN)
      .def_readonly_static("G_TOKEN", &dgf::NucleotideEncoder::G_TOKEN)
      .def_readonly_static("T_TOKEN", &dgf::NucleotideEncoder::T_TOKEN)
      .def_readonly_static("VOCAB_SIZE", &dgf::NucleotideEncoder::VOCAB_SIZE);

  m.def(
      "codon_gc_features",
      [](const std::string &sequence, int orf_start, int orf_stop,
         int8_t strand) {
        py::array_t<float> fv(dgf::kNumCodonFeatures);
        dgf::codon_gc_features(sequence, orf_start, orf_stop, strand,
                               fv.mutable_data());
        return fv;
      },
      py::arg("sequence"), py::arg("orf_start"), py::arg("orf_stop"),
      py::arg("strand"),
      "Per-ORF feature vector [GC1, GC2, GC3, log(length)] (as "
      "gene_finder.preprocess.codon_features.orf_features).");
}

} // namespace dgf_py
