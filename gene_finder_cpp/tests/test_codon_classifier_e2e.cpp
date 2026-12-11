// End-to-end test for the C++ codon-table classifier on real NCBI
// assemblies. Mirrors ``tests/codon_table/test_e2e_download.py``.
//
// We do not download here - the Python E2E test populates a shared
// cache (``$GENE_FINDER_TEST_CACHE`` / ``$XDG_CACHE_HOME``). Each test
// skips cleanly if the cached FASTA isn't present, so the C++ suite
// stays runnable without network and without a Python toolchain on
// CI shards that only build the C++ engine.

#include "dgf/codon_classifier.hpp"

#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <string>

namespace {

namespace fs = std::filesystem;

fs::path cache_dir() {
  if (const char *override_path = std::getenv("GENE_FINDER_TEST_CACHE")) {
    return fs::path(override_path);
  }
  const char *xdg = std::getenv("XDG_CACHE_HOME");
  fs::path root;
  if (xdg && *xdg) {
    root = fs::path(xdg);
  } else if (const char *home = std::getenv("HOME")) {
    root = fs::path(home) / ".cache";
  } else {
    root = fs::temp_directory_path();
  }
  return root / "gene_finder_tests" / "codon_table";
}

fs::path cached_fasta(const std::string &accession) {
  return cache_dir() / (accession + ".fna");
}

void check_classification(const std::string &accession, int expected_table,
                          const std::string &organism) {
  fs::path path = cached_fasta(accession);
  if (!fs::exists(path) || fs::file_size(path) == 0) {
    GTEST_SKIP() << "cached FASTA missing for " << accession << " (" << organism
                 << "). Run the Python E2E test first to populate the cache: "
                 << "DGF_NETWORK=1 python -m unittest "
                    "tests.codon_table.test_e2e_download";
  }
  dgf::ClassifierResult r = dgf::classify_fasta(path.string());
  EXPECT_EQ(r.best_table, expected_table)
      << organism << " (" << accession << "): expected table " << expected_table
      << ", got " << r.best_table << "; long_ratio=" << r.long_ratio
      << " tga_rate=" << r.in_frame_tga_rate;
}

} // namespace

// Two or three fixtures per table - same set the Python E2E test covers, kept
// in lockstep so the C++ classifier proves out on the same biology.

TEST(CodonClassifierE2E, EcoliTable11) {
  check_classification("GCF_000005845.2", 11, "Escherichia coli K-12 MG1655");
}

TEST(CodonClassifierE2E, BsubtilisTable11) {
  check_classification("GCF_000009045.1", 11, "Bacillus subtilis 168");
}

// High-GC T11 regression: M. tuberculosis (66% GC) can look like T25 (or T4),
// since elevated natural TGA-stop usage at high GC pushes in_frame_tga_rate
// above the 0.012 T25 band and long_ratio below the 0.55 T4 cutoff. The a_max
// override (longest set-A ORF >= 5x long-threshold) recovers the correct
// table.
TEST(CodonClassifierE2E, MtuberculosisTable11HighGc) {
  check_classification("GCF_000195955.2", 11,
                       "Mycobacterium tuberculosis H37Rv");
}

TEST(CodonClassifierE2E, MgenitaliumTable4) {
  check_classification("GCF_000027325.1", 4, "Mycoplasmoides genitalium G37");
}

TEST(CodonClassifierE2E, MpneumoniaeTable4) {
  check_classification("GCF_000027345.1", 4, "Mycoplasma pneumoniae M129");
}

TEST(CodonClassifierE2E, GracilibacteriaTable25) {
  check_classification("GCA_000350285.1", 25,
                       "Candidatus Gracilibacteria bacterium");
}

TEST(CodonClassifierE2E, SR1Table25) {
  check_classification("GCA_000503875.1", 25,
                       "Candidatus Absconditabacteria SR1");
}
