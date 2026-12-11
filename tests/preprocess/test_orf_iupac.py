"""Ambiguity codes never form start/stop codons in the ORF finders.

A byte outside A/C/G/T/U (either case) must not be read as a base (e.g. ``TRA`` as the stop ``TAA`` or ``RTG`` as
the start ``ATG``): codons touching such a byte are masked exactly like codons touching ``N``.
"""

import unittest

import numpy as np

from gene_finder.preprocess.find_orf_cpu import ORFFinder as CpuFinder

_BACKENDS = [("cpu", CpuFinder)]
try:
    import cupy

    if cupy.cuda.runtime.getDeviceCount() > 0:
        from gene_finder.preprocess.find_orf import ORFFinder as GpuFinder

        _BACKENDS.append(("gpu", GpuFinder))
except Exception:  # noqa: BLE001 - no CuPy / no device: CPU only
    pass


def _host(a):
    return np.asarray(a.get() if hasattr(a, "get") else a)


def _orfs(finder_cls, seq, **kw):
    r = finder_cls(min_len=0, **kw).find(seq)
    out = set()
    for strand, sr in ((1, r.forward), (-1, r.reverse)):
        out |= {(int(a), int(b), strand) for a, b in zip(_host(sr.starts), _host(sr.stops))}
    return out


class IupacCodonTests(unittest.TestCase):
    def test_ambiguous_stop_is_not_a_stop(self):
        # ATG GCT TRA GCT TAA: with R read as A the ORF would end at TRA (pos 6..9).
        seq = "ATGGCTTRAGCTTAA"
        for name, cls in _BACKENDS:
            with self.subTest(backend=name):
                fwd = {o for o in _orfs(cls, seq) if o[2] == 1}
                self.assertEqual(fwd, {(0, 15, 1)})

    def test_ambiguous_start_is_not_a_start(self):
        # RTG would read as ATG.
        seq = "CCRTGGCTGCTTAA"
        for name, cls in _BACKENDS:
            with self.subTest(backend=name):
                self.assertEqual({o for o in _orfs(cls, seq) if o[2] == 1}, set())

    def test_reverse_strand_masked(self):
        # Reverse complement of "ATGGCTTRAGCTTAA" (R -> Y): same single ORF on the reverse strand.
        seq = "TTAAGCTYAAGCCAT"
        for name, cls in _BACKENDS:
            with self.subTest(backend=name):
                self.assertEqual({o for o in _orfs(cls, seq) if o[2] == -1}, {(0, 15, -1)})

    def test_lowercase_and_u_are_valid_bases(self):
        for name, cls in _BACKENDS:
            with self.subTest(backend=name):
                self.assertEqual(_orfs(cls, "atggcttaa"), _orfs(cls, "ATGGCTTAA"))
                self.assertEqual(_orfs(cls, "AUGGCUUAA"), _orfs(cls, "ATGGCTTAA"))

    def test_ambiguity_codes_do_not_count_as_n(self):
        # 3 of 30 bases ambiguous (10%): an N-fraction filter at 5% drops the N version only.
        core = "ATG" + "GCT" * 8 + "TAA"
        with_r = core[:6] + "RRR" + core[9:]
        with_n = core[:6] + "NNN" + core[9:]
        for name, cls in _BACKENDS:
            with self.subTest(backend=name):
                self.assertIn((0, 30, 1), _orfs(cls, with_r, max_n_fraction=0.05))
                self.assertNotIn((0, 30, 1), _orfs(cls, with_n, max_n_fraction=0.05))

    def test_no_ambiguity_unchanged_vs_reference(self):
        """Plain ACGT input: identical to a straightforward reference scan."""
        rng = np.random.default_rng(0)
        seq = "".join(rng.choice(list("ACGT"), 3000))
        ref = set()
        stops, starts = {"TAA", "TAG", "TGA"}, {"ATG", "GTG", "TTG"}
        comp = str.maketrans("ACGT", "TGCA")
        for strand, s in ((1, seq), (-1, seq.translate(comp)[::-1])):
            n = len(s)
            for i in range(n - 2):
                if s[i : i + 3] not in starts:
                    continue
                for j in range(i + 3, n - 2, 3):
                    if s[j : j + 3] in stops:
                        a, b = i, j + 3
                        ref.add((a, b, 1) if strand == 1 else (n - b, n - a, -1))
                        break
        for name, cls in _BACKENDS:
            with self.subTest(backend=name):
                self.assertEqual(_orfs(cls, seq), ref)

    def test_backends_agree_on_iupac_noise(self):
        if len(_BACKENDS) < 2:
            self.skipTest("no CUDA device")
        rng = np.random.default_rng(1)
        seq = "".join(rng.choice(list("ACGTACGTACGTRYKMSWNBDHV-"), 20000))
        self.assertEqual(_orfs(_BACKENDS[0][1], seq), _orfs(_BACKENDS[1][1], seq))


if __name__ == "__main__":
    unittest.main()
