# ORF finder tests
#
# Always tests the CPU backend (no GPU required).
# When CuPy is available, also tests the GPU backend and verifies
# that both backends produce identical results.

import random
import unittest

import numpy as np

from gene_finder.preprocess.find_orf_cpu import ORFFinder as CPUORFFinder

try:
    import cupy  # noqa: F401

    from gene_finder.preprocess.find_orf import ORFFinder as GPUORFFinder

    # CuPy can be installed with no visible device (CUDA_VISIBLE_DEVICES=, CPU box): that is "no GPU" too.
    HAS_GPU = cupy.cuda.runtime.getDeviceCount() > 0
except (ImportError, AttributeError, TypeError, RuntimeError):
    HAS_GPU = False
    GPUORFFinder = None

# Also import the auto-selecting API entry point
from gene_finder.preprocess.orf_api import ORFFinder as APIORFFinder
from tests.helpers import _orfs_reference_both_strands, _rc


def _to_numpy(arr):
    """Convert cupy or numpy array to numpy for comparison."""
    if hasattr(arr, "get"):  # cupy array
        return arr.get()
    return np.asarray(arr)


# ---------- test data ----------

DEFAULT_STARTS = {"ATG", "GTG", "TTG"}
DEFAULT_STOPS = {"TAA", "TAG", "TGA"}


# ---------- CPU tests (always run) ----------


class ORFFinderCPUTests(unittest.TestCase):
    """Tests for the CPU ORF finder backend."""

    def test_forward_only_orf_known(self):
        seq = "ATGAAATGA"
        (f_s_ref, f_t_ref), (r_s_ref, r_t_ref) = _orfs_reference_both_strands(seq, DEFAULT_STARTS, DEFAULT_STOPS)
        self.assertListEqual(f_s_ref.tolist(), [0])
        self.assertListEqual(f_t_ref.tolist(), [9])
        self.assertEqual(r_s_ref.size, 0)

        finder = CPUORFFinder()
        results = finder.find(seq)
        np.testing.assert_array_equal(results.forward.starts, f_s_ref)
        np.testing.assert_array_equal(results.forward.stops, f_t_ref)
        np.testing.assert_array_equal(results.reverse.starts, r_s_ref)
        np.testing.assert_array_equal(results.reverse.stops, r_t_ref)
        self.assertEqual(results.forward.starts.dtype, np.int32)
        self.assertEqual(results.forward.stops.dtype, np.int32)
        self.assertEqual(results.reverse.starts.dtype, np.int32)
        self.assertEqual(results.reverse.stops.dtype, np.int32)

    def test_reverse_only_orf_known(self):
        seq = "TCATTTCAT"
        (f_s_ref, f_t_ref), (r_s_ref, r_t_ref) = _orfs_reference_both_strands(seq, DEFAULT_STARTS, DEFAULT_STOPS)
        self.assertEqual(f_s_ref.size, 0)
        self.assertListEqual(r_s_ref.tolist(), [0])
        self.assertListEqual(r_t_ref.tolist(), [9])

        finder = CPUORFFinder()
        results = finder.find(seq)
        np.testing.assert_array_equal(results.forward.starts, f_s_ref)
        np.testing.assert_array_equal(results.forward.stops, f_t_ref)
        np.testing.assert_array_equal(results.reverse.starts, r_s_ref)
        np.testing.assert_array_equal(results.reverse.stops, r_t_ref)

    def test_overlapping_starts_pair_to_same_stop(self):
        seq = "ATGATGTAA"
        (f_s_ref, f_t_ref), _ = _orfs_reference_both_strands(seq, DEFAULT_STARTS, DEFAULT_STOPS)
        self.assertListEqual(f_s_ref.tolist(), [0, 3])
        self.assertListEqual(f_t_ref.tolist(), [9, 9])

        finder = CPUORFFinder()
        results = finder.find(seq)
        np.testing.assert_array_equal(results.forward.starts, f_s_ref)
        np.testing.assert_array_equal(results.forward.stops, f_t_ref)
        self.assertEqual(results.reverse.starts.size, 0)
        self.assertEqual(results.reverse.stops.size, 0)

    def test_length_filtering(self):
        seq = "ATGAAATGA"  # ORF length = 9 nt
        finder = CPUORFFinder(min_len=12)
        results = finder.find(seq)
        self.assertEqual(results.forward.starts.size, 0)
        self.assertEqual(results.forward.stops.size, 0)

        finder = CPUORFFinder(min_len=9)
        results = finder.find(seq)
        self.assertListEqual(results.forward.starts.tolist(), [0])
        self.assertListEqual(results.forward.stops.tolist(), [9])

    def test_custom_codon_sets(self):
        seq = "AAACCCAAACCC"
        (f_s_ref, f_t_ref), (r_s_ref, r_t_ref) = _orfs_reference_both_strands(seq, {"AAA"}, {"CCC"})
        finder = CPUORFFinder(start_codons=("AAA",), stop_codons=("CCC",))
        results = finder.find(seq)
        np.testing.assert_array_equal(results.forward.starts, f_s_ref)
        np.testing.assert_array_equal(results.forward.stops, f_t_ref)
        np.testing.assert_array_equal(results.reverse.starts, r_s_ref)
        np.testing.assert_array_equal(results.reverse.stops, r_t_ref)

    def test_empty_sequence(self):
        finder = CPUORFFinder()
        results = finder.find("")
        self.assertEqual(results.forward.starts.size, 0)
        self.assertEqual(results.forward.stops.size, 0)
        self.assertEqual(results.reverse.starts.size, 0)
        self.assertEqual(results.reverse.stops.size, 0)

    def test_short_sequence(self):
        finder = CPUORFFinder()
        results = finder.find("AT")
        self.assertEqual(results.forward.starts.size, 0)

    def test_max_len_filtering(self):
        seq = "ATGAAATGA"  # ORF length = 9 nt
        finder = CPUORFFinder(max_len=6)
        results = finder.find(seq)
        self.assertEqual(results.forward.starts.size, 0)

    def test_lowercase_matches_uppercase(self):
        """Lowercase (soft-masked) sequences should produce identical results to uppercase."""
        finder = CPUORFFinder()
        lower_res = finder.find("atgatgtaa")
        upper_res = finder.find("ATGATGTAA")
        np.testing.assert_array_equal(lower_res.forward.starts, upper_res.forward.starts)
        np.testing.assert_array_equal(lower_res.forward.stops, upper_res.forward.stops)
        np.testing.assert_array_equal(lower_res.reverse.starts, upper_res.reverse.starts)
        np.testing.assert_array_equal(lower_res.reverse.stops, upper_res.reverse.stops)

    def test_non_uint8_array_raises(self):
        """Passing a non-uint8 numpy array should raise AssertionError."""
        finder = CPUORFFinder()
        seq = np.array([65, 84, 71], dtype=np.int32)
        with self.assertRaises(AssertionError):
            finder.find(seq)


class ORFFinderAPITests(unittest.TestCase):
    """Tests that the orf_api auto-selecting entry point works (CPU or GPU)."""

    def test_api_produces_valid_results(self):
        seq = "ATGAAATGA"
        finder = APIORFFinder()
        results = finder.find(seq)
        np.testing.assert_array_equal(_to_numpy(results.forward.starts), [0])
        np.testing.assert_array_equal(_to_numpy(results.forward.stops), [9])

    def test_api_empty_sequence(self):
        finder = APIORFFinder()
        results = finder.find("")
        self.assertEqual(_to_numpy(results.forward.starts).size, 0)


# ---------- GPU tests (only when CuPy available) ----------


@unittest.skipUnless(HAS_GPU, "CuPy not available (no GPU)")
class ORFFinderGPUTests(unittest.TestCase):
    """Tests for the GPU ORF finder backend (mirrors CPU tests)."""

    def test_forward_only_orf_known(self):
        seq = "ATGAAATGA"
        finder = GPUORFFinder()
        results = finder.find(seq)
        np.testing.assert_array_equal(_to_numpy(results.forward.starts), [0])
        np.testing.assert_array_equal(_to_numpy(results.forward.stops), [9])
        self.assertEqual(_to_numpy(results.reverse.starts).size, 0)

    def test_reverse_only_orf_known(self):
        seq = "TCATTTCAT"
        finder = GPUORFFinder()
        results = finder.find(seq)
        self.assertEqual(_to_numpy(results.forward.starts).size, 0)
        np.testing.assert_array_equal(_to_numpy(results.reverse.starts), [0])
        np.testing.assert_array_equal(_to_numpy(results.reverse.stops), [9])

    def test_length_filtering(self):
        seq = "ATGAAATGA"
        finder = GPUORFFinder(min_len=12)
        results = finder.find(seq)
        self.assertEqual(_to_numpy(results.forward.starts).size, 0)

        finder = GPUORFFinder(min_len=9)
        results = finder.find(seq)
        np.testing.assert_array_equal(_to_numpy(results.forward.starts), [0])
        np.testing.assert_array_equal(_to_numpy(results.forward.stops), [9])

    def test_empty_sequence(self):
        finder = GPUORFFinder()
        results = finder.find("")
        self.assertEqual(_to_numpy(results.forward.starts).size, 0)
        self.assertEqual(_to_numpy(results.reverse.starts).size, 0)

    def test_lowercase_matches_uppercase(self):
        """Lowercase (soft-masked) sequences should produce identical results to uppercase."""
        finder = GPUORFFinder()
        lower = finder.find("atgatgtaa")
        upper = finder.find("ATGATGTAA")
        np.testing.assert_array_equal(_to_numpy(lower.forward.starts), _to_numpy(upper.forward.starts))
        np.testing.assert_array_equal(_to_numpy(lower.forward.stops), _to_numpy(upper.forward.stops))

    def test_non_uint8_array_raises(self):
        """Passing a non-uint8 cupy array should raise AssertionError."""
        import cupy as cp

        finder = GPUORFFinder()
        seq = cp.array([65, 84, 71], dtype=cp.int32)
        with self.assertRaises(AssertionError):
            finder.find(seq)


# ---------- CPU vs GPU parity (only when CuPy available) ----------


@unittest.skipUnless(HAS_GPU, "CuPy not available (no GPU)")
class ORFFinderParityTests(unittest.TestCase):
    """Verify CPU and GPU backends produce identical results."""

    TEST_SEQUENCES = [
        "ATGAAATGA",
        "TCATTTCAT",
        "ATGATGTAA",
        "AAACCCAAACCC",
        "ATGAAACCCGGGTTTAAATGA",
        "ATGATGCCCGGGATGAAATGATAATAA",
        "",
        "AT",
    ]

    def _assert_results_equal(self, cpu_res, gpu_res, msg=""):
        """Compare ORF results as sets (order-independent)."""
        # Convert ORF arrays to sets of (start, stop) tuples for order-independent comparison
        cpu_fwd_orfs = set(zip(cpu_res.forward.starts.tolist(), cpu_res.forward.stops.tolist()))
        gpu_fwd_orfs = set(zip(_to_numpy(gpu_res.forward.starts).tolist(), _to_numpy(gpu_res.forward.stops).tolist()))

        cpu_rev_orfs = set(zip(cpu_res.reverse.starts.tolist(), cpu_res.reverse.stops.tolist()))
        gpu_rev_orfs = set(zip(_to_numpy(gpu_res.reverse.starts).tolist(), _to_numpy(gpu_res.reverse.stops).tolist()))

        # Check that the same ORFs were found (regardless of order)
        self.assertEqual(
            cpu_fwd_orfs,
            gpu_fwd_orfs,
            f"Forward ORFs differ {msg}\nCPU only: {cpu_fwd_orfs - gpu_fwd_orfs}\nGPU only: {gpu_fwd_orfs - cpu_fwd_orfs}",
        )
        self.assertEqual(
            cpu_rev_orfs,
            gpu_rev_orfs,
            f"Reverse ORFs differ {msg}\nCPU only: {cpu_rev_orfs - gpu_rev_orfs}\nGPU only: {gpu_rev_orfs - cpu_rev_orfs}",
        )

    def test_parity_on_known_sequences(self):
        cpu_finder = CPUORFFinder()
        gpu_finder = GPUORFFinder()

        for seq in self.TEST_SEQUENCES:
            with self.subTest(seq=seq[:20]):
                cpu_res = cpu_finder.find(seq)
                gpu_res = gpu_finder.find(seq)
                self._assert_results_equal(cpu_res, gpu_res, msg=f"seq={seq[:20]}")

    def test_parity_with_length_filters(self):
        seq = "ATGATGCCCGGGATGAAATGATAATAA"
        for min_len in [0, 6, 9, 15, 30]:
            with self.subTest(min_len=min_len):
                cpu_finder = CPUORFFinder(min_len=min_len)
                gpu_finder = GPUORFFinder(min_len=min_len)
                cpu_res = cpu_finder.find(seq)
                gpu_res = gpu_finder.find(seq)
                self._assert_results_equal(cpu_res, gpu_res, msg=f"min_len={min_len}")

    def test_parity_on_random_sequences(self):
        """Fuzz test: random sequences must produce identical results on both backends."""
        rng = random.Random(42)
        cpu_finder = CPUORFFinder()
        gpu_finder = GPUORFFinder()

        for i in range(50):
            length = rng.randint(10, 2000)
            seq = "".join(rng.choices("ACGT", k=length))
            cpu_res = cpu_finder.find(seq)
            gpu_res = gpu_finder.find(seq)
            self._assert_results_equal(cpu_res, gpu_res, msg=f"random #{i} len={length}")


# ---------- Comprehensive ORF finder tests (CPU, both strands) ----------


class ORFFinderBothStrandsTests(unittest.TestCase):
    """Extensive tests for ORF finding on both strands with biologically meaningful cases."""

    def setUp(self):
        self.finder = CPUORFFinder()

    # --- Forward strand frame tests ---

    def test_forward_frame_0(self):
        """ORF starting at position 0 (frame 0)."""
        seq = "ATGAAATAA"  # ATG at 0, TAA at 6 -> ORF [0,9)
        res = self.finder.find(seq)
        self.assertListEqual(res.forward.starts.tolist(), [0])
        self.assertListEqual(res.forward.stops.tolist(), [9])

    def test_forward_frame_1(self):
        """ORF starting at position 1 (frame 1)."""
        seq = "AATGAAATAAG"  # ATG at 1, TAA at 7 -> ORF [1,10)
        res = self.finder.find(seq)
        self.assertIn(1, res.forward.starts.tolist())
        idx = res.forward.starts.tolist().index(1)
        self.assertEqual(res.forward.stops[idx], 10)

    def test_forward_frame_2(self):
        """ORF starting at position 2 (frame 2)."""
        seq = "AAATGAAATAAGG"  # ATG at 2, TAA at 8 -> ORF [2,11)
        res = self.finder.find(seq)
        self.assertIn(2, res.forward.starts.tolist())
        idx = res.forward.starts.tolist().index(2)
        self.assertEqual(res.forward.stops[idx], 11)

    # --- Reverse strand frame tests ---

    def test_reverse_frame_0(self):
        """ORF on reverse strand in frame 0 of RC."""
        # RC of "TTATTTCAT" = "ATGAAATAA" which has ORF [0,9) on RC
        # Mapped to forward: [len-9, len-0) = [0, 9)
        seq = "TTATTTCAT"
        res = self.finder.find(seq)
        self.assertGreater(res.reverse.starts.size, 0)
        # Verify using reference
        (_, _), (r_s, r_t) = _orfs_reference_both_strands(seq, DEFAULT_STARTS, DEFAULT_STOPS)
        np.testing.assert_array_equal(res.reverse.starts, r_s)
        np.testing.assert_array_equal(res.reverse.stops, r_t)

    def test_reverse_frame_1(self):
        """ORF on reverse strand in frame 1 of RC."""
        # Build: RC should have ATG at position 1
        # Forward: "CTTATTTCATA" -> RC: "TATGAAATAAG" -> ATG at 1, TAA at 7 -> ORF [1,10)
        seq = "CTTATTTCATA"
        res = self.finder.find(seq)
        (_, _), (r_s, r_t) = _orfs_reference_both_strands(seq, DEFAULT_STARTS, DEFAULT_STOPS)
        np.testing.assert_array_equal(res.reverse.starts, r_s)
        np.testing.assert_array_equal(res.reverse.stops, r_t)

    def test_reverse_frame_2(self):
        """ORF on reverse strand in frame 2 of RC."""
        # Forward: "CCTTATTTCATAA" -> RC: "TTATGAAATAAGG" -> ATG at 2, TAA at 8 -> ORF [2,11)
        seq = "CCTTATTTCATAA"
        res = self.finder.find(seq)
        (_, _), (r_s, r_t) = _orfs_reference_both_strands(seq, DEFAULT_STARTS, DEFAULT_STOPS)
        np.testing.assert_array_equal(res.reverse.starts, r_s)
        np.testing.assert_array_equal(res.reverse.stops, r_t)

    # --- Multiple ORFs on both strands ---

    def test_orfs_on_both_strands_simultaneously(self):
        """Sequence with ORFs on both forward and reverse strands."""
        # Forward: [0,9) ATG..TGA and [12,21) ATG..TAA; reverse: TTATTTCAT at [21,30) reads ATGAAATAA on the RC
        seq = "ATGAAATGACCCATGAAATAA" + "TTATTTCAT"
        res = self.finder.find(seq)
        (f_s, f_t), (r_s, r_t) = _orfs_reference_both_strands(seq, DEFAULT_STARTS, DEFAULT_STOPS)
        np.testing.assert_array_equal(res.forward.starts, f_s)
        np.testing.assert_array_equal(res.forward.stops, f_t)
        np.testing.assert_array_equal(res.reverse.starts, r_s)
        np.testing.assert_array_equal(res.reverse.stops, r_t)
        self.assertGreater(res.forward.starts.size, 0)
        self.assertGreater(res.reverse.starts.size, 0)

    def test_multiple_orfs_same_frame_forward(self):
        """Multiple ORFs in the same frame on the forward strand."""
        # ATG...TAA...ATG...TGA - two ORFs in frame 0
        seq = "ATGAAATAACCCATGCCCTGA"
        res = self.finder.find(seq)
        (f_s, f_t), _ = _orfs_reference_both_strands(seq, DEFAULT_STARTS, DEFAULT_STOPS)
        np.testing.assert_array_equal(res.forward.starts, f_s)
        np.testing.assert_array_equal(res.forward.stops, f_t)
        # Each start pairs with nearest downstream stop in same frame
        fwd_starts = res.forward.starts.tolist()
        self.assertIn(0, fwd_starts)

    def test_multiple_orfs_different_frames_forward(self):
        """ORFs in different frames on the forward strand."""
        # Frame 0: ATG at 0 -> TAA at 18, ORF [0,21); frame 1: ATG at 4 -> TAA at 10, ORF [4,13)
        seq = "ATGAATGAAATAATAACCTAA"
        res = self.finder.find(seq)
        (f_s, f_t), _ = _orfs_reference_both_strands(seq, DEFAULT_STARTS, DEFAULT_STOPS)
        np.testing.assert_array_equal(res.forward.starts, f_s)
        np.testing.assert_array_equal(res.forward.stops, f_t)
        self.assertEqual(sorted(zip(res.forward.starts.tolist(), res.forward.stops.tolist())), [(0, 21), (4, 13)])

    # --- Alternative start codons ---

    def test_gtg_start_codon(self):
        """GTG is a valid prokaryotic start codon."""
        seq = "GTGAAATAA"  # GTG at 0, TAA at 6 -> ORF [0,9)
        res = self.finder.find(seq)
        self.assertListEqual(res.forward.starts.tolist(), [0])
        self.assertListEqual(res.forward.stops.tolist(), [9])

    def test_ttg_start_codon(self):
        """TTG is a valid prokaryotic start codon."""
        seq = "TTGAAATAA"  # TTG at 0, TAA at 6 -> ORF [0,9)
        res = self.finder.find(seq)
        self.assertListEqual(res.forward.starts.tolist(), [0])
        self.assertListEqual(res.forward.stops.tolist(), [9])

    def test_all_three_stop_codons(self):
        """TAA, TAG, TGA are all valid stop codons."""
        for stop in ["TAA", "TAG", "TGA"]:
            with self.subTest(stop=stop):
                seq = "ATGAAA" + stop
                res = self.finder.find(seq)
                self.assertListEqual(res.forward.starts.tolist(), [0])
                self.assertListEqual(res.forward.stops.tolist(), [9])

    def test_mixed_start_codons_same_frame(self):
        """ATG, GTG, TTG all pair with the same downstream stop."""
        seq = "ATGGTGTTGTAA"  # ATG@0, GTG@3, TTG@6, TAA@9
        res = self.finder.find(seq)
        starts = res.forward.starts.tolist()
        stops = res.forward.stops.tolist()
        # All three starts should pair with TAA at 9 -> stop at 12
        self.assertEqual(len(starts), 3)
        for s in [0, 3, 6]:
            self.assertIn(s, starts)
        for t in stops:
            self.assertEqual(t, 12)

    # --- Edge cases ---

    def test_no_start_codons(self):
        """Sequence with stop codons but no start codons."""
        seq = "CCCTAACCCTAGCCCTGA"
        res = self.finder.find(seq)
        self.assertEqual(res.forward.starts.size, 0)

    def test_no_stop_codons(self):
        """Sequence with start codons but no stop codons -> no ORFs (no partial ORFs)."""
        seq = "ATGCCCGGGAAACCC"
        res = self.finder.find(seq)
        # No stop in frame 0 -> ATG at 0 has no downstream stop -> discarded
        (f_s, f_t), _ = _orfs_reference_both_strands(seq, DEFAULT_STARTS, DEFAULT_STOPS)
        np.testing.assert_array_equal(res.forward.starts, f_s)
        np.testing.assert_array_equal(res.forward.stops, f_t)

    def test_n_containing_sequence(self):
        """ORFs with high N-fraction are dropped by post-filter."""
        seq = "ATGNNNNNNTAA"  # ATG at 0, TAA at 9 -> ORF [0, 12), 6/12 = 50% N -> dropped
        res = self.finder.find(seq)
        # N-fraction 0.5 > max_n_fraction 0.1 -> filtered out
        self.assertEqual(res.forward.starts.size, 0)
        self.assertEqual(res.forward.stops.size, 0)

    def test_single_codon_sequence(self):
        """Sequence that is exactly one codon (3bp)."""
        # ATG alone - start but no stop -> no ORF
        res = self.finder.find("ATG")
        self.assertEqual(res.forward.starts.size, 0)
        # TAA alone - stop but no start -> no ORF
        res = self.finder.find("TAA")
        self.assertEqual(res.forward.starts.size, 0)

    def test_adjacent_start_and_stop(self):
        """A start codon directly followed by a stop (TGA) is a 6-bp ORF."""
        seq = "ATGTGA"  # ATG at 0, TGA at 3 -> ORF [0,6)
        res = self.finder.find(seq)
        self.assertListEqual(res.forward.starts.tolist(), [0])
        self.assertListEqual(res.forward.stops.tolist(), [6])

    def test_orf_length_always_multiple_of_3(self):
        """All ORF lengths should be multiples of 3 (in-frame start->stop)."""
        rng = random.Random(123)
        for _ in range(30):
            length = rng.randint(20, 500)
            seq = "".join(rng.choices("ACGT", k=length))
            res = self.finder.find(seq)
            for starts, stops in [(res.forward.starts, res.forward.stops), (res.reverse.starts, res.reverse.stops)]:
                if starts.size > 0:
                    lengths = stops - starts
                    self.assertTrue(
                        np.all(lengths % 3 == 0), f"Non-multiple-of-3 ORF lengths found: {lengths[lengths % 3 != 0]}"
                    )

    def test_reverse_strand_coordinates_are_forward_reference(self):
        """Reverse strand coordinates should be in the forward strand reference frame."""
        seq = "ATGAAATGA"  # Forward: ORF [0,9)
        rc = _rc(seq)  # "TCATTTCAT" - on this RC, ATG at 0 -> ORF [0,9)
        # If we search "TCATTTCAT", reverse strand ORF maps to forward coords [0,9)
        res = self.finder.find(rc)
        if res.reverse.starts.size > 0:
            for s, t in zip(res.reverse.starts, res.reverse.stops):
                self.assertGreaterEqual(s, 0)
                self.assertLessEqual(t, len(rc))
                self.assertGreater(t, s)

    def test_many_orfs_large_sequence(self):
        """Verify correctness on a larger sequence with many ORFs."""
        rng = random.Random(42)
        seq = "".join(rng.choices("ACGT", k=3000))
        res = self.finder.find(seq)
        (f_s, f_t), (r_s, r_t) = _orfs_reference_both_strands(seq, DEFAULT_STARTS, DEFAULT_STOPS)
        np.testing.assert_array_equal(res.forward.starts, f_s)
        np.testing.assert_array_equal(res.forward.stops, f_t)
        np.testing.assert_array_equal(res.reverse.starts, r_s)
        np.testing.assert_array_equal(res.reverse.stops, r_t)

    def test_results_sorted_by_start(self):
        """ORF results should be sorted by start coordinate."""
        rng = random.Random(99)
        for _ in range(10):
            seq = "".join(rng.choices("ACGT", k=500))
            res = self.finder.find(seq)
            if res.forward.starts.size > 1:
                self.assertTrue(np.all(np.diff(res.forward.starts) >= 0), "Forward ORFs not sorted by start")
            if res.reverse.starts.size > 1:
                self.assertTrue(np.all(np.diff(res.reverse.starts) >= 0), "Reverse ORFs not sorted by start")

    def test_stop_always_greater_than_start(self):
        """stop > start for every ORF on both strands."""
        rng = random.Random(77)
        for _ in range(20):
            seq = "".join(rng.choices("ACGT", k=300))
            res = self.finder.find(seq)
            for starts, stops in [(res.forward.starts, res.forward.stops), (res.reverse.starts, res.reverse.stops)]:
                if starts.size > 0:
                    self.assertTrue(np.all(stops > starts))

    def test_orfs_within_sequence_bounds(self):
        """All ORF coordinates should be within [0, len(seq)]."""
        rng = random.Random(55)
        for _ in range(20):
            length = rng.randint(10, 1000)
            seq = "".join(rng.choices("ACGT", k=length))
            res = self.finder.find(seq)
            for starts, stops in [(res.forward.starts, res.forward.stops), (res.reverse.starts, res.reverse.stops)]:
                if starts.size > 0:
                    self.assertTrue(np.all(starts >= 0))
                    self.assertTrue(np.all(stops <= length))

    # --- Length filtering on both strands ---

    def test_min_len_filters_both_strands(self):
        """min_len should filter ORFs on both forward and reverse strands."""
        seq = "ATGAAATGA" + "TCATTTCAT"  # a 9-bp ORF on each strand: [0,9) forward, [9,18) reverse
        res = self.finder.find(seq)
        self.assertEqual(list(zip(res.forward.starts.tolist(), res.forward.stops.tolist())), [(0, 9)])
        self.assertEqual(list(zip(res.reverse.starts.tolist(), res.reverse.stops.tolist())), [(9, 18)])
        res = CPUORFFinder(min_len=12).find(seq)
        self.assertEqual(res.forward.starts.size, 0)
        self.assertEqual(res.reverse.starts.size, 0)

    def test_max_len_filters_both_strands(self):
        """max_len should filter ORFs on both strands."""
        seq = "ATGAAACCCGGGTTTAAATGA"  # Forward: 21bp ORF
        finder = CPUORFFinder(max_len=15)
        res = finder.find(seq)
        # 21bp ORF should be filtered out
        for starts, stops in [(res.forward.starts, res.forward.stops), (res.reverse.starts, res.reverse.stops)]:
            if starts.size > 0:
                lengths = stops - starts
                self.assertTrue(np.all(lengths <= 15))

    # --- Biological realism ---

    def test_known_ecoli_like_sequence(self):
        """Test with a realistic E.coli-like gene fragment."""
        # A short realistic coding sequence with proper start/stop
        gene = "ATGAAAGCGATTATTGGTCTGGGTGCTTATAAT" + "TAA"
        # Pad with flanking sequence
        seq = "GCGCGC" + gene + "TTTTTT"
        res = self.finder.find(seq)
        (f_s, f_t), (r_s, r_t) = _orfs_reference_both_strands(seq, DEFAULT_STARTS, DEFAULT_STOPS)
        np.testing.assert_array_equal(res.forward.starts, f_s)
        np.testing.assert_array_equal(res.forward.stops, f_t)
        # The main gene ORF should be found
        self.assertIn(6, res.forward.starts.tolist())

    def test_sequence_with_palindromic_site(self):
        """A sequence containing a palindromic site (AGATCT): both strands match the reference."""
        seq = "ATGAGATCTTAA"
        res = self.finder.find(seq)
        (f_s, f_t), (r_s, r_t) = _orfs_reference_both_strands(seq, DEFAULT_STARTS, DEFAULT_STOPS)
        np.testing.assert_array_equal(res.forward.starts, f_s)
        np.testing.assert_array_equal(res.forward.stops, f_t)
        np.testing.assert_array_equal(res.reverse.starts, r_s)
        np.testing.assert_array_equal(res.reverse.stops, r_t)

    def test_random_5kb_matches_reference(self):
        """A random 5 kb sequence: both strands match the reference scan."""
        rng = random.Random(2024)
        seq = "".join(rng.choices("ACGT", k=5000))
        res = self.finder.find(seq)
        (f_s, f_t), (r_s, r_t) = _orfs_reference_both_strands(seq, DEFAULT_STARTS, DEFAULT_STOPS)
        np.testing.assert_array_equal(res.forward.starts, f_s)
        np.testing.assert_array_equal(res.forward.stops, f_t)
        np.testing.assert_array_equal(res.reverse.starts, r_s)
        np.testing.assert_array_equal(res.reverse.stops, r_t)
        self.assertGreater(res.forward.starts.size, 0, "Expected forward ORFs in 5000bp random seq")
        self.assertGreater(res.reverse.starts.size, 0, "Expected reverse ORFs in 5000bp random seq")

    def test_consecutive_stop_codons(self):
        """Multiple consecutive stop codons - start should pair with first."""
        seq = "ATGAAATAATAGTGA"  # ATG@0, TAA@6, TAG@9, TGA@12
        res = self.finder.find(seq)
        # ATG at 0 should pair with TAA at 6 -> ORF [0,9)
        self.assertIn(0, res.forward.starts.tolist())
        idx = res.forward.starts.tolist().index(0)
        self.assertEqual(res.forward.stops[idx], 9)

    def test_stop_before_start_in_frame(self):
        """A stop codon before any start in a frame should not affect anything."""
        seq = "TAACCCATGAAATAG"  # TAA@0, ATG@6, TAG@12
        res = self.finder.find(seq)
        # ATG@6 should pair with TAG@12 -> ORF [6,15)
        self.assertIn(6, res.forward.starts.tolist())
        idx = res.forward.starts.tolist().index(6)
        self.assertEqual(res.forward.stops[idx], 15)


class ORFScanResultPropertyTests(unittest.TestCase):
    """Tests for convenience properties on ORFScanResult and ORFSearchResult."""

    def setUp(self):
        from gene_finder.preprocess.find_orf_cpu import ORFScanResult, ORFSearchResult

        self.ORFScanResult = ORFScanResult
        self.ORFSearchResult = ORFSearchResult

    def test_num_orfs(self):
        r = self.ORFScanResult(starts=np.array([0, 10, 20]), stops=np.array([9, 19, 29]))
        self.assertEqual(r.num_orfs, 3)

    def test_num_orfs_empty(self):
        r = self.ORFScanResult(starts=np.array([], dtype=np.int32), stops=np.array([], dtype=np.int32))
        self.assertEqual(r.num_orfs, 0)

    def test_lengths(self):
        r = self.ORFScanResult(starts=np.array([0, 10, 20]), stops=np.array([9, 25, 30]))
        np.testing.assert_array_equal(r.lengths, [9, 15, 10])

    def test_is_empty_true(self):
        r = self.ORFScanResult(starts=np.array([], dtype=np.int32), stops=np.array([], dtype=np.int32))
        self.assertTrue(r.is_empty)

    def test_is_empty_false(self):
        r = self.ORFScanResult(starts=np.array([0]), stops=np.array([9]))
        self.assertFalse(r.is_empty)

    def test_search_result_num_orfs(self):
        fwd = self.ORFScanResult(starts=np.array([0, 10]), stops=np.array([9, 19]))
        rev = self.ORFScanResult(starts=np.array([5]), stops=np.array([14]))
        sr = self.ORFSearchResult(forward=fwd, reverse=rev)
        self.assertEqual(sr.num_orfs, 3)

    def test_search_result_is_empty(self):
        empty = self.ORFScanResult(starts=np.array([], dtype=np.int32), stops=np.array([], dtype=np.int32))
        sr = self.ORFSearchResult(forward=empty, reverse=empty)
        self.assertTrue(sr.is_empty)

        nonempty = self.ORFScanResult(starts=np.array([0]), stops=np.array([9]))
        sr2 = self.ORFSearchResult(forward=nonempty, reverse=empty)
        self.assertFalse(sr2.is_empty)

    def test_unpacking_still_works(self):
        """NamedTuple unpacking should still give (forward, reverse) - not affected by properties."""
        fwd = self.ORFScanResult(starts=np.array([0]), stops=np.array([9]))
        rev = self.ORFScanResult(starts=np.array([5]), stops=np.array([14]))
        sr = self.ORFSearchResult(forward=fwd, reverse=rev)
        f, r = sr
        self.assertEqual(f.num_orfs, 1)
        self.assertEqual(r.num_orfs, 1)


# ---------- N-handling tests ----------


class ORFFinderNHandlingTests(unittest.TestCase):
    """Tests for N-aware codon suppression and N-fraction post-filter."""

    def setUp(self):
        self.finder = CPUORFFinder(min_len=0, max_n_fraction=0.1)

    def test_n_in_start_suppressed(self):
        """NTG should not be recognized as a start codon."""
        # NTG...TGA - NTG is not a valid start, no ORF
        seq = "NTGAAATGA"
        res = self.finder.find(seq)
        self.assertEqual(res.forward.num_orfs, 0)

    def test_real_start_still_works(self):
        """ATG after N-containing non-start still works."""
        # padding + ATG...TGA
        seq = "NNNNNNATGAAATGA"
        res = self.finder.find(seq)
        # ATG at 6, TGA at 12 -> ORF [6, 15), 0/9 N-fraction = 0% -> survives
        self.assertEqual(res.forward.num_orfs, 1)
        self.assertEqual(res.forward.starts[0], 6)
        self.assertEqual(res.forward.stops[0], 15)

    def test_n_in_stop_suppressed(self):
        """TNA should not be recognized as a stop codon."""
        # ATG...TNA...TAA - TNA is suppressed, ORF extends to TAA
        seq = "ATGAAATNAAAATAA"
        res = self.finder.find(seq)
        self.assertEqual(res.forward.num_orfs, 1)
        # Should extend past TNA to TAA at position 12
        self.assertEqual(res.forward.starts[0], 0)
        self.assertEqual(res.forward.stops[0], 15)

    def test_consecutive_n_drops_orf(self):
        """ORF with high N-fraction from consecutive Ns is dropped."""
        seq = "ATGAAA" + "NNN" * 10 + "AAATGA"
        res = self.finder.find(seq)
        # ORF body has 30/42 = 71% N -> dropped
        self.assertEqual(res.forward.num_orfs, 0)

    def test_scattered_n_drops_orf(self):
        """ORF with scattered Ns exceeding threshold is dropped."""
        # Build an ORF body that is ~50% N but with no consecutive run >= 3
        body = "AN" * 51  # 102 bases, 51 are N
        seq = "ATG" + body + "TGA"  # ORF [0,108): 51/108 = 47% N > 10% -> dropped
        self.assertEqual(CPUORFFinder(min_len=0, max_n_fraction=1.0).find(seq).forward.num_orfs, 1)  # filter off
        res = self.finder.find(seq)
        self.assertEqual(res.forward.num_orfs, 0)

    def test_low_n_fraction_passes(self):
        """Single N in a long ORF (low fraction) passes filter."""
        # ATG + 87 bp + NAA + TGA = 96 bp, 1/96 = 1.0% N -> survives
        seq = "ATG" + "AAA" * 29 + "N" + "AA" + "TGA"
        res = self.finder.find(seq)
        self.assertEqual(res.forward.num_orfs, 1)
        self.assertEqual(res.forward.starts[0], 0)

    def test_n_run_assembly_gap(self):
        """Long N-run (assembly gap) prevents ORFs from spanning."""
        # Two genes separated by a 60bp N-gap
        seq = "ATGAAATGA" + "N" * 60 + "ATGAAATGA"
        res = self.finder.find(seq)
        # Only ORFs NOT spanning the gap survive
        for i in range(res.forward.num_orfs):
            start, stop = int(res.forward.starts[i]), int(res.forward.stops[i])
            # Verify no ORF spans positions 9..69 (the N-gap)
            self.assertFalse(start < 9 and stop > 69, f"ORF [{start},{stop}) spans N-gap")

    def test_no_n_unchanged(self):
        """Clean sequence (no N) gives the plain ORF."""
        seq = "ATGAAATGA"
        res = self.finder.find(seq)
        self.assertEqual(res.forward.num_orfs, 1)
        self.assertEqual(res.forward.starts[0], 0)
        self.assertEqual(res.forward.stops[0], 9)

    def test_all_n_sequence(self):
        """All-N sequence produces no ORFs."""
        seq = "N" * 100
        res = self.finder.find(seq)
        self.assertEqual(res.forward.num_orfs, 0)
        self.assertEqual(res.reverse.num_orfs, 0)

    def test_max_n_fraction_one_disables_filter(self):
        """max_n_fraction=1.0 disables post-filter, ORFs with Ns survive."""
        finder = CPUORFFinder(min_len=0, max_n_fraction=1.0)
        seq = "ATGNNNNNNTAA"  # ATG at 0, TAA at 9
        res = finder.find(seq)
        # With max_n_fraction=1.0, post-filter is skipped -> ORF survives
        self.assertEqual(res.forward.num_orfs, 1)
        self.assertEqual(res.forward.starts[0], 0)
        self.assertEqual(res.forward.stops[0], 12)

    def test_reverse_strand_n_handling(self):
        """N handling works on reverse strand too."""
        # RC of "ATGAAATGA" = "TCATTTCAT"
        # Put an N-containing non-start on the reverse strand
        seq = "TCATTTCNT"  # RC = "ANG AAA TGA" -> ANG not a start
        res = self.finder.find(seq)
        # The reverse strand should not have an ORF starting at the N-containing codon
        for i in range(res.reverse.num_orfs):
            start = int(res.reverse.starts[i])
            stop = int(res.reverse.stops[i])
            # Extract the actual start codon on the reverse strand
            rc_start_codon = _rc(seq[stop - 3 : stop])
            self.assertNotIn("N", rc_start_codon, f"ORF [{start},{stop}) has N in start codon")

    def test_orf_ending_before_n_gap_not_filtered(self):
        """ORF ending right before an N-gap must NOT be dropped."""
        # ATG at 0, TAA at 3 -> ORF [0, 6), then NNN at positions 6-8.
        # The ORF does not contain any Ns and must survive.
        seq = "ATGTAA" + "NNN" + "ATGTAA"
        res = self.finder.find(seq)
        fwd_starts = res.forward.starts.tolist()
        fwd_stops = res.forward.stops.tolist()
        # ORF [0, 6) must survive - 0% N
        self.assertIn(0, fwd_starts, "ORF [0,6) before N-gap was incorrectly filtered")
        idx = fwd_starts.index(0)
        self.assertEqual(fwd_stops[idx], 6)
        # ORF [9, 15) must also survive - 0% N
        self.assertIn(9, fwd_starts, "ORF [9,15) after N-gap was incorrectly filtered")
        idx2 = fwd_starts.index(9)
        self.assertEqual(fwd_stops[idx2], 15)

    def test_orf_starting_after_n_gap_not_filtered(self):
        """ORF starting right after an N-gap must NOT be dropped."""
        seq = "NNN" + "ATGAAATGA"
        res = self.finder.find(seq)
        # ATG at 3, TGA at 9 -> ORF [3, 12). 0% N in ORF body.
        self.assertIn(3, res.forward.starts.tolist())


if __name__ == "__main__":
    unittest.main(verbosity=2)
