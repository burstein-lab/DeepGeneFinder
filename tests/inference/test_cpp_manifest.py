"""The shared ``dgf_infer --manifest`` runner (``gene_finder.inference.cpp_manifest``), with a fake engine."""

import os
import stat
import tempfile
import unittest

from gene_finder.inference.cpp_manifest import predictions_ms, read_cds_calls, run_manifest

# Writes one GFF3 per manifest line and echoes its arguments; exits 3 when --fail is passed.
_FAKE = """#!/bin/bash
for a in "$@"; do [ "$a" = "--fail" ] && { echo "boom" >&2; exit 3; }; done
prev=""; man=""
for a in "$@"; do [ "$prev" = "--manifest" ] && man="$a"; prev="$a"; done
while IFS=$'\\t' read -r fa out; do
  printf '##gff-version 3\\nc1\\tDGF\\tCDS\\t1\\t90\\t.\\t+\\t0\\t.\\nc2\\tDGF\\tCDS\\t11\\t100\\t.\\t-\\t0\\t.\\n' > "$out"
done < "$man"
echo "args: $*"
echo "Wrote 2 predictions in 12.5 ms"
"""


class CppManifestTests(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.exe = os.path.join(self.td.name, "dgf_infer")
        with open(self.exe, "w") as f:
            f.write(_FAKE)
        os.chmod(self.exe, os.stat(self.exe).st_mode | stat.S_IXUSR)

    def tearDown(self):
        self.td.cleanup()

    def test_run_read_and_time(self):
        work = os.path.join(self.td.name, "w")
        r, outs = run_manifest(self.exe, "m.singlepass.json", ["a.fa", "b.fa"], work, ["-f", "gff3", "--pipelines", 2])
        self.assertEqual(outs, [os.path.join(work, "0.gff"), os.path.join(work, "1.gff")])
        with open(os.path.join(work, "jobs.tsv")) as f:
            self.assertEqual(f.read(), f"a.fa\t{outs[0]}\nb.fa\t{outs[1]}\n")
        self.assertIn(f"args: -f gff3 --pipelines 2 --manifest {work}/jobs.tsv m.singlepass.json", r.stdout)
        self.assertEqual(predictions_ms(r.stdout), 12.5)
        self.assertEqual(read_cds_calls(outs[1]), {("c1", 0, 90, 1), ("c2", 10, 100, -1)})
        self.assertEqual(read_cds_calls(outs[1], keep={"c2"}), {("c2", 10, 100, -1)})

    def test_failure_raises_with_stderr(self):
        with self.assertRaisesRegex(RuntimeError, r"(?s)dgf_infer failed \(3\).*boom"):
            run_manifest(self.exe, "m.json", ["a.fa"], os.path.join(self.td.name, "w"), ["--fail"])

    def test_no_timing_line(self):
        self.assertIsNone(predictions_ms("Total time: 3 ms\n"))


if __name__ == "__main__":
    unittest.main()
