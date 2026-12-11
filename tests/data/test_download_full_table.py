"""scripts/data/full_table/download_full_table.sh with a fake ``curl``: failures are reported, the run goes on.

A failed download must not abort the whole script: ``fetch`` runs as ``if ! fetch``, where ``set -e`` is suspended,
so a broken archive must be caught explicitly (not reported as "success"), and a ``grep`` on a missing GFF (under
``pipefail``) must not kill the script at the first bad genome.
"""

import hashlib
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPT = os.path.join(ROOT, "scripts", "data", "full_table", "download_full_table.sh")

# Fake curl: writes the NCBI Datasets zip for the accession in the URL. Behavior by accession name:
# DLFAIL* -> HTTP error (exit 22); NOFNA* -> a valid zip without the FASTA; TT11* -> GFF with transl_table=11;
# anything else -> a good table-4 genome.
_FAKE_CURL = r"""#!{python}
import re, sys, zipfile
args = sys.argv[1:]
out = args[args.index("-o") + 1]
url = [a for a in args if a.startswith("http")][0]
acc = re.search(r"/accession/([^/]+)/download", url).group(1)
if acc.startswith("DLFAIL"):
    sys.stderr.write("curl: (22) The requested URL returned error: 404\n")
    sys.exit(22)
tt = 11 if acc.startswith("TT11") else 4
with zipfile.ZipFile(out, "w") as z:
    z.writestr("README.md", "fake")
    if not acc.startswith("NOFNA"):
        z.writestr(f"ncbi_dataset/data/{{acc}}/{{acc}}_genomic.fna", f">{{acc}}.1 Mycoplasma fakeum\nACGTACGT\n")
    z.writestr(f"ncbi_dataset/data/{{acc}}/genomic.gff", f"c\tRefSeq\tCDS\t1\t6\t.\t+\t0\tID=x;transl_table={{tt}}\n")
"""


def _md5(s: str) -> str:
    return hashlib.md5(s.encode()).hexdigest()


@unittest.skipUnless(shutil.which("bash") and shutil.which("unzip"), "needs bash + unzip")
class DownloadFullTableTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.bin = os.path.join(self.tmp, "bin")
        os.makedirs(self.bin)
        curl = os.path.join(self.bin, "curl")
        with open(curl, "w") as fh:
            fh.write(_FAKE_CURL.format(python=sys.executable))
        os.chmod(curl, os.stat(curl).st_mode | stat.S_IEXEC)
        self.out = os.path.join(self.tmp, "out")
        self.manifest = os.path.join(self.tmp, "manifest.tsv")
        rows = []
        for acc in ("GOODA", "DLFAILB", "NOFNAC", "TT11D", "GOODE"):
            fna = f">{acc}.1 Mycoplasma fakeum\nACGTACGT\n"
            gff = "c\tRefSeq\tCDS\t1\t6\t.\t+\t0\tID=x;transl_table=4\n"
            rows.append("\t".join([acc, "4", "train", "src", "1", "4", _md5(fna), _md5(gff)]))
        with open(self.manifest, "w") as fh:
            fh.write("# acc\ttable\tsplit\tsrc\tn_cds\ttt\tfna_md5\tgff_md5\n" + "\n".join(rows) + "\n")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _run(self, script=SCRIPT):
        env = dict(os.environ, PATH=self.bin + os.pathsep + os.environ["PATH"])
        env.update(FULL_TABLE_MANIFEST=self.manifest, FULL_TABLE_RETRY_SLEEP="0")
        return subprocess.run(["bash", script, self.out, "train"], env=env, capture_output=True, text=True, timeout=120)

    def test_failures_are_reported_and_the_run_continues(self):
        r = self._run()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        out = r.stdout
        self.assertIn("DLFAILB FAIL (download)", out)
        self.assertIn("NOFNAC FAIL (download)", out)  # archive without a FASTA: not a silent "success"
        self.assertIn("TT11D FAIL (transl_table transl_table=11,, expected 4) -> removed", out)
        self.assertIn("done: 2 genomes", out)  # GOODE, after three failures, was still fetched
        self.assertIn("3 failures", out)
        self.assertIn("failed: DLFAILB NOFNAC TT11D", out)
        d = os.path.join(self.out, "train", "t4")
        self.assertEqual(sorted(os.listdir(d)), ["GOODA.fna", "GOODA.gff", "GOODE.fna", "GOODE.gff"])
        self.assertNotIn("md5 differs", out)
        # a second run skips the present genomes (md5 match) and retries only the failures
        r2 = self._run()
        self.assertEqual(r2.returncode, 1)
        self.assertNotIn("GOODA", r2.stdout)
        self.assertIn("failed: DLFAILB NOFNAC TT11D", r2.stdout)

    def test_all_good_exits_zero(self):
        with open(self.manifest) as fh:
            keep = [ln for ln in fh if ln.startswith(("#", "GOOD"))]
        with open(self.manifest, "w") as fh:
            fh.writelines(keep)
        r = self._run()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("done: 2 genomes in", r.stdout)
        self.assertIn("0 failures", r.stdout)


if __name__ == "__main__":
    unittest.main()
