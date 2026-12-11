"""``scripts/data/download_ncbi_ground_truth.py``: md5 check of the downloaded genomes against a
``scripts/data/genome_sets`` table (no network: the download itself is faked)."""

import contextlib
import hashlib
import importlib.util
import io
import json
import logging
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "data" / "download_ncbi_ground_truth.py"


def _load():
    spec = importlib.util.spec_from_file_location("download_ncbi_ground_truth", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


D = _load()
FILES = {"a": (b">c1\nACGT\n", b"##gff-version 3\n"), "b": (b">c2\nGGCC\n", b"##gff-version 3\n#b\n")}


def _md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


class Md5CheckTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.catalog = self.d / "set.json"
        self.catalog.write_text(
            json.dumps({"organisms": [{"accession": f"GCF_{n}", "assembly": "A", "name": n} for n in FILES]})
        )
        rows = [f"{n}\tGCF_{n}\torg\t{_md5(fa)}\t{_md5(gff)}" for n, (fa, gff) in FILES.items()]
        self.tsv = self.d / "set.tsv"
        self.tsv.write_text(
            "# comment\nname\tassembly_accession\torganism\tfasta_md5\tgff_md5\n" + "\n".join(rows) + "\n"
        )

    def _fake_download(self, changed=()):
        def fake(acc, assembly, name, out, timeout=120):
            fa, gff = FILES[name]
            (Path(out) / f"{name}.fasta").write_bytes(fa)
            (Path(out) / f"{name}.gff").write_bytes(gff + (b"#re-annotated\n" if name in changed else b""))
            return True

        return fake

    def _main(self, *extra, changed=()):
        out = self.d / "out"
        argv = ["-o", str(out), "--organisms-json", str(self.catalog), "--no-shuffle", *extra]
        root = logging.getLogger()
        handlers = list(root.handlers)
        try:
            with (
                patch.object(D, "download_organism", side_effect=self._fake_download(changed)),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                D.main(argv)
        finally:  # main() adds a download.log file handler to the root logger
            for h in root.handlers[:]:
                if h not in handlers:
                    root.removeHandler(h)
                    h.close()
        return out

    def test_sibling_table_found(self):
        self.assertEqual(D.md5_table_for(str(self.catalog)), str(self.tsv))
        self.assertIsNone(D.md5_table_for(str(self.d / "other.json")))
        self.assertIsNone(D.md5_table_for(None))

    def test_load_table(self):
        table = D.load_md5_table(str(self.tsv))
        self.assertEqual(table["a"], (_md5(FILES["a"][0]), _md5(FILES["a"][1])))
        bad = self.d / "bad.tsv"
        bad.write_text("name\tfasta_md5\n")
        with self.assertRaises(ValueError):
            D.load_md5_table(str(bad))

    def test_matching_download_exits_zero(self):
        with self.assertLogs(D.logger, "INFO") as logs:
            self._main()
        self.assertTrue(any("md5: 2 genome(s) match" in m for m in logs.output))

    def test_mismatch_reported_and_exit_one(self):
        with self.assertLogs(D.logger, "WARNING") as logs, self.assertRaises(SystemExit) as cm:
            self._main(changed=("b",))
        self.assertEqual(cm.exception.code, 1)
        text = "\n".join(logs.output)
        self.assertIn("md5 mismatch for 1 file(s)", text)
        self.assertIn("b.gff", text)
        self.assertNotIn("a.gff", text)

    def test_explicit_table_and_opt_out(self):
        self._main("--no-verify-md5", changed=("a",))  # no check: no exit
        other = self.d / "copy.tsv"
        other.write_text(self.tsv.read_text())
        with self.assertRaises(SystemExit):
            self._main("--verify-md5", str(other), changed=("a",))

    def test_verify_skips_unlisted_and_missing(self):
        out = self.d / "x"
        out.mkdir()
        (out / "a.fasta").write_bytes(FILES["a"][0])  # a.gff missing: skipped (the download step reports it)
        self.assertEqual(D.verify_md5(str(out), ["a", "zzz"], D.load_md5_table(str(self.tsv))), [])

    def test_user_agent_carries_the_package_version(self):
        from gene_finder import __version__

        self.assertEqual(D._USER_AGENT, f"DeepGeneFinder/{__version__}")


if __name__ == "__main__":
    unittest.main()
