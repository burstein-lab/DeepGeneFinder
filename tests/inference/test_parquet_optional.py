"""pyarrow is optional (the [parquet] extra): predict's default output (GFF3) and every other format work without it,
and asking for Parquet without it stops before the run with an install hint."""

import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from gene_finder.inference import run

REPO = Path(__file__).resolve().parents[2]

# Run in a fresh interpreter where `import pyarrow` fails, as on an install without the extra.
_WITHOUT_PYARROW = textwrap.dedent("""
    import sys
    sys.modules["pyarrow"] = None  # makes `import pyarrow` raise ImportError
    from gene_finder.inference import output_writers, parquet_schema, protein, run  # noqa: F401

    assert not parquet_schema.have_pyarrow()
    assert parquet_schema.CORE_COLUMNS[0] == "sequence_id"
    try:
        parquet_schema.CORE_SCHEMA
    except ImportError as e:
        assert "deepgenefinder[parquet]" in str(e), e
    else:
        raise AssertionError("CORE_SCHEMA without pyarrow")
    try:
        run.main([sys.argv[1], "--device", "cpu", "-o", sys.argv[2], "--out-format", "gff3,parquet"])
    except SystemExit as e:
        assert "deepgenefinder[parquet]" in str(e.code), e.code
    else:
        raise AssertionError("predict --out-format parquet without pyarrow")
    import os
    assert not os.path.exists(sys.argv[2]), "stopped before writing anything"
    print("ok")
    """)


class ParquetOptionalTest(unittest.TestCase):
    def test_gff3_is_the_default(self):
        self.assertEqual(run.build_parser().parse_args(["x.fa"]).out_format, "gff3")

    def test_import_loads_no_dataframe_library(self):
        code = (
            "import sys; from gene_finder.inference import parquet_schema; "
            "print(sorted(m for m in ('numpy', 'pandas', 'pyarrow') if m in sys.modules))"
        )
        env = {**os.environ, "PYTHONPATH": str(REPO) + os.pathsep + os.environ.get("PYTHONPATH", "")}
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)
        self.assertEqual(r.stdout.strip(), "[]", r.stderr[-2000:])

    def test_broken_pyarrow_counts_as_missing(self):
        with tempfile.TemporaryDirectory() as d:
            os.mkdir(os.path.join(d, "pyarrow"))
            Path(d, "pyarrow", "__init__.py").write_text("raise ImportError('undefined symbol')\n")
            env = {**os.environ, "PYTHONPATH": os.pathsep.join([d, str(REPO), os.environ.get("PYTHONPATH", "")])}
            code = "from gene_finder.inference import parquet_schema; print(parquet_schema.have_pyarrow())"
            r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)
        self.assertEqual(r.stdout.strip(), "False", r.stderr[-2000:])

    def test_without_pyarrow(self):
        with tempfile.TemporaryDirectory() as d:
            fasta = os.path.join(d, "in.fa")
            with open(fasta, "w") as f:
                f.write(">c1\nACGTACGTAC\n")
            env = {**os.environ, "PYTHONPATH": str(REPO) + os.pathsep + os.environ.get("PYTHONPATH", "")}
            r = subprocess.run(
                [sys.executable, "-c", _WITHOUT_PYARROW, fasta, os.path.join(d, "out")],
                capture_output=True,
                text=True,
                env=env,
                timeout=300,
            )
        self.assertEqual(r.returncode, 0, r.stderr[-3000:])
        self.assertEqual(r.stdout.strip().splitlines()[-1], "ok")


if __name__ == "__main__":
    unittest.main()
