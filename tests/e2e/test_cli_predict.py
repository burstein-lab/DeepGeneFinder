"""End-to-end: ``gene-finder predict`` as a subprocess on CPU.

Uses a tiny untrained model - scores are noisy but the goal here is
wiring: argparse -> InferenceConfig -> GenePredictionPipeline ->
output writers. A threshold of 0.0 with --no-wis passes every per-stop
best ORF to the GFF3 writer so we can assert on output format.
"""

from __future__ import annotations

import csv
import json
import os
import tempfile
import unittest

from tests.e2e._helpers import build_tiny_checkpoint, make_tiny_fasta, run_cli


class TestCliPredict(unittest.TestCase):
    def test_help_exits_zero(self):
        proc = run_cli(["predict", "--help"], check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_gff3_output_on_cpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            fasta = os.path.join(tmp, "seqs.fasta")
            make_tiny_fasta(fasta, seq_len=2000, seed=0)

            ckpt = os.path.join(tmp, "tiny.pt")
            build_tiny_checkpoint(ckpt)

            # Override expensive defaults so the CPU run finishes quickly.
            cfg_json = os.path.join(tmp, "infer.json")
            with open(cfg_json, "w") as f:
                json.dump(
                    {
                        "batch_size": 64,
                        "use_tensor_cores": False,
                        "tqdm_bar": False,
                        "wis_enabled": False,  # every per-stop argmax survives, as this test wants
                    },
                    f,
                )

            out_dir = os.path.join(tmp, "predictions")
            run_cli(
                [
                    "predict",
                    fasta,
                    "--config",
                    cfg_json,
                    "--ckpt",
                    ckpt,
                    "--device",
                    "cpu",
                    "--out-format",
                    "gff3",
                    "--threshold",
                    "0.0",
                    "-o",
                    out_dir,
                ],
                timeout=240,
            )

            # Output structure
            self.assertTrue(os.path.isdir(out_dir), f"output dir missing: {out_dir}")
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "inference_config.json")))

            gff3 = os.path.join(out_dir, "predictions.gff3")
            self.assertTrue(os.path.isfile(gff3), f"predictions.gff3 missing in {out_dir}")

            with open(gff3) as f:
                lines = f.read().splitlines()

            # Strict header
            self.assertTrue(lines[0].startswith("##gff-version 3"), f"bad GFF3 header: {lines[0]!r}")

            # At least one data row; each row has 9 tab fields; start <= end.
            data_rows = [ln for ln in lines if ln and not ln.startswith("#")]
            self.assertGreater(len(data_rows), 0, "no GFF3 data rows - did predict silently skip?")
            for row in data_rows[:20]:
                fields = row.split("\t")
                self.assertEqual(len(fields), 9, f"expected 9 GFF3 fields, got {len(fields)}: {row!r}")
                start, end = int(fields[3]), int(fields[4])
                self.assertLessEqual(start, end, f"start > end in {row!r}")

    def test_csv_default_is_closed_vs_half_open(self):
        """No --coords flag => 1-based closed CSV (the default); --coords half-open => 0-based."""
        with tempfile.TemporaryDirectory() as tmp:
            fasta = os.path.join(tmp, "seqs.fasta")
            make_tiny_fasta(fasta, seq_len=2000, seed=0)
            ckpt = os.path.join(tmp, "tiny.pt")
            build_tiny_checkpoint(ckpt)
            cfg_json = os.path.join(tmp, "infer.json")
            with open(cfg_json, "w") as f:
                json.dump(
                    {
                        "batch_size": 64,
                        "use_tensor_cores": False,
                        "tqdm_bar": False,
                        "wis_enabled": False,  # every per-stop argmax survives, as this test wants
                    },
                    f,
                )

            def run(out_sub, extra):
                out_dir = os.path.join(tmp, out_sub)
                run_cli(
                    [
                        "predict",
                        fasta,
                        "--config",
                        cfg_json,
                        "--ckpt",
                        ckpt,
                        "--device",
                        "cpu",
                        "--out-format",
                        "csv",
                        "--threshold",
                        "0.0",
                        "-o",
                        out_dir,
                    ]
                    + extra,
                    timeout=240,
                )
                with open(os.path.join(out_dir, "predictions.csv")) as fh:
                    return list(csv.DictReader(fh))

            closed = run("pred_default", [])  # default (closed)
            half_open = run("pred_ho", ["--coords", "half-open"])

            self.assertEqual(len(closed), len(half_open))
            self.assertGreater(len(closed), 0, "no predictions emitted")

            # Align by everything except start; closed.start must be half_open.start + 1.
            def key(r):
                return (r["sequence_id"], r["stop"], r["strand"], r["frame"], r["length"])

            ho_by_key = {key(r): r for r in half_open}
            for r in closed:
                h = ho_by_key.get(key(r))
                self.assertIsNotNone(h, f"closed row not found in half-open output: {r}")
                self.assertEqual(int(r["start"]), int(h["start"]) + 1)
                self.assertEqual(r["stop"], h["stop"])
                self.assertEqual(r["length"], h["length"])


if __name__ == "__main__":
    unittest.main()
