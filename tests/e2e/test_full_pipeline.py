"""End-to-end: FASTA -> predict -> GFF3, checked against the input.

Stitches the user-visible Python workflow together to catch
cross-module regressions - e.g. seq_id mismatches, coordinate-frame bugs.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest

from tests.e2e._helpers import (
    build_tiny_checkpoint,
    make_tiny_fasta,
    run_cli,
)


class TestFullPipeline(unittest.TestCase):
    def test_gff3_ids_and_coords_match_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            fasta_dir = os.path.join(tmp, "fasta_in")
            os.makedirs(fasta_dir)
            fasta = os.path.join(fasta_dir, "seqs.fasta")
            seq_bodies = make_tiny_fasta(fasta, n_seqs=2, seq_len=4000, seed=1)
            expected_ids = {f"seq{i}" for i in range(len(seq_bodies))}

            # --- 1. predict -----------------------------------------------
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

            pred_dir = os.path.join(tmp, "predictions")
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
                    pred_dir,
                ],
                timeout=240,
            )

            gff3 = os.path.join(pred_dir, "predictions.gff3")
            self.assertTrue(os.path.isfile(gff3))

            # --- 2. cross-checks on predict output -----------------------
            rows = []
            with open(gff3) as f:
                for ln in f:
                    if not ln or ln.startswith("#"):
                        continue
                    rows.append(ln.rstrip("\n").split("\t"))
            self.assertGreater(len(rows), 0, "predict produced no GFF3 rows")

            # seq_id field in GFF3 must match the FASTA record IDs - catches
            # any mis-plumbing of source_file vs record_id through the
            # prediction DataFrame -> writer path.
            predicted_ids = {r[0] for r in rows}
            self.assertTrue(
                predicted_ids.issubset(expected_ids),
                f"unexpected seq_ids in GFF3: {predicted_ids - expected_ids}",
            )

            # Coordinates must be 1-based and within sequence bounds.
            id_to_len = {f"seq{i}": len(b) for i, b in enumerate(seq_bodies)}
            for fields in rows:
                seq_id = fields[0]
                start, end = int(fields[3]), int(fields[4])
                self.assertGreaterEqual(start, 1, f"GFF3 start must be \N{GREATER-THAN OR EQUAL TO}1, got {start}")
                self.assertLessEqual(end, id_to_len[seq_id], f"ORF end {end} > seq length {id_to_len[seq_id]}")
                self.assertLessEqual(start, end, f"start > end in row: {fields}")
                strand = fields[6]
                self.assertIn(strand, ("+", "-"))


if __name__ == "__main__":
    unittest.main()
