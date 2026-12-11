"""The two keep-best-per-stop implementations agree when every row is a positive.

``metrics.keep_best_per_stop`` (the benchmarks: dicts, first maximum wins) and
``PredictionOutput.filter_most_probable_by_stop`` (production: pandas, restricted to ``pred == 1``) are different
protocol steps and stay separate; on an all-positive contig they must pick the same start per stop."""

import unittest

import numpy as np
import torch

from gene_finder.evaluation.metrics import keep_best_per_stop
from gene_finder.inference.prediction_output import PredictionOutput


def _rows(seed: int, n_stops: int = 60, ties: bool = False):
    rng = np.random.default_rng(seed)
    pos, strands, probs = [], [], []
    for k in range(n_stops):
        strand = 1 if k % 2 else -1
        stop = 3000 + 300 * k  # forward stop (+) or forward start (-) of the biological stop codon
        for j in range(int(rng.integers(1, 6))):
            length = 90 + 3 * int(rng.integers(0, 80)) + 3 * j
            pos.append((stop - length, stop) if strand == 1 else (stop, stop + length))
            strands.append(strand)
            probs.append(0.5 if ties else float(rng.uniform(0.01, 0.99)))
    order = rng.permutation(len(pos))  # candidates of one stop are not contiguous
    return [pos[i] for i in order], [strands[i] for i in order], np.asarray(probs, np.float64)[order]


def _logits(probs):
    p = np.clip(probs, 1e-6, 1 - 1e-6)
    return torch.from_numpy(np.stack([np.zeros_like(p), np.log(p / (1 - p))], axis=1)).float()


def _production(pos, strands, probs):
    out = PredictionOutput(
        logits=_logits(probs),
        positions=np.asarray(pos, np.int64),
        sequence_ids=np.zeros(len(pos), np.int64),
        strands=np.asarray(strands, np.int8),
        frames=np.asarray([a % 3 if s == 1 else b % 3 for (a, b), s in zip(pos, strands)], np.int8),
        confidence_threshold=0.0,  # every row is a positive
    ).filter_most_probable_by_stop(compact=True)
    return out


class KeepBestAgreement(unittest.TestCase):
    def test_same_start_per_stop(self):
        for seed in range(5):
            pos, strands, probs = _rows(seed)
            out = _production(pos, strands, probs)
            # the scores the production path compares (float32 softmax), so both see the same ties
            sc = torch.softmax(_logits(probs), dim=1)[:, 1].numpy()
            bench = keep_best_per_stop(pos, strands, sc)
            self.assertEqual(
                {(r["start"], r["stop"], r["strand"]) for r in bench},
                {(int(a), int(b), int(s)) for (a, b), s in zip(out.positions, out.strands)},
            )
            self.assertEqual(len(bench), len(out))

    def test_ties_keep_the_first_row(self):
        pos, strands, probs = _rows(7, ties=True)
        out = _production(pos, strands, probs)
        bench = keep_best_per_stop(pos, strands, probs)
        first = {}
        for (a, b), s in zip(pos, strands):
            first.setdefault((s, b if s == 1 else a), (a, b, s))
        self.assertEqual({(r["start"], r["stop"], r["strand"]) for r in bench}, set(first.values()))
        self.assertEqual(
            {(int(a), int(b), int(s)) for (a, b), s in zip(out.positions, out.strands)}, set(first.values())
        )


if __name__ == "__main__":
    unittest.main()
