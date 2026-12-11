"""Tests for the stop-group listwise ranking loss."""

import unittest

import numpy as np
import torch

from gene_finder.training.losses.listwise import compute_stop_group_listwise_loss


def _ids(*values):
    return torch.tensor(values, dtype=torch.long)


class TestListwiseLoss(unittest.TestCase):
    def test_zero_loss_when_no_groups_qualify(self):
        # All samples in distinct groups - no group has >=2 members.
        logits = torch.tensor([[0.1, 0.9], [0.2, 0.8], [0.3, 0.7]])
        labels = torch.tensor([1, 0, 0])
        result = compute_stop_group_listwise_loss(logits, labels, _ids(0, 1, 2))
        self.assertEqual(result["num_groups"], 0)
        self.assertEqual(result["top1_correct"], 0)
        self.assertEqual(result["loss"].item(), 0.0)

    def test_zero_loss_when_group_has_no_positive(self):
        # Two samples share a group but neither is positive -> group skipped.
        logits = torch.tensor([[0.1, 0.9], [0.2, 0.8]])
        labels = torch.tensor([0, 0])
        result = compute_stop_group_listwise_loss(logits, labels, _ids(0, 0))
        self.assertEqual(result["num_groups"], 0)

    def test_small_loss_when_positive_ranks_top1(self):
        # Group: positive (sample 0) has higher log-odds than negative (sample 1).
        logits = torch.tensor([[-2.0, 2.0], [2.0, -2.0]])
        labels = torch.tensor([1, 0])
        result = compute_stop_group_listwise_loss(logits, labels, _ids(0, 0))
        self.assertEqual(result["num_groups"], 1)
        self.assertEqual(result["top1_correct"], 1)
        self.assertLess(result["loss"].item(), 0.1)

    def test_large_loss_when_positive_ranks_bottom(self):
        # Group: positive (sample 0) has much lower log-odds than negative.
        logits = torch.tensor([[2.0, -2.0], [-2.0, 2.0]])
        labels = torch.tensor([1, 0])
        result = compute_stop_group_listwise_loss(logits, labels, _ids(0, 0))
        self.assertEqual(result["num_groups"], 1)
        self.assertEqual(result["top1_correct"], 0)
        self.assertGreater(result["loss"].item(), 4.0)

    def test_multiple_groups_average(self):
        # Two groups, each with one positive ranked top-1 - mean loss small.
        logits = torch.tensor(
            [
                [-2.0, 2.0],  # group A, positive
                [2.0, -2.0],  # group A, negative
                [-1.0, 1.0],  # group B, positive
                [1.0, -1.0],  # group B, negative
            ]
        )
        labels = torch.tensor([1, 0, 1, 0])
        result = compute_stop_group_listwise_loss(logits, labels, _ids(5, 5, 9, 9))
        self.assertEqual(result["num_groups"], 2)
        self.assertEqual(result["top1_correct"], 2)
        self.assertLess(result["loss"].item(), 0.5)

    def test_gradient_flows_only_through_intra_group_logits(self):
        # Only group 0 has >=2 members; the stray sample in group 1 gets no gradient.
        logits = torch.tensor([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], requires_grad=True)
        labels = torch.tensor([1, 0, 0])
        result = compute_stop_group_listwise_loss(logits, labels, _ids(0, 0, 1))
        result["loss"].backward()
        grad = logits.grad
        self.assertIsNotNone(grad)
        self.assertGreater(grad[0].abs().sum().item(), 0.0)
        self.assertGreater(grad[1].abs().sum().item(), 0.0)
        self.assertEqual(grad[2].abs().sum().item(), 0.0)

    def test_negative_ids_are_ungrouped(self):
        # Negative ids mean "no group"; they do not pair with each other.
        logits = torch.tensor([[-2.0, 2.0], [2.0, -2.0]])
        labels = torch.tensor([1, 0])
        result = compute_stop_group_listwise_loss(logits, labels, _ids(-1, -1))
        self.assertEqual(result["num_groups"], 0)

    def test_numpy_ids_equal_tensor_ids(self):
        logits = torch.tensor([[-1.0, 1.0], [1.0, -1.0], [0.5, 0.0]])
        labels = torch.tensor([1, 0, 0])
        a = compute_stop_group_listwise_loss(logits, labels, np.array([3, 3, 3], dtype=np.int32))
        b = compute_stop_group_listwise_loss(logits, labels, _ids(3, 3, 3))
        self.assertEqual(a["num_groups"], b["num_groups"])
        self.assertAlmostEqual(a["loss"].item(), b["loss"].item(), places=6)

    def test_multiple_positives_in_group(self):
        # Two positives + one negative in a group. Loss should be finite.
        logits = torch.tensor([[-1.0, 1.0], [-1.0, 1.0], [1.0, -1.0]])
        labels = torch.tensor([1, 1, 0])
        result = compute_stop_group_listwise_loss(logits, labels, _ids(0, 0, 0))
        self.assertEqual(result["num_groups"], 1)
        # With both positives tied at top-1 vs negative, loss should be moderate.
        self.assertGreater(result["loss"].item(), 0.0)
        self.assertLess(result["loss"].item(), 2.0)


def _loop_reference(logits, labels, stop_group_ids):
    """Per-group reference implementation (one index_select + log_softmax per group): the numerical reference
    for the vectorized loss."""
    from collections import defaultdict

    device = logits.device
    zero = torch.zeros((), device=device, dtype=torch.float32)
    labels_cpu = labels.detach().cpu().tolist()
    groups = defaultdict(list)
    for i, gid in enumerate(stop_group_ids):
        if gid >= 0:
            groups[gid].append(i)
    qualifying = []
    for idx_list in groups.values():
        if len(idx_list) < 2:
            continue
        pos = [i for i, gi in enumerate(idx_list) if labels_cpu[gi] == 1]
        if pos:
            qualifying.append((idx_list, pos))
    if not qualifying:
        return {"loss": zero, "num_groups": 0, "top1_correct": 0}
    log_odds = (logits[:, 1] - logits[:, 0]).float()
    losses, top1 = [], []
    for idx_list, pos_local in qualifying:
        sc = log_odds.index_select(0, torch.as_tensor(idx_list))
        pt = torch.as_tensor(pos_local)
        lp = torch.log_softmax(sc, dim=0)
        losses.append(-lp.index_select(0, pt).mean())
        top1.append((pt == torch.argmax(sc)).any())
    return {
        "loss": torch.stack(losses).mean(),
        "num_groups": len(qualifying),
        "top1_correct": int(torch.stack(top1).sum()),
    }


class TestVectorizedEqualsLoop(unittest.TestCase):
    """The vectorized segment loss equals the per-group loop (value, gradient, diagnostics)."""

    def _compare(self, B, n_groups, seed, ties=False):
        rng = np.random.default_rng(seed)
        gid = rng.integers(0, n_groups, B)
        gid[rng.random(B) < 0.15] = -1  # ungrouped rows
        labels = torch.as_tensor((rng.random(B) < 0.3).astype(np.int64))
        raw = rng.standard_normal((B, 2))
        if ties:
            raw = np.round(raw, 1)
        for ids in (gid, torch.as_tensor(gid)):
            a = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
            b = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
            new = compute_stop_group_listwise_loss(a, labels, ids)
            ref = _loop_reference(b, labels, gid.tolist())
            self.assertEqual(new["num_groups"], ref["num_groups"])
            self.assertEqual(new["top1_correct"], ref["top1_correct"])
            if ref["num_groups"] == 0:
                self.assertEqual(float(new["loss"]), 0.0)
                continue
            torch.testing.assert_close(new["loss"], ref["loss"], rtol=1e-6, atol=1e-6)
            new["loss"].backward()
            ref["loss"].backward()
            torch.testing.assert_close(a.grad, b.grad, rtol=1e-5, atol=1e-7)

    def test_random_groups(self):
        for seed in range(6):
            with self.subTest(seed=seed):
                self._compare(B=300, n_groups=60, seed=seed)

    def test_singletons_and_ties(self):
        self._compare(B=50, n_groups=200, seed=11, ties=True)
        self._compare(B=50, n_groups=200, seed=12, ties=True)
        self._compare(B=200, n_groups=10, seed=13, ties=True)


if __name__ == "__main__":
    unittest.main()
