"""The shared checkpoint loader: every inference / benchmark loader goes through ``load_model``
(``from_checkpoint``, strict load of ``config.model.params`` + ``model_state_dict``)."""

import glob
import os
import tempfile
import unittest

import torch

from gene_finder.inference.checkpoint_loader import load_checkpoint, load_model, model_params
from gene_finder.model import GeneModel

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_KW = dict(
    towers=("up", "start"),
    head_type="concat",
    single_pass=True,
    embedding_dim=16,
    tower_dim=16,
    classifier_hidden_dim=32,
    pool_heads=4,
    n_features=4,
    non_coding_dilations=(1, 2),
)


def _save(path, model, params):
    torch.save(
        {"config": {"model": {"name": "GeneModel", "params": params}}, "model_state_dict": model.state_dict()}, path
    )


class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        torch.manual_seed(0)

    def tearDown(self):
        self.tmp.cleanup()

    def test_current_checkpoint_roundtrip_and_params(self):
        model = GeneModel(**_KW).eval()
        path = os.path.join(self.tmp.name, "cur.pt")
        _save(path, model, dict(_KW, encoder_norm="none"))
        ck = load_checkpoint(path)
        self.assertEqual(model_params(ck)["tower_dim"], 16)
        m = load_model(path, device="cpu", ckpt=ck)
        x = {k: v for k, v in model.state_dict().items()}
        for k, v in m.state_dict().items():
            self.assertTrue(torch.equal(v, x[k]), k)

    def test_checkpoint_is_read_once(self):
        from unittest.mock import patch

        model = GeneModel(**_KW).eval()
        path = os.path.join(self.tmp.name, "once.pt")
        _save(path, model, dict(_KW, encoder_norm="none"))
        real_load = torch.load
        with patch("torch.load", side_effect=real_load) as tl:
            load_model(path, device="cpu")
        self.assertEqual(tl.call_count, 1)

    def test_model_params_empty_without_config(self):
        self.assertEqual(model_params({}), {})

    def test_genome_eval_loads_through_it(self):
        from gene_finder.evaluation import genome_eval

        self.assertIs(genome_eval.load_model, load_model)  # benchmark-genome loads through it

        model = GeneModel(**_KW, encoder_norm="layernorm").eval()
        path = os.path.join(self.tmp.name, "ln.pt")
        _save(path, model, dict(_KW, encoder_norm="layernorm"))
        self.assertEqual(load_model(path, device="cpu").encoder_norm, "layernorm")


@unittest.skipUnless(
    glob.glob(os.path.join(_REPO, "models", "genemodel", "*.pt")), "no models/genemodel/*.pt checkpoints"
)
class ModelZooLoadsTests(unittest.TestCase):
    def test_every_genemodel_checkpoint_loads(self):
        paths = sorted(glob.glob(os.path.join(_REPO, "models", "genemodel", "*.pt")))
        failed = []
        for p in paths:
            try:
                load_model(p, device="cpu")
            except Exception as e:  # noqa: BLE001
                failed.append(f"{os.path.basename(p)}: {type(e).__name__}: {str(e)[:120]}")
        self.assertEqual(failed, [])


if __name__ == "__main__":
    unittest.main()
