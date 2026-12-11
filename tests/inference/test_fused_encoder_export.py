"""Fused narrow encoder export (export_single_pass.write_fused_encoder): the weights file reproduces the masked
encoder the C++ kernel replaces. A NumPy forward that reads ONLY the file (the C++ kernel's layout and semantics)
must match MaskedFoldedContigEncoder on packed windows with sentinel gaps."""

import os
import struct
import tempfile
import unittest

import numpy as np
import torch

from gene_finder.inference.export import export_single_pass as esp
from gene_finder.model import GeneModel


def _model(tower_dim=4, dilations=(1, 4, 16)):
    torch.manual_seed(0)
    m = GeneModel(
        towers=("up", "start"),
        single_pass=True,
        embedding_dim=8,
        tower_dim=tower_dim,
        n_features=4,
        non_coding_dilations=dilations,
        non_coding_kernel=7,
        encoder_norm="none",
        coding_norm="none",
        activation="relu",
        pool_heads=4,
    ).eval()
    return m


def _forward_from_file(path, tok):
    """The C++ kernel's computation (float64) from the weights file alone."""
    with open(path, "rb") as f:
        raw = f.read()
    assert raw[:4] == b"DGFE"
    version, C, K, nblk, _ = struct.unpack("<5i", raw[4:24])
    dil = struct.unpack("<3i", raw[24:36])
    assert (version, K, nblk, dil) == (1, 7, 3, (1, 4, 16))
    w = np.frombuffer(raw[36:], dtype="<f4").astype(np.float64)
    W0 = w[: 8 * K * C].reshape(8, K, C)
    P0 = w[8 * K * C : 8 * K * C + 8 * C].reshape(8, C)
    o = 8 * K * C + 8 * C
    W1 = w[o : o + K * C * C].reshape(K, C, C)
    W2 = w[o + K * C * C :].reshape(K, C, C)
    L = len(tok)
    live = (tok != esp.MASK_SENTINEL)[:, None]
    h0 = np.zeros((L, C))
    for k in range(K):
        idx = np.arange(L) + (k - 3) * dil[0]
        ok = (idx >= 0) & (idx < L)
        h0[ok] += W0[tok[idx[ok]], k]
    h0 = (np.maximum(h0, 0) + P0[tok]) * live

    def block(h, W, d):
        y = np.zeros_like(h)
        for k in range(K):
            idx = np.arange(L) + (k - 3) * d
            ok = (idx >= 0) & (idx < L)
            y[ok] += h[idx[ok]] @ W[k]
        return np.maximum(y, 0) + h

    h1 = block(h0, W1, dil[1]) * live
    return block(h1, W2, dil[2])


class TestFusedEncoderExport(unittest.TestCase):
    def test_supported_geometry(self):
        self.assertTrue(esp.fused_encoder_supported(_model(4)))
        self.assertTrue(esp.fused_encoder_supported(_model(8)))
        self.assertFalse(esp.fused_encoder_supported(_model(16)))  # slower than TensorRT: not written
        self.assertFalse(esp.fused_encoder_supported(_model(4, dilations=(1, 2))))
        with tempfile.TemporaryDirectory() as d, self.assertRaises(ValueError):
            esp.write_fused_encoder(_model(16), os.path.join(d, "x.bin"))

    def test_file_reproduces_the_masked_encoder(self):
        for C in (4, 8):
            m = _model(C)
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "m.encoder_fused.bin")
                meta = esp.write_fused_encoder(m, path)["encoder_fused"]
                self.assertEqual(
                    meta, {"weights": "m.encoder_fused.bin", "channels": C, "sentinel": esp.MASK_SENTINEL, "gap": 48}
                )
                rng = np.random.default_rng(C)
                parts = [np.full(48, esp.MASK_SENTINEL)]
                for n in (1, 2, 7, 90, 700):
                    x = rng.integers(1, 6, size=n)
                    x[n // 2] = 0  # a pad token inside a window
                    parts += [x, np.full(48, esp.MASK_SENTINEL)]
                tok = np.concatenate(parts).astype(np.int64)
                got = _forward_from_file(path, tok)
                with torch.no_grad():
                    want = esp.MaskedFoldedContigEncoder(m, hwc8=False).double()(torch.from_numpy(tok)[None])
                want = want.numpy()[0]
                live = tok != esp.MASK_SENTINEL
                self.assertLess(np.abs(got[live] - want[live]).max(), 1e-5, f"C={C}")


def _head_model(**kw):
    torch.manual_seed(1)
    return GeneModel(
        towers=("up", "start"),
        single_pass=True,
        embedding_dim=8,
        tower_dim=kw.get("tower_dim", 4),
        n_features=4,
        non_coding_dilations=(1, 4, 16),
        non_coding_kernel=7,
        encoder_norm="none",
        coding_norm="none",
        activation="relu",
        pool_heads=4,
        classifier_hidden_dim=96,
        orf_head_bp=kw.get("orf_head_bp", 8),
        head_type="concat",
        coding_layers=1,
        use_se=kw.get("use_se", False),
    ).eval()


def _head_from_file(path, up, xs, fv):
    """The C++ head kernel's computation (float64) from the weights file alone."""
    with open(path, "rb") as f:
        raw = f.read()
    assert raw[:4] == b"DGFH"
    _, C, H, hb, S, nf, F, Z, D1, D2, _ = struct.unpack("<11i", raw[4:48])
    w = np.frombuffer(raw[48:], dtype="<f4").astype(np.float64)
    shapes = [
        (C, H * C),
        (C,),
        (8, 3, C),
        (S, C),
        (H, C),
        (H,),
        (C, H * C),
        (C,),
        (F, nf),
        (F,),
        (Z,),
        (Z,),
        (D1, Z),
        (D1,),
        (D2, D1),
        (D2,),
        (2, D2),
        (2,),
    ]
    blk, o = [], 0
    for s in shapes:
        n = int(np.prod(s))
        blk.append(w[o : o + n].reshape(s))
        o += n
    assert o == len(w)
    HU_W, HU_B, SW, POS, AT_W, AT_B, HS_W, HS_B, FP_W, FP_B, LN_G, LN_B, W1, B1, W2, B2, W3, B3 = blk
    B = len(up)
    tok = np.zeros((B, 3 * S), dtype=np.int64)
    tok[:, :hb] = xs
    fs = sum(SW[tok[:, t::3], t] for t in range(3))  # [B, S, C]
    fs = np.maximum(fs, 0) + POS
    mask = xs[:, ::3][:, :S] != 0
    a = np.where(mask[:, :, None], fs @ AT_W.T + AT_B, -np.inf)
    with np.errstate(invalid="ignore"):
        e = np.exp(a - a.max(axis=1, keepdims=True))
        att = np.nan_to_num(e / e.sum(axis=1, keepdims=True), nan=0.0)
    ps = np.einsum("bsc,bsh->bhc", fs, att).reshape(B, H * C) @ HS_W.T + HS_B
    z = np.concatenate([up @ HU_W.T + HU_B, ps, np.maximum(fv @ FP_W.T + FP_B, 0)], axis=1)
    z = (z - z.mean(1, keepdims=True)) / np.sqrt(z.var(1, keepdims=True) + 1e-5) * LN_G + LN_B
    h = np.maximum(np.maximum(z @ W1.T + B1, 0) @ W2.T + B2, 0)
    return h @ W3.T + B3


class TestFusedHeadExport(unittest.TestCase):
    def test_supported_geometry(self):
        self.assertTrue(esp.fused_head_supported(_head_model()))
        self.assertFalse(esp.fused_head_supported(_model(4)))  # orf_head_bp 60: not a fused head geometry
        self.assertFalse(esp.fused_head_supported(_head_model(use_se=True)))  # SE in the start block

    def test_file_reproduces_the_fusion_graph(self):
        m = _head_model()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.head_fused.bin")
            self.assertEqual(esp.write_fused_head(m, path), {"head_fused": {"weights": "m.head_fused.bin"}})
            rng = np.random.default_rng(0)
            up = rng.normal(0, 0.5, size=(256, 16))
            xs = rng.integers(1, 6, size=(256, 8))
            xs[:32, :4] = 0  # left padding at a contig edge
            xs[32:36] = 0  # fully padded
            fv = rng.uniform(0, 1, size=(256, 4))
            got = _head_from_file(path, up, xs, fv)
            with torch.no_grad():
                want = esp.SinglePassFusionFusedUp(m.double())(
                    torch.from_numpy(up), torch.from_numpy(xs), torch.from_numpy(fv)
                ).numpy()
            self.assertLess(np.abs(got - want).max(), 1e-5)


def _wide_head_from_file(path, up, xs, fv):
    """The C++ wide head's computation (float64; start_preproj not rounded to fp16) from the DGFW file alone."""
    with open(path, "rb") as f:
        raw = f.read()
    assert raw[:4] == b"DGFW"
    _, C, H, hb, S, nf, F, Z, D1, D2, _ = struct.unpack("<11i", raw[4:48])
    shapes32 = [(512, C), (S, C), (512, H), (S, H), (C,), (C,), (F, nf), (F,), (Z,), (Z,), (Z, D1), (D1,)]
    shapes32 += [(D1, D2), (D2,), (D2, 2), (2,)]
    n32 = sum(int(np.prod(s)) for s in shapes32)
    w32 = np.frombuffer(raw[48 : 48 + 4 * n32], dtype="<f4").astype(np.float64)
    w16 = np.frombuffer(raw[48 + 4 * n32 :], dtype="<f2").astype(np.float64)
    assert len(w16) == 2 * C * H * C
    blk, o = [], 0
    for s in shapes32:
        n = int(np.prod(s))
        blk.append(w32[o : o + n].reshape(s))
        o += n
    R, POS, T1, T2, HU_B, HS_B, FP_W, FP_B, LN_G, LN_B, W1T, B1, W2T, B2, W3T, B3 = blk
    HU_W, HS_W = w16[: C * H * C].reshape(C, H * C), w16[C * H * C :].reshape(C, H * C)
    B = len(up)
    tok = np.zeros((B, 3 * S), dtype=np.int64)
    tok[:, :hb] = xs
    tri = tok[:, 0::3] * 64 + tok[:, 1::3] * 8 + tok[:, 2::3]
    a = np.where((tok[:, 0::3] != 0)[:, :, None], T1[tri] + T2, -np.inf)
    with np.errstate(invalid="ignore"):
        e = np.exp(a - a.max(axis=1, keepdims=True))
        att = np.nan_to_num(e / e.sum(axis=1, keepdims=True), nan=0.0)
    sp = np.einsum("bsh,bsc->bhc", att, R[tri] + POS).reshape(B, H * C)
    z = np.concatenate([up @ HU_W.T + HU_B, sp @ HS_W.T + HS_B, np.maximum(fv @ FP_W.T + FP_B, 0)], axis=1)
    z = (z - z.mean(1, keepdims=True)) / np.sqrt(z.var(1, keepdims=True) + 1e-5) * LN_G + LN_B
    h = np.maximum(np.maximum(z @ W1T + B1, 0) @ W2T + B2, 0)
    return h @ W3T + B3


class TestFusedHeadWideExport(unittest.TestCase):
    def test_supported_geometry(self):
        self.assertTrue(esp.fused_head_supported(_head_model(tower_dim=32, orf_head_bp=30)))
        self.assertFalse(esp.fused_head_supported(_head_model(tower_dim=40, orf_head_bp=30)))  # no wide kernel
        self.assertFalse(esp.fused_head_supported(_head_model(tower_dim=32, orf_head_bp=99)))  # > 32 codons

    def test_file_reproduces_the_fusion_graph(self):
        m = _head_model(tower_dim=32, orf_head_bp=30)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.head_fused.bin")
            self.assertEqual(esp.write_fused_head(m, path), {"head_fused": {"weights": "m.head_fused.bin"}})
            rng = np.random.default_rng(0)
            up = rng.normal(0, 0.5, size=(256, 4 * 32))
            xs = rng.integers(1, 6, size=(256, 30))
            xs[:32, :15] = 0  # left padding at a contig edge
            xs[32:36] = 0  # fully padded
            fv = rng.uniform(0, 1, size=(256, 4))
            got = _wide_head_from_file(path, up, xs, fv)
            with torch.no_grad():
                want = esp.SinglePassFusionFusedUp(m.double())(
                    torch.from_numpy(up), torch.from_numpy(xs), torch.from_numpy(fv)
                ).numpy()
        # head_proj weights are stored fp16 (the tensor-core operands); everything else is fp32
        self.assertLess(np.abs(got - want).max(), 2e-3)


if __name__ == "__main__":
    unittest.main()
