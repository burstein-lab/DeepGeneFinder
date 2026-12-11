"""Genome-adapted coding potential - the whole-ORF signal for the GBM re-ranker.

In-frame hexamer (dicodon) log-likelihood ratio, self-trained per genome (the GeneMark/Prodigal
discriminant). For each contig, two 4096-entry hexamer tables are built from the sequence alone (no
labels): a coding table from the contig's confident long ORFs (>= ``min_coding_len``, almost all real,
counted in frame) and a background table over all positions/frames. A candidate's score is the mean
log(f_coding/f_background) over its in-frame hexamers on the coding interior ``[start, stop-3)``. This is
the ORF-interior signal the boundary towers never see; the re-ranker weights it fully.

Self-contained (its own A/C/G/T 2-bit encoding) and deterministic, so train-time and inference-time
features match. torch-vectorized (GPU when available, CPU otherwise); no custom kernels / JIT. The C++
engine reimplements the same math for its own path.

CLI: python -m gene_finder.preprocess.coding_potential   (smoke run: scores a synthetic contig, prints the score
range; no reference check -- the tests are tests/preprocess/test_coding_potential.py)
"""

from __future__ import annotations

import numpy as np

from gene_finder.preprocess.fasta import revcomp
from gene_finder.utils.runtime import torch_device

try:
    import torch
except Exception:  # pragma: no cover - torch is a core dep
    torch = None

# A,C,G,T -> 0..3 (upper+lower); everything else -> -1. Self-contained (not gene_finder's k=1 vocab).
_B2I_NP = np.full(256, -1, np.int64)
for _i, _b in enumerate(b"ACGT"):
    _B2I_NP[_b] = _i
    _B2I_NP[_b + 32] = _i  # lowercase

VOCAB = 4096  # 4^6 hexamers
MIN_CODING_LEN = 900
# A reverse-strand ORF's coding interior is read on the reverse complement from its start codon at n - stop:
# [start, stop-3) exactly as on the forward strand, so a gene and its reverse complement score identically.
# Mirrored in gene_finder_cpp/src/coding_reranker_kernels.cu; a change requires retraining the GBMs.


def _codes(seq: str, device):
    a = np.frombuffer(seq.encode("ascii", "ignore"), dtype=np.uint8)
    c = torch.from_numpy(_B2I_NP[a])  # int64, -1 for non-ACGT
    return c.to(device) if device is not None else c


def _hexamer_track(codes):
    """Per-position 12-bit hexamer id for start p in [0, n-5); -1 if any base in [p, p+6) is non-ACGT."""
    n = int(codes.numel())
    if n < 6:
        return codes.new_empty(0)
    m = n - 5
    idx = torch.zeros(m, dtype=torch.int64, device=codes.device)
    ok = torch.ones(m, dtype=torch.bool, device=codes.device)
    for j in range(6):
        c = codes[j : j + m]
        ok &= c >= 0
        idx = (idx << 2) | torch.where(c >= 0, c, torch.zeros_like(c))
    idx[~ok] = -1
    return idx


def _ragged_inframe_positions(lo: np.ndarray, cnt: np.ndarray) -> np.ndarray:
    """Concatenate lo[i] + 3*arange(cnt[i]) over all i (CPU; only the few confident long ORFs)."""
    cnt = cnt.astype(np.int64)
    total = int(cnt.sum())
    if total == 0:
        return np.empty(0, np.int64)
    offs = np.repeat(np.cumsum(cnt) - cnt, cnt)
    return np.repeat(lo.astype(np.int64), cnt) + 3 * (np.arange(total) - offs)


def adaptive_logratio(seq: str, cands, device=None, min_coding_len: int = MIN_CODING_LEN):
    """Per-contig hexamer log-ratio table (device float32, (4096,)). ``cands`` = the contig's enumerated
    candidates [(start, stop, strand), ...] (array or list); only ORFs >= min_coding_len feed the coding
    table. Add-one smoothed. Returns a flat table of zeros (no signal) if too few long ORFs."""
    n = len(seq)
    Hf = _hexamer_track(_codes(seq, device))
    Hr = _hexamer_track(_codes(revcomp(seq), device))
    bg = torch.bincount(Hf[Hf >= 0], minlength=VOCAB).double() + torch.bincount(Hr[Hr >= 0], minlength=VOCAB).double()

    ca = np.asarray(cands, np.int64) if not isinstance(cands, np.ndarray) else cands.astype(np.int64, copy=False)
    cod = torch.zeros(VOCAB, dtype=torch.float64, device=bg.device)
    if ca.shape[0]:
        L = ca[:, 1] - ca[:, 0]
        keep = L >= min_coding_len
        ca, L = ca[keep], L[keep]
        if ca.shape[0]:
            cnt = (L - 9) // 3 + 1  # in-frame hexamer starts per ORF
            fm, rm = ca[:, 2] == 1, ca[:, 2] == -1
            for H, mask, lo0 in ((Hf, fm, ca[:, 0]), (Hr, rm, n - ca[:, 1])):
                if not mask.any():
                    continue
                pos = _ragged_inframe_positions(lo0[mask], cnt[mask])
                if pos.size == 0:
                    continue
                pg = torch.from_numpy(pos).to(H.device)
                pg = pg[(pg >= 0) & (pg < H.numel())]
                h = H[pg]
                h = h[h >= 0]
                if h.numel():
                    cod += torch.bincount(h, minlength=VOCAB).double()

    if float(cod.sum()) < 1000:  # tiny contig / few long ORFs -> flat table
        return torch.zeros(VOCAB, dtype=torch.float32, device=bg.device)
    fc = (cod + 1.0) / (cod.sum() + VOCAB)
    fb = (bg + 1.0) / (bg.sum() + VOCAB)
    return torch.log(fc / fb).float()


def _frame_flat(H, logratio):
    """Per-frame prefix (cumL, cumV) arrays (each with a leading 0), concatenated -> (flatL, flatV, offs, lens)."""
    good = H >= 0
    lrv = torch.where(
        good, logratio[H.clamp(min=0).long()].double(), torch.zeros((), dtype=torch.float64, device=H.device)
    )
    vok = good.double()
    Ls, Vs, offs, lens, o = [], [], [], [], 0
    z = torch.zeros(1, dtype=torch.float64, device=H.device)
    for r in (0, 1, 2):
        cL = torch.cat([z, torch.cumsum(lrv[r::3], 0)])
        cV = torch.cat([z, torch.cumsum(vok[r::3], 0)])
        Ls.append(cL)
        Vs.append(cV)
        offs.append(o)
        lens.append(int(cL.numel()))
        o += int(cL.numel())
    return torch.cat(Ls), torch.cat(Vs), offs, lens


def score_candidates(logratio, seq: str, cands, device=None) -> np.ndarray:
    """Mean in-frame hexamer log-ratio over each candidate's coding interior [start, stop-3), strand-
    oriented. Vectorized (per strand x frame). Returns a host float32 array aligned to ``cands``."""
    n = len(seq)
    Hf = _hexamer_track(_codes(seq, device))
    Hr = _hexamer_track(_codes(revcomp(seq), device))
    dev = Hf.device
    ff = _frame_flat(Hf, logratio.to(dev))
    rf = _frame_flat(Hr, logratio.to(dev))

    ca = np.asarray(cands, np.int64) if not isinstance(cands, np.ndarray) else cands.astype(np.int64, copy=False)
    N = ca.shape[0]
    out = torch.zeros(N, dtype=torch.float64, device=dev)
    if N == 0:
        return out.cpu().numpy().astype(np.float32)
    a = torch.from_numpy(ca[:, 0].copy()).to(dev)
    b = torch.from_numpy(ca[:, 1].copy()).to(dev)
    strand = torch.from_numpy(ca[:, 2].copy()).to(dev)
    lo = torch.where(strand == 1, a, n - b)
    hi = torch.where(strand == 1, b - 3, n - a - 3)
    r = torch.remainder(lo, 3)
    last = hi - 6
    ok = (lo >= 0) & (hi > lo) & (last >= lo)
    for s, flat in ((1, ff), (-1, rf)):
        cumL_all, cumV_all, offs, lens = flat
        for rr in (0, 1, 2):
            m = ok & (strand == s) & (r == rr)
            if not bool(m.any()):
                continue
            base, K1 = offs[rr], lens[rr]
            klo = torch.clamp((lo[m] - rr) // 3, max=K1 - 1) + base
            khi = torch.clamp((last[m] - rr) // 3 + 1, max=K1 - 1) + base
            cnt = cumV_all[khi] - cumV_all[klo]
            val = torch.where(
                cnt > 0,
                (cumL_all[khi] - cumL_all[klo]) / torch.where(cnt > 0, cnt, torch.ones_like(cnt)),
                torch.zeros_like(cnt),
            )
            out[m] = val
    return out.cpu().numpy().astype(np.float32)


def score_candidates_adaptive(
    seq: str,
    cands,
    table_cands=None,
    device=None,
    min_coding_len: int = MIN_CODING_LEN,
) -> np.ndarray:
    """Self-train the coding table on ``seq`` (from ``table_cands``, or ``cands`` if not given) and score
    ``cands``. Pass the pipeline's full enumeration as ``table_cands`` to reuse it for the table."""
    if device is None and torch is not None:
        device = torch_device()
    lr = adaptive_logratio(seq, table_cands if table_cands is not None else cands, device, min_coding_len)
    return score_candidates(lr, seq, cands, device)


if __name__ == "__main__":
    # smoke run on a synthetic contig (prints only; correctness is covered by tests/preprocess/test_coding_potential.py)
    import random

    rng = random.Random(0)
    seq = "".join(rng.choice("ACGT") for _ in range(60000))
    from gene_finder.preprocess.candidate_windows import genome_candidates

    cands, *_ = genome_candidates(seq, 90)
    ca = [(int(a), int(b), int(s)) for (a, b, s) in cands]
    dev = torch_device()
    got = score_candidates_adaptive(seq, np.array(ca, np.int64), device=dev)
    print(f"scored {len(ca):,} candidates; coding range [{got.min():.3f}, {got.max():.3f}] mean {got.mean():.3f}")
