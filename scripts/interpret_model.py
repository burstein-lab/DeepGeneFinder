#!/usr/bin/env python3
"""Interpretability report for a single-pass GeneModel: visualize the learned weights and compare them with
known prokaryotic biology, then probe them on real candidate windows (when a cache is given).

A development script, not a ``gene-finder`` command: its informative half reads the training candidate cache,
which a user who installed the package to annotate a genome has no reason to build, and what it says about the
weights is an inspection, not a measurement - ``gene-finder explain`` answers "what did the model use here?" by
replacing part of the input and re-scoring. Needs ``matplotlib`` (``pip install matplotlib``), which the package
itself does not.

Produces one HTML report (figures embedded as PNG) with:
  Weight-level      1. nucleotide embedding   2. start-tower codon detectors
                    3. codon salience         4. positional encodings   5. codon-GC feature weights
  Data-driven       6. attention on real ORF windows (true vs decoy)
                    7. upstream base composition (Shine-Dalgarno purine signal)
                    8. base-enrichment motif heatmap
                    9. sequence logo of the upstream region (information content)
                   10. linear probe: how well does the boundary conv feature predict a purine-rich upstream?

Sections 6-10 need a halo-extended candidate cache (``--cache``, a ``build-halo-cache`` .npz with ``up`` and ``y``
arrays); without one (``--cache none``, or a missing file) only sections 1-5 are written.

Usage:
    python scripts/interpret_model.py -o report.html                     # the default model
    python scripts/interpret_model.py --model c032 --cache cache/sp_up90st60_det.npz -o report.html

Tokens (bioenc k=1): PAD=0 N=1 A=2 C=3 G=4 T=5.
"""

import argparse
import base64
import io
import itertools
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.transforms as mtransforms  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402

from gene_finder.codon_table.classifier import start_set_for, stop_set_for  # noqa: E402
from gene_finder.inference.checkpoint_loader import load_model  # noqa: E402
from gene_finder.utils import default_paths  # noqa: E402
from gene_finder.utils.runtime import torch_device  # noqa: E402

NT = {"A": 2, "C": 3, "G": 4, "T": 5}
NTS = ["A", "C", "G", "T"]
STARTS = frozenset(start_set_for(11))
STOPS = frozenset(stop_set_for(11))
BASE_COL = {"A": "#2ca02c", "C": "#1f77b4", "G": "#f39c12", "T": "#d62728"}
FIGS = []


def _savefig(fig, title, caption):
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=95, bbox_inches="tight")
    plt.close(fig)
    FIGS.append((title, caption, base64.b64encode(buf.getvalue()).decode()))


def _seq_logo(ax, freqs, xs):
    """Information-content sequence logo. freqs [L,4] (A,C,G,T); xs = x positions (bp labels)."""
    L = freqs.shape[0]
    for i in range(L):
        f = np.clip(freqs[i], 1e-9, 1)
        ic = 2.0 + float((f * np.log2(f)).sum())  # bits, 0..2
        y = 0.0
        for j in np.argsort(freqs[i]):  # stack smallest first
            h = freqs[i, j] * max(ic, 0)
            if h < 0.01:
                continue
            b = NTS[j]
            tp = TextPath((0, 0), b, size=1)
            bb = tp.get_extents()
            tr = (
                mtransforms.Affine2D()
                .translate(-bb.x0, -bb.y0)
                .scale(0.9 / bb.width, h / bb.height)
                .translate(xs[i] - 0.45, y)
                + ax.transData
            )
            ax.add_patch(PathPatch(tp, transform=tr, color=BASE_COL[b], lw=0))
            y += h
    ax.set_xlim(xs[0] - 0.6, xs[-1] + 0.6)
    ax.set_ylim(0, 2)
    ax.set_ylabel("bits")


# ====================== weight-level analyses ======================
def weight_analyses(m):
    sd = {n: p.detach().cpu().numpy() for n, p in m.named_parameters()}
    emb = sd["embed.weight"]

    sub = emb[[2, 3, 4, 5, 1]]
    lab = ["A", "C", "G", "T", "N"]
    n = sub / (np.linalg.norm(sub, axis=1, keepdims=True) + 1e-9)
    cos = n @ n.T
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    im = ax.imshow(cos, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(5))
    ax.set_xticklabels(lab)
    ax.set_yticks(range(5))
    ax.set_yticklabels(lab)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{cos[i,j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, fraction=0.046)
    ax.set_title("Nucleotide embedding cosine similarity")
    _savefig(
        fig,
        "1. Nucleotide embedding",
        f"Pairwise cosine similarity of the learned base embeddings (&minus;0.33 = four evenly spread "
        f"directions); complementary pairs: A&harr;T={cos[0,3]:.2f}, C&harr;G={cos[1,2]:.2f}.",
    )

    W = sd["encoders.start.net.0.conv.weight"]  # [tower_dim, embed_dim, 3]
    n_filt = W.shape[0]
    codons = ["".join(c) for c in itertools.product(NTS, repeat=3)]
    R = np.zeros((n_filt, len(codons)))
    for ci, cod in enumerate(codons):
        e = np.stack([emb[NT[b]] for b in cod])
        R[:, ci] = np.einsum("fcp,pc->f", W, e)
    pref = [codons[i] for i in R.argmax(1)]
    n_start = sum(c in STARTS for c in pref)
    from collections import Counter

    top = Counter(pref).most_common(12)
    fig, ax = plt.subplots(figsize=(7, 3.1))
    ax.bar(
        [c for c, _ in top],
        [v for _, v in top],
        color=["#c0392b" if c in STARTS else "#2980b9" if c in STOPS else "#7f8c8d" for c, _ in top],
    )
    ax.set_ylabel("# filters")
    ax.tick_params(axis="x", rotation=45)
    ax.set_title(f"Codons preferred by the {n_filt} start-tower filters")
    _savefig(
        fig,
        "2. Start-tower filters as codon detectors",
        f"Each first-layer start-tower filter's strongest-responding codon. Start codons (red) are the top codon "
        f"of {n_start}/{n_filt} filters (chance: {n_filt * len(STARTS) / 64:.1f}).",
    )

    mag = np.abs(R).mean(0)
    order = np.argsort(-mag)
    fig, ax = plt.subplots(figsize=(9, 2.8))
    ax.bar(
        range(64),
        mag[order],
        color=["#c0392b" if codons[i] in STARTS else "#2980b9" if codons[i] in STOPS else "#bdc3c7" for i in order],
    )
    ax.set_xticks(range(64))
    ax.set_xticklabels([codons[i] for i in order], rotation=90, fontsize=6)
    ax.set_ylabel("mean |response|")
    ax.set_title("Codon salience (red=start, blue=stop)")
    _savefig(fig, "3. Codon salience", "Mean absolute filter response per codon.")

    pu = sd["pos.up.pos_embed"][0]
    ps = sd["pos.start.pos_embed"][0]
    d_up = np.arange(pu.shape[0]) - pu.shape[0]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.1))
    axes[0].plot(d_up, np.linalg.norm(pu, axis=1), color="#16a085")
    axes[0].axvspan(-14, -6, color="orange", alpha=0.2)
    axes[0].set_title("Upstream pos-enc norm")
    axes[0].set_xlabel("bp rel. start")
    axes[1].plot(np.arange(ps.shape[0]) * 3, np.linalg.norm(ps, axis=1), color="#8e44ad", marker="o", ms=3)
    axes[1].set_title("Start pos-enc norm")
    axes[1].set_xlabel("bp downstream")
    _savefig(fig, "4. Positional encodings", "Per-position magnitude; peaks = positions treated as informative.")

    fw = sd["feature_proj.0.weight"]
    fn = np.linalg.norm(fw, axis=0)
    fig, ax = plt.subplots(figsize=(4.5, 3))
    ax.bar(["GC1", "GC2", "GC3", "log-len"], fn, color="#7f8c8d")
    ax.set_ylabel("\N{DOUBLE VERTICAL LINE}weight\N{DOUBLE VERTICAL LINE}")
    ax.set_title("Codon-GC feature usage")
    _savefig(
        fig,
        "5. Codon-GC feature weights",
        f"Input-weight norms: GC1={fn[0]:.2f} GC2={fn[1]:.2f} GC3={fn[2]:.2f} loglen={fn[3]:.2f}. Weight norms "
        f"are only a rough proxy for importance; ablation is the more reliable measure.",
    )


# ====================== data-driven analyses ======================
@torch.no_grad()
def _collect(m, up_rows, dev, halo, up):
    """For a set of cache rows: mean attention profile [up], per-position token counts [up,6],
    boundary conv feature [n,C], raw boundary embedding [n,E]."""
    aw = m.pools["up"].attention.weight
    ab = m.pools["up"].attention.bias
    prof = np.zeros(up)
    tok = np.zeros((up, 6))
    feats, rawe = [], []
    for s in range(0, len(up_rows), 4096):
        x = torch.from_numpy(np.ascontiguousarray(up_rows[s : s + 4096])).long().to(dev)
        e = m.embed(x)
        feat = m.encoders["up"](e)[:, halo : halo + up]
        mask = x[:, halo : halo + up] != 0
        a = (m.pos["up"](feat) @ aw.t() + ab).masked_fill(~mask.unsqueeze(-1), float("-inf"))
        a = torch.nan_to_num(torch.softmax(a, 1), nan=0.0).mean(-1)
        prof += a.sum(0).float().cpu().numpy()
        xv = x[:, halo : halo + up].cpu().numpy()
        for t in range(6):
            tok[:, t] += (xv == t).sum(0)
        feats.append(feat[:, -1].float().cpu().numpy())  # boundary conv feature (pos -1)
        rawe.append(e[:, halo + up - 1].float().cpu().numpy())  # raw embedding of the boundary base
    return prof / len(up_rows), tok, np.concatenate(feats), np.concatenate(rawe)


def data_analyses(m, cache, dev, n_samples):
    halo = m.halo
    up = m.upstream_bp
    d = np.load(cache, mmap_mode="r")
    up_all, y_all = d["up"], d["y"]
    rng = np.random.default_rng(0)
    idx = rng.choice(len(y_all), size=min(10 * n_samples, len(y_all)), replace=False)
    yb = y_all[idx]
    pos = idx[yb == 1][:n_samples]
    neg = idx[yb == 0][:n_samples]
    ap, tp, fpos, rpos = _collect(m, up_all[pos], dev, halo, up)
    an, tn, _, _ = _collect(m, up_all[neg], dev, halo, up)
    dpos = np.arange(up) - up

    # 6. attention (real)
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(dpos, ap, "#c0392b", label="true genes")
    ax.plot(dpos, an, "#7f8c8d", label="decoys")
    ax.axvspan(-14, -6, color="orange", alpha=0.2, label="Shine-Dalgarno zone")
    ax.set_xlabel("bp rel. start")
    ax.set_ylabel("mean attention")
    ax.legend(fontsize=8)
    peak = int(dpos[np.argmax(ap)])
    _savefig(
        fig,
        "6. Attention on real windows (true vs decoy)",
        f"Mean upstream attention over real windows; the true-gene profile peaks at {peak} bp relative to the "
        f"start (shaded: the Shine-Dalgarno zone, &minus;14..&minus;6 bp).",
    )

    # 7. purine composition
    def purine(tc):
        tot = tc[:, 2:6].sum(1) + 1e-9
        return (tc[:, 2] + tc[:, 4]) / tot

    fig, ax = plt.subplots(figsize=(9, 3))
    ax.plot(dpos, purine(tp), "#c0392b", label="true genes")
    ax.plot(dpos, purine(tn), "#7f8c8d", label="decoys")
    ax.axhline(0.5, color="k", lw=0.6, ls=":")
    ax.axvspan(-14, -6, color="orange", alpha=0.2)
    ax.set_xlabel("bp rel. start")
    ax.set_ylabel("purine (A+G) fraction")
    ax.legend(fontsize=8)
    p10 = purine(tp)[up - 10]
    n10 = purine(tn)[up - 10]
    _savefig(
        fig,
        "7. Upstream base composition (Shine-Dalgarno)",
        f"The SD motif (AGGAGG) is purine-rich. Purine fraction at &minus;10 bp: {p10:.0%} for true genes vs "
        f"{n10:.0%} for decoys (raw sequence, not the model).",
    )

    # 8. enrichment heatmap
    W = 24
    sl = slice(up - W, up)

    def fr(tc):
        s = tc[sl][:, 2:6]
        return s / (s.sum(1, keepdims=True) + 1e-9)

    enr = np.log2((fr(tp) + 1e-3) / (fr(tn) + 1e-3)).T
    fig, ax = plt.subplots(figsize=(9, 2.5))
    im = ax.imshow(enr, aspect="auto", cmap="RdBu_r", vmin=-0.6, vmax=0.6, extent=[-W, 0, 3.5, -0.5])
    ax.set_yticks(range(4))
    ax.set_yticklabels(NTS)
    ax.set_xlabel("bp rel. start")
    fig.colorbar(im, fraction=0.05, label="log2(true/decoy)")
    _savefig(
        fig,
        "8. Base-enrichment motif (true vs decoy)",
        "log2 base frequency ratio, true genes vs decoys, over the 24 bp upstream of the start; purine (A/G) "
        "enrichment ~6-12 bp upstream is where the Shine-Dalgarno motif sits.",
    )

    # 9. sequence logo of the upstream region (true genes)
    W2 = 20
    sl2 = slice(up - W2, up)
    s = tp[sl2][:, 2:6]
    freqs = s / (s.sum(1, keepdims=True) + 1e-9)
    fig, ax = plt.subplots(figsize=(10, 2.6))
    _seq_logo(ax, freqs, list(range(-W2, 0)))
    ax.set_xlabel("bp relative to start codon")
    ax.set_title("Sequence logo: upstream of TRUE starts (information content)")
    _savefig(
        fig,
        "9. Sequence logo of the RBS region",
        "Information-content logo of the 20 bp before true start codons. Purine (A/G, green/orange) letters "
        "in the ~-6..-12 zone correspond to the Shine-Dalgarno motif.",
    )

    # 10. linear probe: does the boundary conv feature encode the upstream RBS?
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score

    # SD-present label from the sequence itself: purine-rich in the -14..-6 window
    xv_pos = up_all[pos]
    reg = xv_pos[:, halo + up - 14 : halo + up - 6]
    pur = ((reg == 2) | (reg == 4)).mean(1)
    label = (pur >= 0.7).astype(int)  # strong SD candidate
    if label.mean() < 0.05 or label.mean() > 0.95:
        label = (pur >= np.median(pur)).astype(int)

    def auc(X):
        Xs = (X - X.mean(0)) / (X.std(0) + 1e-6)
        return cross_val_score(LogisticRegression(max_iter=500, C=1.0), Xs, label, cv=4, scoring="roc_auc").mean()

    auc_conv = auc(fpos)  # boundary conv feature (rf 127 -> integrates upstream)
    auc_raw = auc(rpos)  # raw embedding of the single boundary base
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(
        ["boundary\nconv feature", "raw boundary\nbase (baseline)"], [auc_conv, auc_raw], color=["#c0392b", "#7f8c8d"]
    )
    ax.axhline(0.5, color="k", ls=":", lw=0.7)
    ax.set_ylabel("AUC (predict 'RBS upstream')")
    ax.set_ylim(0.4, 1.0)
    ax.set_title("Linear probe: is the upstream RBS encoded in the boundary feature?")
    _savefig(
        fig,
        "10. Linear probe &mdash; upstream signal in the boundary feature",
        f"Cross-validated AUC of a linear classifier predicting 'purine-rich &minus;14..&minus;6 window' (true "
        f"genes only) from the upstream encoder's feature at the boundary (&minus;1 bp): {auc_conv:.2f}; from the "
        f"raw embedding of the boundary base alone (baseline): {auc_raw:.2f}. A probe AUC shows the information "
        f"is linearly decodable, not that the model uses it.",
    )
    return dict(peak=peak, p10=p10, n10=n10, auc_conv=auc_conv, auc_raw=auc_raw)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Interpret a single-pass GeneModel's learned weights + mechanism.")
    which_model = ap.add_mutually_exclusive_group()  # as in predict
    which_model.add_argument(
        "--model",
        metavar="NAME",
        default=None,
        help=f"a shipped model by name: {default_paths.DEFAULT_MODEL} (the default) or a speed preset, "
        f"{', '.join(default_paths.PRESETS)} (also as {default_paths.DEFAULT_MODEL}_fast_<preset>)",
    )
    which_model.add_argument(
        "--ckpt",
        dest="checkpoint",
        default=default_paths.DEFAULT_CKPT,
        help="path to any GeneModel checkpoint (.pt); default: the bundled default model (lean_cl1_edge)",
    )
    ap.add_argument(
        "--cache",
        default="cache/sp_up90st60_det.npz",
        help="halo-extended upstream candidate cache (build-halo-cache .npz) for the data-driven sections 6-10, or "
        "'none'; a missing file skips them with a message",
    )
    ap.add_argument("-o", "--output", default="model_interpretation.html")
    ap.add_argument("--n-samples", type=int, default=20000, help="true/decoy windows per group")
    ap.add_argument("--device", default="cuda")
    return ap


def _display_path(path: str) -> str:
    """The checkpoint as shown in the report: relative to the repository when it lies inside it (the default does),
    so a shared report does not carry the absolute path of the machine it ran on."""
    p = os.path.abspath(path)
    root = str(default_paths.REPO_ROOT)
    return os.path.relpath(p, root) if p.startswith(root + os.sep) else os.path.basename(p)


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.model is not None:
        try:
            a.checkpoint = default_paths.model_ckpt(a.model)
        except (ValueError, FileNotFoundError) as e:
            raise SystemExit(f"Error: --model: {e}")
    if not os.path.isfile(a.checkpoint):
        raise SystemExit(f"Error: checkpoint not found: {a.checkpoint}")

    dev = torch_device(a.device)
    m = load_model(a.checkpoint, device=dev).eval()
    weight_analyses(m)
    stats = {}
    cache = a.cache
    if cache.lower() != "none" and not os.path.exists(cache):
        print(f"cache {cache} not found: skipping the data-driven sections (6-10); pass --cache to include them")
        cache = "none"
    if cache.lower() != "none":
        stats = data_analyses(m, cache, dev, a.n_samples)

    if stats:
        summary = (
            f", then probed on real windows of <code>{cache}</code>. Purine fraction at &minus;10 bp: "
            f"{stats['p10']:.0%} (true starts) vs {stats['n10']:.0%} (decoys); upstream attention peak: "
            f"{stats['peak']} bp; boundary-feature probe AUC {stats['auc_conv']:.2f} vs raw-base "
            f"{stats['auc_raw']:.2f}."
        )
    else:
        summary = " (weight-level sections only: no candidate cache)."
    secs = "".join(f'<h2>{t}</h2><p class="muted">{c}</p><img src="data:image/png;base64,{b}"><hr>' for t, c, b in FIGS)
    doc = f"""<!doctype html><html><head><meta charset="utf-8"><title>What the gene-finder learned</title>
<style>body{{font-family:-apple-system,Segoe UI,Roboto,Arial,sans-serif;max-width:920px;margin:2rem auto;padding:0 1rem;line-height:1.55;color:#222}}
h1{{border-bottom:2px solid #333;padding-bottom:.3rem}} img{{max-width:100%;border:1px solid #ddd;border-radius:6px}}
.muted{{color:#555;font-size:.92rem}} hr{{border:none;border-top:1px solid #eee;margin:1.3rem 0}} code{{background:#f4f4f4;padding:1px 4px}}</style></head><body>
<h1>What the gene-finder learned</h1>
<p>Interpretability of <code>{_display_path(a.checkpoint)}</code>: learned weights compared with prokaryotic biology{summary}</p>
{secs}
</body></html>"""
    os.makedirs(os.path.dirname(a.output) or ".", exist_ok=True)
    with open(a.output, "w") as f:
        f.write(doc)
    print(f"wrote {a.output}")
    for k, v in stats.items():
        print(f"  {k}={v:.3f}" if isinstance(v, float) else f"  {k}={v}")


if __name__ == "__main__":
    main()
