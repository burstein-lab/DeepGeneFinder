"""Two-phase from-scratch trainer (the production recipe, `gene-finder train-two-phase`):

  Phase 1 (detection): FocalLoss(alpha=0.75, gamma=2.0), AdamW(lr=3e-4), cosine over
      ``--det-epochs``, EMA(0.999), batch 2048. Take the EMA weights forward.
  Phase 2 (listwise fine-tune): FocalLoss + ``--lam`` * stop-group listwise loss,
      AdamW(lr=1e-4), cosine over ``--lw-epochs``, EMA(0.999); early-stop (``--patience``) on
      held-out train-genome exact-match F1 (via gene_finder.evaluation.genome_eval), keeping
      the best epoch's EMA weights.

Reads candidate-cache ``.npz`` arrays as DATA (built once; relocatable). Reuses the shared
training pieces - GeneModel + FocalLoss + listwise loss + ModelEMA - and the shared
genome-level eval.

Optional contig-edge truncation augmentation (``--edge-p``, default 0 = off; single-pass up+start models only):
a fraction of training rows is cut as if the contig began just upstream of the start codon, exactly as
inference sees a real contig 5' edge (``gene_finder.training.augment.edge_truncation``). Train mode only - the
saved state_dict / model config are unchanged; ``edge_p`` is recorded under ``config.training``.

CLI:  python -m gene_finder train-two-phase --edge-p 0.15 -o outputs/my_model.pt
"""

from __future__ import annotations

import argparse
import logging
import os
import time

import numpy as np
import torch
import yaml

from gene_finder.cli_common import device_name, finish, output_file, removed_option
from gene_finder.data.build_halo_cache import DEFAULT_HEAD, DEFAULT_UP
from gene_finder.evaluation import genome_eval, protocol
from gene_finder.model import GeneModel
from gene_finder.training.common import ModelEMA, set_seed
from gene_finder.training.losses.focal_loss import FocalLoss
from gene_finder.training.losses.listwise import compute_stop_group_listwise_loss
from gene_finder.training.reporting.metrics import score_histogram_data
from gene_finder.utils.default_paths import EVAL_DIR, TUNE_DIR
from gene_finder.utils.runtime import torch_device

logger = logging.getLogger(__name__)

FOCAL_PARAMS = {"alpha": 0.75, "gamma": 2.0}  # the recipe's focal loss, both phases
# The merged table-11 + table-4/25 caches of the documented recipe (build-halo-cache -> merge-halo-cache --out-det /
# --out-group; wiki/Training.md)
FULL_CACHE = "cache/ft_up90st60_det.npz"
GROUP_CACHE = "cache/ft_up90st60_group.npz"


def group_batches(gid, approx_batch, rng):
    """Yield index arrays of whole stop-groups packed to ~approx_batch candidates
    (so each batch holds complete groups for the listwise loss). gid is sorted."""
    uniq, starts = np.unique(gid, return_index=True)
    bounds = list(starts) + [len(gid)]
    spans = [(bounds[i], bounds[i + 1]) for i in range(len(uniq))]
    rng.shuffle(spans)
    batch, cnt = [], 0
    for lo, hi in spans:
        batch.append(np.arange(lo, hi))
        cnt += hi - lo
        if cnt >= approx_batch:
            yield np.concatenate(batch)
            batch, cnt = [], 0
    if batch:
        yield np.concatenate(batch)


def _slice(up, st, fv, head_w, cols):
    # the caches store the halo-extended up window (up_w + 2*halo); _check_cache_halo checks its width
    up = np.ascontiguousarray(up)
    st = np.ascontiguousarray(st[:, :head_w])  # start head, downstream from the start codon
    fv = fv if cols is None else np.ascontiguousarray(fv[:, cols])
    return up, st, fv


def _check_cache_halo(d, path, up_cols, model):
    """Refuse a halo cache whose halo differs from the model's (build-halo-cache's halo comes from its own
    dilations; the model's from ``--non-coding-dilations``): checks the cache's stored ``halo`` key and the up-window
    width ``upstream_bp + 2*halo``."""
    halo, up_w = int(model.halo), int(model.upstream_bp)
    if "halo" not in getattr(d, "files", ()):
        raise ValueError(f"{path}: the cache records no halo; rebuild it with build-halo-cache / merge-halo-cache")
    if int(d["halo"]) != halo:
        raise ValueError(
            f"{path}: cache built with halo={int(d['halo'])} but the model's halo is {halo} "
            f"(--non-coding-dilations); rebuild the cache or match the dilations"
        )
    if up_cols != up_w + 2 * halo:
        raise ValueError(
            f"{path}: up windows are {up_cols} wide, the single-pass model needs --up {up_w} + 2*halo {halo} = "
            f"{up_w + 2 * halo}; the cache's halo or --up does not match the model"
        )


def _cache_device(arrays, dev, margin_gb=7.0):
    """Cache device: the GPU when the arrays fit in free VRAM minus ``margin_gb`` (kept for the model, optimizer
    and the activations of a default ``--batch-size`` 2048 step), else the CPU (cache in RAM, batches copied per step).
    Training is compute-bound, so the CPU fallback costs no speed; it only avoids an OOM."""
    if dev.type != "cuda":
        return torch.device("cpu")
    need = sum(int(a.nbytes) for a in arrays)
    free, _ = torch.cuda.mem_get_info()
    return dev if need < free - int(margin_gb * 1024**3) else torch.device("cpu")


def _model_params(
    up_w,
    head_w,
    n_features,
    tower_dim=128,
    coding_layers=1,
    non_coding_dilations=(1, 4, 16),
    classifier_hidden_dim=96,
    embedding_dim=64,
    use_se=False,
    pool_heads=8,
    encoder_norm="none",
    coding_norm="none",
    activation="relu",
):
    """Single source of truth for the GeneModel shape - used both to build the model
    and to record it in the checkpoint config (so export/inference reconstruct it)."""
    return dict(
        towers=("up", "start"),
        embedding_dim=embedding_dim,
        tower_dim=tower_dim,
        classifier_hidden_dim=classifier_hidden_dim,
        dropout=0.15,
        n_features=n_features,
        head_type="concat",
        single_pass=True,
        coding_layers=coding_layers,
        non_coding_dilations=tuple(non_coding_dilations),
        encoder_norm=encoder_norm,
        coding_norm=coding_norm,
        activation=activation,
        use_se=use_se,
        pool_heads=pool_heads,
        upstream_bp=up_w,
        orf_head_bp=head_w,
        prior_positive_rate=0.02,
    )


def build_model(up_w, head_w, n_features, dev, **shape):
    return GeneModel(**_model_params(up_w, head_w, n_features, **shape)).to(dev)


def _model_shape(args) -> dict:
    """The CLI's model-shape flags as :func:`_model_params` / :func:`build_model` keywords."""
    return dict(
        tower_dim=args.tower_dim,
        coding_layers=args.coding_layers,
        non_coding_dilations=args.non_coding_dilations,
        use_se=args.se,
        pool_heads=args.pool_heads,
        encoder_norm=args.encoder_norm,
        coding_norm=args.coding_norm,
        activation=args.activation,
    )


def _focal() -> FocalLoss:
    """The recipe's focal loss (both phases, and the held-out eval loss)."""
    return FocalLoss(**FOCAL_PARAMS, reduction="mean")


def _train_forward(m, args):
    """The callable the training loops use for the forward pass: ``m`` itself, or - with ``--edge-p > 0`` - an
    :class:`~gene_finder.training.augment.edge_truncation.EdgeTruncation` around it (train mode only; eval /
    saved weights unchanged). Refuses models for which the truncation would not match inference."""
    edge_p = float(getattr(args, "edge_p", 0.0) or 0.0)
    if edge_p <= 0:
        return m
    from gene_finder.training.augment.edge_truncation import EdgeTruncation

    aug = EdgeTruncation(m, edge_p, seed=getattr(args, "edge_seed", None))  # raises if not exact for m
    print(f"[edge-aug] installed: {aug.describe()}", flush=True)
    return aug


def _record_train_genomes(args, d, path):
    """Collect a cache's ``train_genomes`` (training FASTA basenames, recorded by ``build-halo-cache`` /
    ``merge-halo-cache``) into ``args.train_genomes`` for :func:`_val_micro`'s disjointness check."""
    if "train_genomes" not in getattr(d, "files", ()):
        raise ValueError(
            f"{path}: the cache records no train_genomes; rebuild it with build-halo-cache / merge-halo-cache"
        )
    names = {str(x) for x in d["train_genomes"]}
    prev = getattr(args, "train_genomes", None)
    args.train_genomes = names if prev is None else (prev | names)


@torch.inference_mode()
def _val_micro(model, dev, tune_dir, n, train_genomes):
    """Exact-match (P, R, F1) for model selection, on genomes the model never trained on.

    The held-out tail of ``tune_dir`` is split: thresholds tuned on the ``n`` genomes before the last ``n``,
    scored on the last ``n`` (the same tail ``_eval_curves`` uses). Needs >= 2n genomes, disjoint from
    ``train_genomes`` (the FASTA basenames the caches were built from).
    """
    files = protocol.genome_files(tune_dir)
    held = files[-2 * n :] if n > 0 else []
    if len(files) < 2 * n:
        raise ValueError(f"--val-genomes {n} needs {2 * n} held-out genomes in {tune_dir} ({len(files)} present)")
    overlap = sorted({os.path.basename(f) for f in held} & set(train_genomes))
    if overlap:
        raise ValueError(
            f"{len(overlap)} of the {2 * n} held-out model-selection genomes of {tune_dir} are training genomes "
            f"of the cache (e.g. {overlap[:3]}); model selection would run on training genomes"
        )
    res = genome_eval.evaluate(
        model, dev, eval_dir=None, tune_dir=None, eval_paths=files[-n:], tune_paths=files[-2 * n : -n]
    )
    return tuple(res["micro"])


_SCORE_HIST_BINS = 20


@torch.inference_mode()
def _eval_curves(model, dev, tune_dir, n):
    """Per-sample classifier probabilities + labels on the held-out tune genomes, converted to
    ``(curve_data, scalars)``: curve_data drives the ROC / PR / F1-threshold / score-histogram
    charts; scalars are the standard per-candidate metrics (roc_auc, pr_auc, f1/f05/f2_optimal,
    precision/recall/specificity/balanced_accuracy_optimal, optimal_threshold, confusion_matrix)
    plus the focal ``eval_loss``. Both empty when the eval set is degenerate (one class).

    A candidate is positive iff its ``(start, stop, strand)`` exactly matches a ground-truth
    gene - the same match rule the genome benchmark uses.
    """
    from gene_finder.training.reporting.metrics import compute_comprehensive_metrics

    pipeline = protocol.build_pipeline(model, dev)
    all_logits, labels = [], []
    for _gi, fa, gt_rec in protocol.iter_annotated_genomes(enumerate(protocol.genome_files(tune_dir)[-n:])):
        for _ci, rid, _seq, (logits, pos, strands) in protocol.iter_scored_contigs(
            pipeline, fa, scorer=protocol.contig_logits
        ):
            gt = gt_rec[rid]  # each contig's calls match only its own genes
            all_logits.append(logits.float().cpu())
            labels.extend(1 if (int(a), int(b), int(st)) in gt else 0 for (a, b), st in zip(pos, strands))
    if not all_logits or len(set(labels)) < 2:
        return {}, {}
    logit_cat = torch.cat(all_logits)
    yt = torch.tensor(labels, dtype=torch.long)
    probs = torch.softmax(logit_cat, dim=1)[:, 1]
    cm = compute_comprehensive_metrics(probs, yt, return_optimal_threshold=True, return_curve_data=True)
    curve = cm.pop("curve_data", {})
    curve.update(score_histogram_data(probs, yt, n_bins=_SCORE_HIST_BINS))
    eval_loss = float(_focal()(logit_cat, yt))
    keys = (
        "roc_auc",
        "pr_auc",
        "f1_optimal",
        "f05_optimal",
        "f2_optimal",
        "precision_optimal",
        "recall_optimal",
        "specificity_optimal",
        "balanced_accuracy_optimal",
        "optimal_threshold",
        "confusion_matrix",
    )
    extra = {k: cm[k] for k in keys if k in cm}
    extra["eval_loss"] = eval_loss
    return curve, extra


@torch.inference_mode()
def _epoch_eval(m, dev, ema, args):
    """Evaluate the EMA weights on the held-out tune genomes for one epoch, then restore the live
    weights. Returns ``(row, curve_data, ema_sd, genome_f1)``. ``row`` carries the per-candidate
    classifier metrics under their standard report keys (f1/precision/recall/specificity/roc_auc/
    pr_auc/eval_loss/...) plus the deployment genome exact-match P/R/F1 under ``genome_*``; the
    best epoch is selected on ``genome_f1``.
    """
    live = {k: v.detach().clone() for k, v in m.state_dict().items()}
    ema_sd = ema.state_dict_for(m)
    m.load_state_dict(ema_sd)
    gp, gr, gf = _val_micro(m, dev, args.tune_dir, n=args.val_genomes, train_genomes=args.train_genomes)
    curve, extra = _eval_curves(m, dev, args.tune_dir, args.val_genomes)
    m.load_state_dict(live)
    row = {**extra, "genome_f1": gf, "genome_precision": gp, "genome_recall": gr}
    return row, curve, ema_sd, gf


def _check_caches(args) -> None:
    """Both caches must exist before the first epoch: phase 2 reads its own only hours in."""
    caches = [("--full-cache", args.full_cache), ("--group-cache", args.group_cache)]
    if args.det_ckpt and os.path.exists(args.det_ckpt):  # the detection phase is done, and skipped
        caches.pop(0)
    for flag, cache in caches:
        if not os.path.isfile(cache):
            raise SystemExit(f"Error: {flag} {cache}: not found (merge-halo-cache or build-halo-cache writes it)")


def train(args, dev):
    _check_caches(args)
    cols = None if not args.feat_cols else [int(x) for x in args.feat_cols.split(",")]
    amp = dev.type == "cuda"
    if args.seed is not None:  # seed model init + detection batch order + listwise grouping
        set_seed(args.seed)
    epoch_metrics = []  # one dict per epoch (both phases), for the HTML training report

    crit = _focal()
    m, nfeat, fwd = _detection_phase(args, dev, cols, amp, crit, epoch_metrics)
    best_epoch, best_vf, stopped_early, best_curve_data = _listwise_phase(
        args, dev, cols, amp, crit, m, fwd, epoch_metrics
    )
    return m, nfeat, epoch_metrics, best_epoch, best_vf, stopped_early, best_curve_data


def _detection_phase(args, dev, cols, amp, crit, epoch_metrics):
    """Phase 1, detection (focal loss) on ``--full-cache``, or the post-detection weights of ``--det-ckpt`` when that
    file exists. Appends one row per epoch to ``epoch_metrics``; returns ``(model, n_features, forward)`` with the
    EMA weights loaded."""
    det_ckpt = getattr(args, "det_ckpt", None)
    if det_ckpt and os.path.exists(det_ckpt):
        # Resume: skip phase 1. nfeat comes from the blob; the shape flags must match the phase-1 run.
        blob = torch.load(det_ckpt, map_location="cpu", weights_only=True)
        nfeat = int(blob["nfeat"])
        m = build_model(args.up, args.head, nfeat, dev, **_model_shape(args))
        m.load_state_dict(blob["model_state_dict"])
        print(f"[det] loaded post-detection checkpoint {det_ckpt} (nfeat={nfeat}); skipping phase 1", flush=True)
        fwd = _train_forward(m, args)
    else:
        d = np.load(args.full_cache)
        _record_train_genomes(args, d, args.full_cache)
        up, st, fv = _slice(d["up"], d["st"], d["fv"], args.head, cols)
        y = d["y"]
        if args.max_cands and len(y) > args.max_cands:  # fast smoke: subsample
            up, st, fv, y = up[: args.max_cands], st[: args.max_cands], fv[: args.max_cands], y[: args.max_cands]
        nfeat = fv.shape[1]
        print(
            f"[det] cache {len(y):,} cands  up={up.shape[1]} head={st.shape[1]} feats={nfeat}  pos {y.mean():.1%}",
            flush=True,
        )
        # Cache on the GPU when it fits, else in RAM (_cache_device).
        cdev = _cache_device([up, st, fv, y], dev)
        xu = torch.from_numpy(up).to(cdev)
        xs = torch.from_numpy(st).to(cdev)
        xfv = torch.from_numpy(fv).to(cdev)
        yt = torch.from_numpy(y).long().to(cdev)
        N = len(y)
        if N == 0:
            raise SystemExit(f"[det] {args.full_cache}: no candidates")
        # Full batches only (the last partial one is dropped each epoch); fewer candidates than --batch-size (e.g. a
        # --max-cands smoke run) train on one batch of all of them instead of running zero steps.
        det_batch = min(args.batch, N)
        if det_batch < args.batch:
            print(f"[det] {N} candidates < --batch-size {args.batch}: one batch of {N} per epoch", flush=True)
        print(
            f"[det] cache device: {cdev} ({'GPU-resident' if cdev.type=='cuda' else 'CPU-streamed (fallback)'})",
            flush=True,
        )

        m = build_model(args.up, args.head, nfeat, dev, **_model_shape(args))
        _check_cache_halo(d, args.full_cache, up.shape[1], m)
        fwd = _train_forward(m, args)
        opt = torch.optim.AdamW(m.parameters(), lr=args.det_lr, betas=(0.9, 0.95), weight_decay=0.05)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.det_epochs, eta_min=1e-6)
        ema = ModelEMA(m, args.ema, warmup=False)
        for ep in range(args.det_epochs):
            m.train()
            perm = torch.randperm(N, device=cdev)
            tot = torch.zeros((), device=dev)
            gn_sum = torch.zeros((), device=dev)
            gn_max = torch.zeros((), device=dev)
            nb = 0
            lr_ep = opt.param_groups[0]["lr"]  # LR in effect for this epoch (cosine step is after)
            t0 = time.time()
            for i in range(0, N - det_batch + 1, det_batch):
                b = perm[i : i + det_batch]
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    # .to(dev) is a no-op when cdev==dev (GPU-resident); a transfer on CPU fallback
                    lo = fwd(x_up=xu[b].long().to(dev), x_start=xs[b].long().to(dev), fv=xfv[b].to(dev))
                    loss = crit(lo, yt[b].to(dev))
                loss.backward()
                gnorm = torch.nn.utils.clip_grad_norm_(m.parameters(), max_norm=float("inf"))  # measure only
                opt.step()
                ema.update(m)
                tot += loss.detach()
                gn_sum += gnorm.detach()
                gn_max = torch.maximum(gn_max, gnorm.detach())
                nb += 1  # accumulate on-GPU; no per-step host sync
            sched.step()
            train_loss, dt = (tot / max(nb, 1)).item(), time.time() - t0
            te = time.time()
            row, _curve, _ema_sd, gf = _epoch_eval(m, dev, ema, args)  # per-epoch metrics (not selected)
            epoch_metrics.append(
                {
                    "epoch": ep + 1,
                    "phase": "detection",
                    "train_loss": train_loss,
                    "focal_loss": train_loss,  # detection loss is pure focal
                    "listwise_loss": 0.0,
                    "learning_rate": lr_ep,
                    "avg_grad_norm": (gn_sum / max(nb, 1)).item(),
                    "max_grad_norm": gn_max.item(),
                    "train_elapsed_secs": dt,
                    "eval_elapsed_secs": time.time() - te,
                    **row,
                }
            )
            print(f"[det] {ep+1}/{args.det_epochs} loss {train_loss:.4f} val-F1={gf:.4f} ({dt:.0f}s)", flush=True)
        m.load_state_dict(ema.state_dict_for(m))  # carry EMA weights into phase 2
        del xu, xs, xfv, yt
        if amp:
            torch.cuda.empty_cache()
        if det_ckpt:
            torch.save({"model_state_dict": m.state_dict(), "nfeat": nfeat}, det_ckpt)
            print(f"[det] saved post-detection checkpoint to {det_ckpt}", flush=True)

    return m, nfeat, fwd


def _listwise_phase(args, dev, cols, amp, crit, m, fwd, epoch_metrics):
    """Phase 2, focal + ``--lam`` * stop-group listwise loss on ``--group-cache``, keeping the EMA weights of the
    best epoch by held-out genome exact-match F1 (early stop after ``--patience`` stale epochs). Loads the kept
    weights into ``m`` (eval mode); returns ``(best_epoch, best_val_f1, stopped_early, best_curve_data)``."""
    d = np.load(args.group_cache)
    _record_train_genomes(args, d, args.group_cache)
    up, st, fv = _slice(d["up"], d["st"], d["fv"], args.head, cols)
    _check_cache_halo(d, args.group_cache, up.shape[1], m)
    y, g = d["y"], d["gid"].astype(np.int64, copy=False)
    if len(g) and np.any(np.diff(g) < 0):  # group batching takes contiguous spans of equal gid
        raise ValueError(f"{args.group_cache}: gid is not sorted ascending (rebuild with build-halo-cache)")
    if args.max_cands and len(y) > args.max_cands:  # fast smoke: subsample whole groups (groups are contiguous)
        cut = int(np.searchsorted(g, g[args.max_cands], side="left"))  # the start of the group straddling the cap
        cut = cut or int(np.searchsorted(g, g[0], side="right"))  # one group larger than the cap: keep it whole
        up, st, fv, y, g = up[:cut], st[:cut], fv[:cut], y[:cut], g[:cut]
    cdev = _cache_device([up, st, fv, y], dev)
    xu = torch.from_numpy(up).to(cdev)
    xs = torch.from_numpy(st).to(cdev)
    xfv = torch.from_numpy(fv).to(cdev)
    yt = torch.from_numpy(y).long().to(cdev)
    gt = torch.from_numpy(np.ascontiguousarray(g))  # integer stop-group ids for the vectorized listwise loss
    print(
        f"[lw]  cache device: {cdev} ({'GPU-resident' if cdev.type=='cuda' else 'CPU-streamed (fallback)'})", flush=True
    )
    print(f"[lw]  cache {len(y):,} cands in {len(np.unique(g)):,} stop-groups", flush=True)

    opt = torch.optim.AdamW(m.parameters(), lr=args.lw_lr, betas=(0.9, 0.95), weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.lw_epochs, eta_min=1e-6)
    ema = ModelEMA(m, args.ema, warmup=False)
    rng = np.random.default_rng(args.seed if args.seed is not None else 0)
    best_vf, best_state, best_epoch, best_curve_data = -1.0, None, None, {}
    bad, stopped_early = 0, False  # listwise early stopping on val exact-match F1 (plateau detection)
    for ep in range(args.lw_epochs):
        gep = args.det_epochs + ep + 1  # global epoch number (detection epochs come first)
        m.train()
        tot = torch.zeros((), device=dev)
        tot_focal = torch.zeros((), device=dev)
        tot_lw = torch.zeros((), device=dev)
        gn_sum = torch.zeros((), device=dev)
        gn_max = torch.zeros((), device=dev)
        nb = 0
        lr_ep = opt.param_groups[0]["lr"]
        t0 = time.time()
        for idx in group_batches(g, args.batch, rng):
            b = torch.from_numpy(idx).to(cdev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                lo = fwd(x_up=xu[b].long().to(dev), x_start=xs[b].long().to(dev), fv=xfv[b].to(dev))
                yb = yt[b].to(dev)
                lw = compute_stop_group_listwise_loss(lo, yb, gt[idx])["loss"]
                cf = crit(lo, yb)
                loss = cf + args.lam * lw
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(m.parameters(), max_norm=float("inf"))  # measure only
            opt.step()
            ema.update(m)
            tot += loss.detach()
            tot_focal += cf.detach()
            tot_lw += (args.lam * lw).detach()  # weighted listwise term (so focal + listwise = total)
            gn_sum += gnorm.detach()
            gn_max = torch.maximum(gn_max, gnorm.detach())
            nb += 1  # accumulate on-GPU; no per-step host sync
        sched.step()
        train_loss, train_dt = (tot / max(nb, 1)).item(), time.time() - t0
        # evaluate EMA weights on held-out train genomes; keep the best (by genome exact-match F1)
        te = time.time()
        row, curve, ema_sd, vf = _epoch_eval(m, dev, ema, args)
        eval_dt = time.time() - te
        if vf > best_vf + args.min_delta:
            best_vf, best_state, best_epoch, best_curve_data, bad = vf, ema_sd, gep, curve, 0
        else:
            bad += 1
        epoch_metrics.append(
            {
                "epoch": gep,
                "phase": "listwise",
                "train_loss": train_loss,
                "focal_loss": (tot_focal / max(nb, 1)).item(),
                "listwise_loss": (tot_lw / max(nb, 1)).item(),
                "learning_rate": lr_ep,
                "avg_grad_norm": (gn_sum / max(nb, 1)).item(),
                "max_grad_norm": gn_max.item(),
                "train_elapsed_secs": train_dt,
                "eval_elapsed_secs": eval_dt,
                **row,
            }
        )
        print(
            f"[lw]  {ep+1}/{args.lw_epochs} loss {train_loss:.4f} val-F1={vf:.4f} "
            f"best={best_vf:.4f}@e{best_epoch} stale={bad}/{args.patience} ({train_dt:.0f}s)",
            flush=True,
        )
        if args.patience > 0 and bad >= args.patience:
            stopped_early = True
            print(
                f"[lw]  early stop: val-F1 not improved by >{args.min_delta} for {args.patience} epochs "
                f"(best={best_vf:.4f} @ e{best_epoch})",
                flush=True,
            )
            break
    m.load_state_dict(best_state if best_state is not None else ema.state_dict_for(m))
    m.eval()
    return best_epoch, best_vf, stopped_early, best_curve_data


def _write_report(
    args, model, params, epoch_metrics, best_epoch, best_vf, stopped_early, final_res, best_curve_data=None
):
    """Render the shared HTML training report for this run (best-effort, never fatal).

    Drives ``generate_training_report`` with what the recipe measures: per-epoch train loss and
    LR across both phases, held-out genome exact-match (P, R, F1) every epoch (both phases), and
    (via ``best_curve_data``) the held-out per-sample classifier curves - ROC / PR / F1-threshold
    / score histogram. The final ``--n-eval`` benchmark is recorded under the configuration section.
    """
    try:
        from gene_finder.training.reporting import generate_training_report
    except Exception as e:  # a broken report import must not fail training
        print(f"[report] skipped (import failed: {e})", flush=True)
        return

    report_path = args.report or (os.path.splitext(args.out)[0] + "_report.html")
    total = sum(p.numel() for p in model.parameters())
    model_info = {
        "name": "GeneModel",
        "total_params": total,
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "upstream_bp": model.upstream_bp,
        "orf_head_bp": model.orf_head_bp,
        "tower_dim": params["tower_dim"],
        "embedding_dim": params["embedding_dim"],
        "classifier_hidden_dim": params["classifier_hidden_dim"],
    }
    config = {
        "model": {"name": "GeneModel", "params": params},
        "loss": {"name": "FocalLoss (+ listwise in phase 2)", "params": dict(FOCAL_PARAMS)},
        "optimizer": {
            "name": "AdamW",
            "params": {"det_lr": args.det_lr, "lw_lr": args.lw_lr, "betas": [0.9, 0.95], "weight_decay": 0.05},
        },
        "scheduler": {"name": "CosineAnnealingLR (per phase)"},
        "training": {
            "batch_size": args.batch,
            "precision": "bf16" if next(model.parameters()).device.type == "cuda" else "fp32",
            "checkpoint_metric": "genome exact-match F1 (val)",
            "early_stopping_patience": args.patience,
        },
        "data": {
            "detection_cache": args.full_cache,
            "group_cache": args.group_cache,
            "tune_dir": args.tune_dir,
            "final_eval_dir": args.eval_dir,
        },
        "recipe": {
            "name": "two_phase",
            "det_epochs": args.det_epochs,
            "lw_epochs": args.lw_epochs,
            "lambda_listwise": args.lam,
            "ema": args.ema,
            "seed": args.seed,
            "group_cache": args.group_cache,
            "checkpoint": args.out,
            "edge_p": float(getattr(args, "edge_p", 0.0) or 0.0),
            "edge_seed": getattr(args, "edge_seed", None),
        },
        "final_benchmark": {
            "n_genomes": final_res["n_eval"],
            "micro": {k: round(float(v), 4) for k, v in zip("PRF", final_res["micro"])},
            "macro": {k: round(float(v), 4) for k, v in zip("PRF", final_res["macro"])},
        },
    }
    early_stopping_info = {
        "triggered": stopped_early,
        "patience": args.patience,
        "best_score": best_vf,
        "metric": "genome exact-match F1 (val)",
        "stopped_epoch": epoch_metrics[-1]["epoch"] if epoch_metrics else None,  # the last epoch run
    }
    generate_training_report(
        epoch_metrics=epoch_metrics,
        best_epoch=best_epoch,
        best_curve_data=best_curve_data or {},
        save_path=report_path,
        export_graphs=args.export_graphs,
        run_dir=os.path.dirname(os.path.abspath(args.out)),
        config_yaml=yaml.safe_dump(config, sort_keys=False),
        model_info=model_info,
        early_stopping_info=early_stopping_info,
        run_name=os.path.splitext(os.path.basename(args.out))[0],
    )
    print(f"saved training report {report_path}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    """The ``gene-finder train-two-phase`` argument parser; built here so the CLI conventions can be tested."""
    ap = argparse.ArgumentParser(description="Two-phase from-scratch GeneModel trainer.")
    data = ap.add_argument_group("the training data")
    model = ap.add_argument_group("the model that is built")
    fit = ap.add_argument_group("how it is fitted")
    out = ap.add_argument_group("output")
    bench = ap.add_argument_group("the benchmark at the end of the run")
    machine = ap.add_argument_group("the machine")
    data.add_argument(
        "--full-cache",
        default=FULL_CACHE,
        help=f"phase-1 detection .npz: the --out-det cache of merge-halo-cache (or build-halo-cache) "
        f"(default: {FULL_CACHE}, as in the documented recipe)",
    )
    data.add_argument(
        "--group-cache",
        default=GROUP_CACHE,
        help=f"phase-2 stop-group .npz: the --out-group cache of merge-halo-cache (or build-halo-cache) "
        f"(default: {GROUP_CACHE}, as in the documented recipe)",
    )
    data.add_argument(
        "--up", type=int, default=DEFAULT_UP, help="bases of upstream sequence per candidate; must match the cache's"
    )
    data.add_argument(
        "--head", type=int, default=DEFAULT_HEAD, help="bases of the ORF head per candidate; must match the cache's"
    )
    fit.add_argument("--det-epochs", type=int, default=14, help="epochs of phase one, focal detection")
    fit.add_argument("--lw-epochs", type=int, default=6, help="epochs of phase two, detection plus the listwise term")
    fit.add_argument("--batch-size", dest="batch", type=int, default=2048, help="candidates per optimisation step")
    removed_option(ap, "--batch", instead="--batch-size")
    fit.add_argument(
        "--lam",
        type=float,
        default=0.5,
        help="weight of the listwise term in phase two (loss = focal + lam * listwise)",
    )
    fit.add_argument(
        "--ema",
        type=float,
        default=0.999,
        help="decay of the exponential moving average of the weights, which is what is evaluated and saved",
    )
    model.add_argument(
        "--feat-cols", metavar="LIST", default=None, help="comma cols into [GC1,GC2,GC3,loglen]; default all 4"
    )
    # Model shape (windows come from --up/--head and must match the cache).
    model.add_argument("--tower-dim", type=int, default=128, help="non-coding/coding tower width C (default: 128).")
    model.add_argument("--coding-layers", type=int, default=1, help="start-tower conv depth (default: 1).")
    model.add_argument(
        "--encoder-norm",
        default="none",
        choices=["none", "layernorm", "batchnorm"],
        help="single-pass encoder normalization (default: none, no normalize kernel, a faster encoder).",
    )
    model.add_argument(
        "--coding-norm",
        default="none",
        choices=["none", "groupnorm"],
        help="start/coding-tower normalization (default: none, which drops the unfusable GroupNorm).",
    )
    model.add_argument(
        "--activation",
        default="relu",
        choices=["relu", "silu"],
        help="tower + classifier activation (default: relu, which fuses into conv/matmul; SiLU is a separate kernel).",
    )
    model.add_argument(
        "--pool-heads",
        type=int,
        default=8,
        help="attention-pool heads for both towers "
        "(default: 8). Fewer heads shrink the per-candidate start-pool einsum + head_proj (runtime "
        "lever); the fused C++ pool supports 1, 4 or 8 heads, the fused encoder paths 4 or 8.",
    )
    model.add_argument(
        "--se",
        action="store_true",
        help="add Squeeze-Excite to the coding (start) tower (off by default: slower fusion, and the C++ fused "
        "kernels need it off; the upstream tower has no SE regardless).",
    )
    model.add_argument(
        "--non-coding-dilations",
        metavar="LIST",
        default="1,4,16",
        help="comma-separated dilations for the upstream tower (depth = count; default '1,4,16').",
    )
    fit.add_argument(
        "--val-genomes",
        type=int,
        default=8,
        help="genomes the F1 of each epoch is measured on, the last N of --tune-dir",
    )
    fit.add_argument(
        "--patience",
        type=int,
        default=8,
        help="listwise early stop: stop after this many epochs with no val-F1 improvement (<=0 disables)",
    )
    fit.add_argument("--min-delta", type=float, default=0.0, help="min val-F1 gain to count as an improvement")
    fit.add_argument(
        "--seed",
        type=int,
        default=None,
        help="seed model init + shuffles (default: unseeded; the stop-group order then uses seed 0)",
    )
    fit.add_argument(
        "--det-lr", type=float, default=3e-4, help="detection-phase AdamW LR (unused when --det-ckpt exists)"
    )
    fit.add_argument(
        "--lw-lr", type=float, default=1e-4, help="listwise-phase AdamW LR (--det-ckpt reruns phase 2 only)"
    )
    fit.add_argument(
        "--det-ckpt",
        default=None,
        help="post-detection checkpoint: saved after phase 1 if absent, else loaded to SKIP phase 1 "
        "(train the detector once, then sweep listwise configs cheaply on the fixed detector)",
    )
    data.add_argument("--max-cands", type=int, default=0, help="subsample candidates per phase (0=all; fast smoke)")
    data.add_argument(
        "--edge-p",
        type=float,
        default=0.0,
        help="contig-edge truncation augmentation: fraction of training rows cut as if the contig began "
        "d~U[0, up+halo) bp upstream of the start codon (default: 0 = off; wiki/Training.md uses 0.15). "
        "Train mode only; requires a position-local encoder (--encoder-norm none or layernorm; batchnorm mixes "
        "positions through its batch statistics), the exactness preconditions.",
    )
    data.add_argument(
        "--edge-seed",
        type=int,
        default=None,
        help="seed a dedicated RNG for the edge cuts (default: draw from torch's global RNG, seeded by --seed)",
    )
    out.add_argument(
        "-o",
        "--output",
        dest="out",
        metavar="PATH",
        default="outputs/genemodel_two_phase.pt",
        help="where the trained checkpoint is written (default: %(default)s)",
    )
    removed_option(ap, "--out", instead="-o/--output")
    out.add_argument(
        "--report-path",
        dest="report",
        default=None,
        help="HTML training-report path (default: the checkpoint path with _report.html)",
    )
    removed_option(ap, "--report", instead="--report-path")
    out.add_argument("--no-report", action="store_true", help="skip the HTML training report")
    out.add_argument("--export-graphs", action="store_true", help="also save each report figure as a separate PNG")
    bench.add_argument(
        "--eval-dir",
        default=EVAL_DIR,
        help="held-out genomes for the end-of-run benchmark (default: $DGF_EVAL_DIR, see utils.default_paths)",
    )
    bench.add_argument(
        "--tune-dir",
        default=TUNE_DIR,
        help="train genomes for thresholds / per-epoch validation (default: $DGF_TUNE_DIR, see utils.default_paths)",
    )
    bench.add_argument(
        "--n-eval", type=int, default=98, help="genomes of --eval-dir the finished model is scored on (the first N)"
    )
    machine.add_argument("--device", type=device_name, default="cuda", help="torch device to train on")

    return finish(ap)


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)

    args.non_coding_dilations = tuple(int(x) for x in str(args.non_coding_dilations).split(","))
    if not 0.0 <= args.edge_p <= 1.0:
        ap.error(f"--edge-p must be in [0, 1], got {args.edge_p}")
    output_file(args.out)
    if args.edge_p > 0 and args.encoder_norm == "batchnorm":
        ap.error(
            "--edge-p > 0 requires --encoder-norm none or layernorm (the truncation is exact only "
            "for a position-local encoder; batchnorm's train-mode batch statistics include the cut positions)"
        )
    dev = torch_device(args.device)

    m, nfeat, epoch_metrics, best_epoch, best_vf, stopped_early, best_curve_data = train(args, dev)

    params = _model_params(args.up, args.head, nfeat, **_model_shape(args))
    config = {"model": {"name": "GeneModel", "params": params}}
    if args.edge_p > 0:  # provenance only (inference reads config.model); without --edge-p no training block is saved
        config["training"] = {
            "recipe": "two_phase",
            "augment": {"edge_truncation": {"p": float(args.edge_p), "seed": args.edge_seed}},
        }
    torch.save({"config": config, "model_state_dict": m.state_dict()}, args.out)
    print(f"saved {args.out}", flush=True)

    res = genome_eval.evaluate(m, dev, args.eval_dir, args.tune_dir, n_tune=32, n_eval=args.n_eval)
    genome_eval.print_result(f"\n=== FROM-SCRATCH FINAL ({res['n_eval']} genomes) ===", res)

    if not args.no_report:
        # Per-epoch eval already populated genome P/R/F1 + roc_auc/pr_auc/eval_loss on every epoch
        # row; the best listwise epoch's curve_data drives the ROC/PR/F1-threshold/score charts.
        _write_report(
            args, m, params, epoch_metrics, best_epoch, best_vf, stopped_early, res, best_curve_data=best_curve_data
        )
    return res


if __name__ == "__main__":
    main()
