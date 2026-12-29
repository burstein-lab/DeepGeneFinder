"""Concatenate halo candidate caches (``build-halo-cache`` output) into one training cache.

The recipe trains on a table-11 cache plus a table-4/25 slice built with
``build-halo-cache --genetic-code 4`` (tables 4 and 25 share the stop set TAA/TAG, so one slice covers both).
``train-two-phase`` then reads the merged caches unchanged.

* detection caches (``up/st/fv/y``): rows concatenated in order (phase 1 reshuffles every epoch);
* group caches (``up/st/fv/y/gid``): rows concatenated and each later cache's ``gid`` offset past the
  running maximum, so groups stay contiguous and the merged ``gid`` stays ascending (group batching needs it);
* ``halo`` (stored by ``build-halo-cache``): carried through; inputs built with different halos are refused.
* ``train_genomes`` (the training FASTA basenames, stored by ``build-halo-cache``): the union of the inputs' lists
  (``train-two-phase`` checks its held-out genomes against it).

Inputs without ``halo`` or ``train_genomes`` are refused, as ``train-two-phase`` refuses them.

Arrays are merged one key at a time so peak memory is about one key of every input plus its output.

CLI:  python -m gene_finder merge-halo-cache --det base_det.npz slice_det.npz --out-det full_det.npz \\
          --group base_group.npz slice_group.npz --out-group full_group.npz
"""

from __future__ import annotations

import argparse
import gc
import os

import numpy as np

from gene_finder.cli_common import finish, output_file

DET_KEYS = ("up", "st", "fv", "y")


def _concat_keys(loaded, keys):
    out = {}
    for k in keys:
        parts = [d[k] for d in loaded]
        for p in parts[1:]:
            if p.shape[1:] != parts[0].shape[1:] or p.dtype != parts[0].dtype:
                raise ValueError(
                    f"cache key {k!r}: incompatible arrays {parts[0].shape}/{parts[0].dtype} vs {p.shape}/{p.dtype} "
                    "(caches must be built with the same --up/--head/halo)"
                )
        out[k] = np.concatenate(parts, axis=0)
        del parts
        gc.collect()
    return out


def _require_meta(paths, loaded):
    """Refuse inputs without the ``halo`` / ``train_genomes`` keys ``build-halo-cache`` stores."""
    for p, d in zip(paths, loaded):
        missing = [k for k in ("halo", "train_genomes") if k not in d.files]
        if missing:
            raise ValueError(f"{p}: the cache records no {' / '.join(missing)}; rebuild it with build-halo-cache")


def _merged_halo(paths, loaded):
    """The ``halo`` the inputs were built with, carried into the merged cache; inputs that disagree are refused."""
    _require_meta(paths, loaded)
    halos = {p: int(d["halo"]) for p, d in zip(paths, loaded)}
    if len(set(halos.values())) > 1:
        raise ValueError(f"caches were built with different halos: {halos}")
    return next(iter(halos.values()))


def _with_meta(out, paths, loaded):
    out["halo"] = np.int64(_merged_halo(paths, loaded))
    out["train_genomes"] = np.array(sorted({str(x) for d in loaded for x in d["train_genomes"]}))
    return out


def merge_detection(paths, out_path=None):
    """Merge detection caches ``paths`` (order kept). Returns the merged dict; saves it to ``out_path`` if given."""
    if len(paths) < 1:
        raise ValueError("need at least one detection cache")
    loaded = [np.load(p) for p in paths]
    _merged_halo(paths, loaded)  # refuse missing keys / mismatched halos before the (large) concatenation
    out = _with_meta(_concat_keys(loaded, DET_KEYS), paths, loaded)
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
        np.savez(out_path, **out)
        y = out["y"]
        print(f"  [det] {out_path}: {len(y):,} cands ({y.mean():.2%} pos) up{out['up'].shape}", flush=True)
    return out


def merge_group(paths, out_path=None):
    """Merge group caches ``paths`` (order kept), offsetting each later cache's gids past all earlier ones.
    Each input must be gid-sorted (``build-halo-cache`` output is). Returns the merged dict; saves to ``out_path``."""
    if len(paths) < 1:
        raise ValueError("need at least one group cache")
    loaded = [np.load(p) for p in paths]
    _merged_halo(paths, loaded)
    gids, offset = [], 0
    for p, d in zip(paths, loaded):
        g = d["gid"].astype(np.int64)
        if len(g) and np.any(np.diff(g) < 0):
            raise ValueError(f"{p}: gid is not sorted ascending")
        if len(g) and int(g.min()) < 0:
            raise ValueError(f"{p}: negative gid")
        g = g + offset  # the first cache keeps its gids; later ones start past every earlier gid
        gids.append(g)
        offset = (int(g.max()) + 1) if len(g) else offset
    out = _with_meta(_concat_keys(loaded, DET_KEYS), paths, loaded)
    out["gid"] = np.concatenate(gids)
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
        np.savez(out_path, **out)
        print(f"  [group] {out_path}: {len(out['y']):,} cands, {len(np.unique(out['gid'])):,} groups", flush=True)
    return out


def build_parser() -> argparse.ArgumentParser:
    """The ``gene-finder merge-halo-cache`` argument parser; built here so the CLI conventions can be tested."""
    ap = argparse.ArgumentParser(
        description="Concatenate halo candidate caches (e.g. table-11 base + table-4/25 slice)."
    )
    ap.add_argument("--det", metavar="PATH", nargs="+", default=None, help="detection caches to merge, in order")
    ap.add_argument("--out-det", metavar="PATH", default=None, help="where the merged detection cache is written")
    ap.add_argument("--group", metavar="PATH", nargs="+", default=None, help="group caches to merge, in order")
    ap.add_argument("--out-group", metavar="PATH", default=None, help="where the merged group cache is written")
    return finish(ap)


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    if not (args.det or args.group):
        ap.error("give --det ... --out-det and/or --group ... --out-group")
    if bool(args.det) != bool(args.out_det) or bool(args.group) != bool(args.out_group):
        ap.error("--det needs --out-det and --group needs --out-group")
    for flag, paths in (("--det", args.det), ("--group", args.group)):
        for path in paths or ():
            if not os.path.isfile(path):
                ap.error(f"{flag} {path}: no such cache (build-halo-cache writes it)")
    for flag, path in (("--out-det", args.out_det), ("--out-group", args.out_group)):
        if path:
            output_file(path, flag)
    if args.det:
        print("== merge detection ==", flush=True)
        merge_detection(args.det, args.out_det)
    if args.group:
        print("== merge group ==", flush=True)
        merge_group(args.group, args.out_group)


if __name__ == "__main__":
    main()
