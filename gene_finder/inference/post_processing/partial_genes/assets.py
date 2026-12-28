"""Partial-gene assets: the GC-binned hexamer table (``v3_hexamer.bin``) and the bundle (``v3_bundle.json``).

Binary / JSON formats are shared with the C++ engine (reader: ``gene_finder_cpp/src/partial_genes_assets.cpp``; assets layout
in ``wiki/Partial-Genes.md``); this module reads and writes exactly
those files, so a bundle written by ``gene-finder tune-partial`` is consumable by both backends. The "v3" in the file
names, ``dgf-v3-bundle`` and ``DGFV3HEX`` is the name of the asset format, kept for compatibility.

* :class:`HexTable` -- ``q[g][h] = rint(llr * 2^24)`` int32 fixed point, ``grid`` float64. Mean LLRs are int64 sums
  (exact, order-free).
* :class:`Forest` -- a flattened sklearn ``HistGradientBoostingClassifier`` (binary). Inference is pure numpy:
  sequential float64 tree sum in file order, then ``1 / (1 + exp(-raw))`` -- bit-identical to sklearn 1.7
  ``predict_proba``. sklearn is needed only to *fit* (:func:`export_forest`), never at inference.
* :class:`PartialGeneBundle` -- the versioned bundle (format ``dgf-v3-bundle`` v1): params, length thresholds,
  constants, codon sets, feature order, the three forests, plus the sha256 of both files.

Numpy + stdlib only (no torch / sklearn import at module load).
"""

from __future__ import annotations

import json
import logging
import math
import os
import struct
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from gene_finder.utils.hashing import sha256_file

logger = logging.getLogger(__name__)

BUNDLE_FORMAT = "dgf-v3-bundle"
BUNDLE_VERSION = 1
HEX_MAGIC = b"DGFV3HEX"
HEX_VERSION = 1
HEX_SCALE_LOG2 = 24
N_HEXAMERS = 4096
DEFAULT_HEX_NAME = "v3_hexamer.bin"
DEFAULT_BUNDLE_NAME = "v3_bundle.json"
ASSETS_DIR_SUFFIX = ".partial"

MODEL_KEYS = ("open5", "open3", "both_open")


# ----------------------------------------------------------------------------- hexamer table
class HexTable:
    """GC-binned in-frame hexamer LLR table. ``grid``: float64[G]; ``q``: int32[G, 4096] = rint(llr * 2^24)."""

    def __init__(self, grid, q):
        self.grid = np.asarray(grid, np.float64)
        self.q = np.asarray(q, np.int32)
        if self.q.shape != (len(self.grid), N_HEXAMERS):
            raise ValueError(f"hexamer table shape {self.q.shape} != ({len(self.grid)}, {N_HEXAMERS})")

    @classmethod
    def from_float_tables(cls, grid, tables) -> "HexTable":
        """Quantise float LLR tables (float32 values, as built by the fitting code) to the fixed-point definition."""
        t = np.asarray(tables).astype(np.float64)
        return cls(grid, np.rint(t * float(1 << HEX_SCALE_LOG2)).astype(np.int32))

    @classmethod
    def load(cls, path: str) -> "HexTable":
        with open(path, "rb") as fh:
            b = fh.read()
        if len(b) < 24:
            raise ValueError(f"{path}: truncated hexamer table")
        magic, ver, g, nh, sc = struct.unpack_from("<8sIIIi", b, 0)
        if magic != HEX_MAGIC or ver != HEX_VERSION or nh != N_HEXAMERS or sc != HEX_SCALE_LOG2:
            raise ValueError(f"{path}: not a v{HEX_VERSION} DGF hexamer table ({magic!r}, v{ver}, H={nh}, scale={sc})")
        if len(b) != 24 + 8 * g + 4 * g * nh:
            raise ValueError(f"{path}: size {len(b)} does not match G={g}")
        off = 24
        grid = np.frombuffer(b, "<f8", g, off)
        off += 8 * g
        q = np.frombuffer(b, "<i4", g * nh, off).reshape(g, nh)
        return cls(grid.copy(), q.copy())

    def save(self, path: str) -> None:
        g = len(self.grid)
        with open(path, "wb") as fh:
            fh.write(struct.pack("<8sIIIi", HEX_MAGIC, HEX_VERSION, g, N_HEXAMERS, HEX_SCALE_LOG2))
            fh.write(self.grid.astype("<f8").tobytes())
            fh.write(self.q.astype("<i4").tobytes())

    def row(self, gc: float) -> np.ndarray:
        """Table for a contig GC: the FIRST index minimising ``|grid[i] - gc|`` (float64)."""
        return self.q[int(np.argmin(np.abs(self.grid - gc)))]


# ----------------------------------------------------------------------------- forests
class Forest:
    """Flattened binary HistGradientBoostingClassifier. Per tree: struct-of-arrays nodes, root = node 0."""

    def __init__(self, d: Dict[str, Any]):
        if d.get("link", "sigmoid") != "sigmoid":
            raise ValueError(f"unsupported link {d.get('link')!r}")
        self.baseline = float(d["baseline"])
        self.n_features = int(d["n_features"])
        self.trees = []
        for t in d["trees"]:
            self.trees.append(
                dict(
                    feature=np.asarray(t["feature"], np.int64),
                    threshold=np.asarray(t["threshold"], np.float64),
                    missing_left=np.asarray(t["missing_left"], bool),
                    left=np.asarray(t["left"], np.int64),
                    right=np.asarray(t["right"], np.int64),
                    is_leaf=np.asarray(t["is_leaf"], bool),
                    value=np.asarray(t["value"], np.float64),
                )
            )

    def raw(self, X) -> np.ndarray:
        """Raw log-odds per row: ``baseline + sum(tree leaf values)``, summed sequentially in tree order."""
        X = np.asarray(X, np.float64).reshape(-1, self.n_features)
        out = np.full(len(X), self.baseline, np.float64)
        for t in self.trees:
            node = np.zeros(len(X), np.int64)
            act = ~t["is_leaf"][node]
            while act.any():
                nd = node[act]
                x = X[act, t["feature"][nd]]
                go_left = np.where(np.isnan(x), t["missing_left"][nd], x <= t["threshold"][nd])
                node[act] = np.where(go_left, t["left"][nd], t["right"][nd])
                act = ~t["is_leaf"][node]
            out += t["value"][node]
        return out

    def proba(self, X) -> np.ndarray:
        """P(class 1) per row (libm ``exp``, as sklearn)."""
        r = self.raw(X)
        return np.array([1.0 / (1.0 + math.exp(-v)) for v in r], np.float64)


def export_forest(model) -> Dict[str, Any]:
    """Fitted sklearn ``HistGradientBoostingClassifier`` (binary, numeric features) -> JSON-able dict."""
    if model.n_trees_per_iteration_ != 1:
        raise ValueError("only binary classifiers can be exported")
    trees = []
    for (pred,) in model._predictors:
        nd = pred.nodes
        if nd["is_categorical"].any():
            raise ValueError("categorical splits are not supported")
        trees.append(
            dict(
                feature=nd["feature_idx"].tolist(),
                threshold=nd["num_threshold"].tolist(),
                missing_left=nd["missing_go_to_left"].astype(int).tolist(),
                left=nd["left"].tolist(),
                right=nd["right"].tolist(),
                is_leaf=nd["is_leaf"].astype(int).tolist(),
                value=nd["value"].tolist(),
            )
        )
    return dict(
        baseline=float(np.asarray(model._baseline_prediction).ravel()[0]),
        n_features=int(model.n_features_in_),
        link="sigmoid",
        trees=trees,
    )


# ----------------------------------------------------------------------------- bundle
def assets_dir_for_checkpoint(ckpt_path: str) -> str:
    """The partial-gene asset directory of a checkpoint: ``<ckpt stem>.partial/`` next to it (holding ``v3_bundle.json`` +
    ``v3_hexamer.bin``), the layout ``predict --partial-genes`` / ``deploy`` look for and ``tune-partial`` writes."""
    return os.path.splitext(ckpt_path)[0] + ASSETS_DIR_SUFFIX


def bundle_path_for_checkpoint(ckpt_path: str) -> str:
    """``<ckpt stem>.partial/v3_bundle.json``. The hexamer table is named inside the bundle and resolved relative
    to the bundle's directory."""
    return os.path.join(assets_dir_for_checkpoint(ckpt_path), DEFAULT_BUNDLE_NAME)


class PartialGeneBundle:
    """A loaded, verified partial-gene bundle.

    Attributes: ``params`` (dict), ``length_edges`` (list, last bin open-ended), ``thr_bins`` (5 floats),
    ``constants``, ``codons``, ``features``, ``f5`` / ``f3`` / ``ff`` (:class:`Forest`), ``hex`` (:class:`HexTable`),
    ``base_model``, ``path`` / ``hex_path``, ``sha256`` / ``hex_sha256``.
    """

    def __init__(
        self,
        d: Dict[str, Any],
        hex_table: HexTable,
        path: Optional[str] = None,
        hex_path: Optional[str] = None,
        sha256: Optional[str] = None,
        hex_sha256: Optional[str] = None,
    ):
        if d.get("format") != BUNDLE_FORMAT:
            raise ValueError(f"not a partial-gene bundle (format={d.get('format')!r})")
        if int(d.get("version", -1)) != BUNDLE_VERSION:
            raise ValueError(
                f"unsupported partial-gene bundle version {d.get('version')!r} (expected {BUNDLE_VERSION})"
            )
        if int(d.get("hexamer_scale_log2", HEX_SCALE_LOG2)) != HEX_SCALE_LOG2:
            raise ValueError("hexamer_scale_log2 mismatch")
        self.d = d
        self.params = dict(d["params"])
        self.length_edges = [int(x) for x in d["length_edges"]]
        self.thr_bins = [float(x) for x in d["length_thresholds"]]
        if len(self.thr_bins) != len(self.length_edges):
            raise ValueError("length_thresholds / length_edges size mismatch")
        self.constants = dict(d.get("constants", {}))
        self.codons = d.get("codons", {})
        self.features = d.get("features", {})
        self.base_model = d.get("base_model")
        self.f5 = Forest(d["models"]["open5"])
        self.f3 = Forest(d["models"]["open3"])
        self.ff = Forest(d["models"]["both_open"])
        self.hex = hex_table
        self.path, self.hex_path = path, hex_path
        self.sha256, self.hex_sha256 = sha256, hex_sha256
        self._check_constants()

    def _check_constants(self) -> None:
        from . import core  # local: avoid an import cycle at module load

        expect = dict(
            MINLEN=core.MINLEN,
            MIN_INSIDE=core.MIN_INSIDE,
            OVL_COMP=core.OVL_COMP,
            WIS_BUDGET=core.WIS_BUDGET,
            NO_ROW_SCORE=core.NO_ROW_SCORE,
            NO_ROW_RELPOS=core.NO_ROW_RELPOS,
            N_START_MIN_DIST=core.N_START_MIN_DIST,
        )
        for k, v in expect.items():
            if k in self.constants and self.constants[k] != v:
                raise ValueError(f"bundle constant {k}={self.constants[k]} differs from this implementation ({v})")
        for key, names in (("open5", core.F5_NAMES), ("open3", core.F3_NAMES), ("both_open", core.FF_NAMES)):
            if key in self.features and list(self.features[key]) != list(names):
                raise ValueError(f"bundle feature order for {key} differs from this implementation")
        for f, names in ((self.f5, core.F5_NAMES), (self.f3, core.F3_NAMES), (self.ff, core.FF_NAMES)):
            if f.n_features != len(names):
                raise ValueError("forest n_features does not match the feature vector")

    @classmethod
    def load(cls, path: str, hex_path: Optional[str] = None, verify: bool = True) -> "PartialGeneBundle":
        """Load ``v3_bundle.json`` (+ the hexamer table it names, relative to its directory, unless ``hex_path``).
        With ``verify`` the hexamer file's sha256 must equal the bundle's ``hexamer_table_sha256``."""
        with open(path) as fh:
            d = json.load(fh)
        hp = hex_path or os.path.join(os.path.dirname(os.path.abspath(path)), d.get("hexamer_table", DEFAULT_HEX_NAME))
        hsha = sha256_file(hp)
        want = d.get("hexamer_table_sha256")
        if verify and want and want != hsha:
            raise ValueError(f"hexamer table {hp} sha256 {hsha} != bundle's {want}")
        return cls(d, HexTable.load(hp), path=path, hex_path=hp, sha256=sha256_file(path), hex_sha256=hsha)

    def info(self) -> Dict[str, Any]:
        """Provenance block for a sidecar / output header (asset hashes + versions + params)."""
        return dict(
            format=BUNDLE_FORMAT,
            version=BUNDLE_VERSION,
            base_model=self.base_model,
            bundle=os.path.basename(self.path) if self.path else None,
            bundle_sha256=self.sha256,
            hexamer_table=os.path.basename(self.hex_path) if self.hex_path else None,
            hexamer_table_sha256=self.hex_sha256,
            params=dict(self.params),
        )

    def supports_table(self, table: int) -> bool:
        """Partial genes run for the genetic codes the bundle lists and the codon-table module knows, and for table 15:
        bundles made before it was supported do not list it, and only its stop codons differ (tested on fragments)."""
        from gene_finder.codon_table import PROKARYOTIC_TABLES

        stops = self.codons.get("stops")
        listed = True if not stops else str(int(table)) in stops or int(table) == 15
        return listed and int(table) in PROKARYOTIC_TABLES

    def check_length_thresholds(self, bins: Sequence, tol: float = 0.0) -> bool:
        """True iff the engine's length-threshold bins (``[(max_len, thr), ...]`` as in
        ``InferenceConfig.length_threshold_bins``, or a plain list of 5 thresholds) equal the bundle's: the
        thresholds, and for ``(max_len, thr)`` bins also the edges (bin i ends at ``length_edges[i + 1]``, the last
        bin open-ended, ``max_len`` None). The bundle was fitted with these base bins; any other set means the bundle
        does not belong to this model."""
        vals: List[float] = [float(b[1]) if isinstance(b, (tuple, list)) else float(b) for b in bins]
        ok = len(vals) == len(self.thr_bins) and all(abs(a - b) <= tol for a, b in zip(vals, self.thr_bins))
        if ok:
            ends = list(self.length_edges[1:]) + [None]
            got = [b[0] for b in bins if isinstance(b, (tuple, list))]
            want = [e for b, e in zip(bins, ends) if isinstance(b, (tuple, list))]
            if got != want:
                logger.warning(
                    "partial-gene bundle length-bin edges %s (bin max_len %s) differ from the model's bins %s: the bundle was "
                    "fitted for another binning; refit it with `gene-finder tune-partial`",
                    self.length_edges,
                    ends,
                    list(bins),
                )
                return False
        if not ok:
            logger.warning(
                "partial-gene bundle length thresholds %s differ from the model's %s: the bundle was fitted for "
                "another model; refit it with `gene-finder tune-partial`",
                self.thr_bins,
                vals,
            )
        return ok


def write_bundle(path: str, bundle: Dict[str, Any]) -> str:
    """Write a bundle dict as plain JSON (Python's shortest round-trip float repr; no NaN/Infinity). Returns sha256."""
    with open(path, "w") as fh:
        json.dump(bundle, fh, allow_nan=False)
    return sha256_file(path)
