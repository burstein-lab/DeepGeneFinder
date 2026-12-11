"""Export Plotly figures to standalone image files.

Used by the training and inference reports when
``--export-graphs`` is enabled.  Requires the ``kaleido`` package for static image export.
"""

import logging
import os
from typing import Dict, Optional

logger = logging.getLogger(__name__)
logging.getLogger("kaleido").setLevel(logging.ERROR)
logging.getLogger("kaleido.kaleido").setLevel(logging.ERROR)

# kaleido uses a non-standard ``debug2`` log level that may not exist on
# the stdlib Logger.  Patch it in so ``fig.write_image`` doesn't crash.
if not hasattr(logging.Logger, "debug2"):
    logging.addLevelName(9, "DEBUG2")
    logging.Logger.debug2 = lambda self, msg, *a, **kw: self.log(9, msg, *a, **kw)

# Default width of exported figures (px).
DEFAULT_EXPORT_WIDTH = 800


def save_figures(
    figures: Dict[str, object],
    output_dir: str,
    report_prefix: str = "",
    subdirectory: str = "figures",
    width: int = DEFAULT_EXPORT_WIDTH,
    fmt: str = "png",
) -> Optional[str]:
    """Save each figure to its own image file under ``output_dir/subdirectory``.

    ``figures`` maps ``{name: go.Figure}`` (``None`` values are skipped). ``report_prefix``
    namespaces filenames so reports sharing a directory don't collide (``"training"``,
    ``"inference"``). ``fmt`` is any format kaleido supports (``"png"`` default, or ``"pdf"``/
    ``"svg"`` for vector output). Returns the figures directory, or ``None`` if nothing saved.
    """
    import plotly.graph_objects as go

    figs_dir = os.path.join(output_dir, subdirectory)
    saved = 0

    for name, fig in figures.items():
        if fig is None:
            continue
        if not isinstance(fig, go.Figure):
            logger.warning("Skipping %s: not a Plotly Figure (got %s)", name, type(fig).__name__)
            continue

        os.makedirs(figs_dir, exist_ok=True)
        filename = f"{report_prefix}_{name}.{fmt}" if report_prefix else f"{name}.{fmt}"
        filepath = os.path.join(figs_dir, filename)
        try:
            fig_height = fig.layout.height or 400
            fig.write_image(filepath, format=fmt, width=width, height=fig_height)
            saved += 1
        except Exception as e:
            logger.warning("Failed to export %s: %s", filename, e)

    if saved:
        logger.info("Exported %d figures to %s", saved, figs_dir)
        return figs_dir
    return None
