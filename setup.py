"""Package list and PyPI description; all other metadata is in pyproject.toml.

The shipped models are inside the package as ``gene_finder._model``, read from ``models/genemodel/`` (the path the
C++ engine, Docker and the docs use), so ``pip install`` gives a working ``gene-finder predict`` (and
``--model <preset>``) with no ``--ckpt`` and no download. A clone has the default model; the release workflow fetches
the six speed presets from Zenodo before it builds.
"""

import re
from pathlib import Path

from setuptools import find_packages, setup

ROOT = Path(__file__).resolve().parent
RELATIVE_LINK = re.compile(r"\]\((?!https?://|#)([^)\s]+)\)")
RELATIVE_ATTR = re.compile(r'\b(href|src|srcset)="(?!https?://|#)([^"]+)"')
IMAGE = (".png", ".jpg", ".jpeg", ".gif", ".svg")


def pypi_readme():
    """README.md with its relative links pointing at the files on GitHub at tag ``v<version>`` (images: raw files)."""
    meta = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    version = re.search(r'^version = "([^"]+)"', meta, re.M).group(1)
    repo = re.search(r'^Homepage = "https://github\.com/([^"]+)"', meta, re.M).group(1)
    blob = f"https://github.com/{repo}/blob/v{version}/"
    raw = f"https://raw.githubusercontent.com/{repo}/v{version}/"

    def url(target):
        return (raw if target.lower().endswith(IMAGE) else blob) + target

    text = RELATIVE_LINK.sub(lambda m: f"]({url(m.group(1))})", (ROOT / "README.md").read_text(encoding="utf-8"))
    return RELATIVE_ATTR.sub(lambda m: f'{m.group(1)}="{url(m.group(2))}"', text)


if __name__ == "__main__":
    setup(
        packages=find_packages(include=["gene_finder*"]) + ["gene_finder._model"],
        package_dir={"gene_finder._model": "models/genemodel"},
        long_description=pypi_readme(),
        long_description_content_type="text/markdown",
    )
