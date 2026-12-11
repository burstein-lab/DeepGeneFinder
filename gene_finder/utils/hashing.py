"""File hashing shared by the deploy, regression, partial-gene and benchmark-cache code."""

import gzip
import hashlib
from os import PathLike
from typing import Union

__all__ = ["sha256_file"]

_BLOCK = 1 << 20


def sha256_file(path: Union[str, PathLike], decompress: bool = False) -> str:
    """Hex sha256 of a file's bytes, read in 1 MiB blocks. ``decompress``: hash the gunzipped content."""
    h = hashlib.sha256()
    with (gzip.open if decompress else open)(path, "rb") as fh:
        for block in iter(lambda: fh.read(_BLOCK), b""):
            h.update(block)
    return h.hexdigest()
