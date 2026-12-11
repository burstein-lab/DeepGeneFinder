#!/usr/bin/env python
"""Publish ``wiki/`` to the repository's GitHub Wiki.

``wiki/`` in this repository is the source of the documentation: it is versioned with the code, and its links work
when the files are read in the repository. A GitHub Wiki is a separate git repository (``<repo>.wiki.git``) whose
pages link to each other by page name, so this script writes a converted copy of every page:

* a link to another page, ``Model-Card.md#speed``, becomes ``Model-Card#speed``;
* a link to a repository file, ``../scripts/data/genome_sets/eval_98.tsv``, becomes an absolute link to that file at
  the release tag, ``https://github.com/OWNER/REPO/blob/v0.2.4/scripts/data/genome_sets/eval_98.tsv``;
* web links and same-page anchors are kept.

Every link is checked first: the target page or file must exist, and so must its ``#anchor``. Any other relative
link (an image, a path outside the repository) is an error, so nothing is published with a broken link. Code blocks
are copied unchanged.

Publishing a release (GitHub creates ``<repo>.wiki.git`` only after the first wiki page has been made in the web
interface; any text, it is replaced):

    git clone https://github.com/OWNER/REPO.wiki.git /tmp/REPO.wiki
    python scripts/publish_wiki.py --repo OWNER/REPO --out /tmp/REPO.wiki --prune
    cd /tmp/REPO.wiki && git add -A && git commit -m "Docs for v0.2.4" && git push

``--ref`` (default ``v`` + the version in pyproject.toml) is the tag or branch the file links point to; push that tag
before the wiki. ``--prune`` deletes the ``.md`` files in ``--out`` that are no longer pages (renamed or removed
pages); other files there are left alone. ``--check`` only validates the links and writes nothing.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WIKI = REPO_ROOT / "wiki"
LINK = re.compile(r"(!?)\[([^\]]*)\]\(([^)\s]+)\)")
PAGE_LINK = re.compile(r"^([A-Za-z0-9_-]+)\.md(#.*)?$")
REPO_LINK = re.compile(r"^\.\./([^#]+)(#.*)?$")
HEADING = re.compile(r"^#{1,6}\s+(.*?)\s*#*\s*$")
FENCE = re.compile(r"^\s*(```|~~~)")


def slug(heading: str) -> str:
    """GitHub's anchor for a heading: link text only, lower case, only word characters, hyphens and spaces kept,
    spaces as hyphens."""
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading).strip().lower()
    return re.sub(r"[^\w\- ]", "", text).replace(" ", "-")


def anchors(text: str) -> set[str]:
    """The anchors of a Markdown file's headings (outside code blocks); a repeated heading gets ``-1``, ``-2``, ..."""
    seen: dict[str, int] = {}
    out = set()
    fenced = False
    for line in text.splitlines():
        if FENCE.match(line):
            fenced = not fenced
            continue
        m = None if fenced else HEADING.match(line)
        if m:
            s = slug(m.group(1))
            n = seen.get(s, 0)
            seen[s] = n + 1
            out.add(s if n == 0 else f"{s}-{n}")
    return out


def default_ref() -> str:
    m = re.search(r'^version\s*=\s*"([^"]+)"', (REPO_ROOT / "pyproject.toml").read_text(), re.M)
    if not m:
        raise SystemExit("no version in pyproject.toml; pass --ref")
    return "v" + m.group(1)


def convert(name: str, text: str, pages: dict[str, str], repo: str, ref: str, root: Path) -> tuple[str, list[str]]:
    """The wiki form of page ``name`` and the list of its broken links."""
    errors: list[str] = []
    own = anchors(text)
    file_anchors: dict[Path, set[str]] = {}

    def check_anchor(frag: str | None, available: set[str], where: str) -> None:
        if frag and frag[1:] not in available:
            errors.append(f"{name}: no anchor {frag} in {where}")

    def rewrite(m: re.Match) -> str:
        bang, label, target = m.groups()
        if re.match(r"^[a-z][a-z0-9+.-]*:", target):  # http(s):, mailto:, ...
            return m.group(0)
        if target.startswith("#"):
            check_anchor(target, own, name)
            return m.group(0)
        page = PAGE_LINK.match(target)
        if page and not bang:
            stem, frag = page.group(1), page.group(2)
            if stem not in pages:
                errors.append(f"{name}: no page {stem}.md")
                return m.group(0)
            check_anchor(frag, anchors(pages[stem]), f"{stem}.md")
            return f"[{label}]({stem}{frag or ''})"
        repo_file = REPO_LINK.match(target)
        if repo_file and not bang:
            rel, frag = repo_file.group(1), repo_file.group(2)
            path = (root / rel).resolve()
            if root.resolve() not in path.parents or not path.exists():
                errors.append(f"{name}: no repository file {rel}")
                return m.group(0)
            if frag and path.suffix == ".md":
                if path not in file_anchors:
                    file_anchors[path] = anchors(path.read_text(encoding="utf-8"))
                check_anchor(frag, file_anchors[path], rel)
            kind = "tree" if path.is_dir() else "blob"
            rel_path = path.relative_to(root.resolve()).as_posix()
            return f"[{label}](https://github.com/{repo}/{kind}/{ref}/{rel_path}{frag or ''})"
        errors.append(f"{name}: cannot convert link {target}")
        return m.group(0)

    # convert each run of lines outside code blocks as one piece: a link's text may wrap onto the next line
    out, prose = [], []
    fenced = False
    for line in text.splitlines(keepends=True):
        if FENCE.match(line):
            out.append(LINK.sub(rewrite, "".join(prose)))
            prose = []
            fenced = not fenced
            out.append(line)
        elif fenced:
            out.append(line)
        else:
            prose.append(line)
    out.append(LINK.sub(rewrite, "".join(prose)))
    return "".join(out), errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], epilog="See the module docstring for the steps.")
    ap.add_argument("--repo", required=True, help="GitHub OWNER/REPO of the code repository")
    ap.add_argument(
        "--ref", default=None, help="tag or branch the repository-file links point to (default: v<version>)"
    )
    ap.add_argument("--out", type=Path, help="output directory: a clone of <repo>.wiki.git")
    ap.add_argument("--prune", action="store_true", help="delete .md files in --out that are no longer pages")
    ap.add_argument("--check", action="store_true", help="only check the links; write nothing")
    ap.add_argument("--wiki", type=Path, default=WIKI, help=argparse.SUPPRESS)  # tests
    ap.add_argument("--root", type=Path, default=REPO_ROOT, help=argparse.SUPPRESS)  # tests
    args = ap.parse_args(argv)
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", args.repo):
        ap.error(f"--repo must be OWNER/REPO, not {args.repo!r}")
    if not args.check and args.out is None:
        ap.error("--out is required (or --check)")
    if args.out is not None and args.out.resolve() == args.wiki.resolve():
        ap.error("--out must not be the wiki source directory")
    ref = args.ref or default_ref()

    pages = {p.stem: p.read_text(encoding="utf-8") for p in sorted(args.wiki.glob("*.md"))}
    if "Home" not in pages:
        print(f"no Home.md in {args.wiki}", file=sys.stderr)
        return 1
    converted, errors = {}, []
    for name, text in pages.items():
        converted[name], errs = convert(name, text, pages, args.repo, ref, args.root)
        errors += errs
    if errors:
        print("\n".join(errors), file=sys.stderr)
        print(f"{len(errors)} broken link(s); nothing written", file=sys.stderr)
        return 1
    if args.check:
        print(f"{len(pages)} pages, all links resolve")
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    removed = []
    if args.prune:
        for stale in sorted(args.out.glob("*.md")):
            if stale.stem not in pages:
                stale.unlink()
                removed.append(stale.name)
    for name, text in converted.items():
        (args.out / f"{name}.md").write_text(text, encoding="utf-8")
    print(
        f"wrote {len(converted)} pages to {args.out} (file links at {ref})"
        + (f"; removed {removed}" if removed else "")
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
