"""``scripts/publish_wiki.py``: every link of ``wiki/`` resolves, and the GitHub Wiki copy rewrites page links to page
names and repository-file links to absolute links at the release tag (no network, no git)."""

import contextlib
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "publish_wiki.py"


def _load():
    spec = importlib.util.spec_from_file_location("publish_wiki", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


W = _load()

HOME = """# Home

See [the card](Model-Card.md#speed), [the
readme](../README.md#citing), [a web page](https://example.org/x.md) and [this page](#home).

```text
[not a link](Missing.md)
```
"""
CARD = "# Model card\n\n## Speed\n\nBack [home](Home.md).\n"


class PublishWikiTests(unittest.TestCase):
    def run_main(self, *argv):
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            rc = W.main(list(argv))
        return rc, err.getvalue()

    def make_repo(self, root: Path, pages: dict):
        (root / "wiki").mkdir()
        (root / "README.md").write_text("# Tool\n\n## Citing\n", encoding="utf-8")
        for name, text in pages.items():
            (root / "wiki" / name).write_text(text, encoding="utf-8")

    def test_real_wiki_links_resolve(self):
        rc, err = self.run_main("--repo", "owner/repo", "--check")
        self.assertEqual(rc, 0, err)

    def test_converts_page_and_file_links(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.make_repo(root, {"Home.md": HOME, "Model-Card.md": CARD})
            out = root / "out"
            rc, err = self.run_main(
                "--repo", "o/r", "--ref", "v9", "--out", str(out), "--wiki", str(root / "wiki"), "--root", str(root)
            )
            self.assertEqual(rc, 0, err)
            home = (out / "Home.md").read_text(encoding="utf-8")
            self.assertIn("[the card](Model-Card#speed)", home)
            self.assertIn("[the\nreadme](https://github.com/o/r/blob/v9/README.md#citing)", home)
            self.assertIn("[a web page](https://example.org/x.md)", home)
            self.assertIn("[this page](#home)", home)
            self.assertIn("[not a link](Missing.md)", home)  # code blocks are copied unchanged
            self.assertIn("[home](Home)", (out / "Model-Card.md").read_text(encoding="utf-8"))

    def test_broken_links_write_nothing(self):
        for bad in ("[x](Missing.md)", "[x](Model-Card.md#nope)", "[x](../nope.txt)", "![x](images/a.png)"):
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                self.make_repo(root, {"Home.md": f"# Home\n\n{bad}\n", "Model-Card.md": CARD})
                out = root / "out"
                rc, err = self.run_main(
                    "--repo", "o/r", "--out", str(out), "--wiki", str(root / "wiki"), "--root", str(root)
                )
                self.assertEqual(rc, 1)
                self.assertIn("nothing written", err)
                self.assertFalse(out.exists())

    def test_prune_removes_only_stale_pages(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.make_repo(root, {"Home.md": "# Home\n", "Model-Card.md": CARD})
            out = root / "out"
            out.mkdir()
            (out / "Old-Page.md").write_text("old", encoding="utf-8")
            (out / "notes.txt").write_text("keep", encoding="utf-8")
            rc, err = self.run_main(
                "--repo", "o/r", "--out", str(out), "--prune", "--wiki", str(root / "wiki"), "--root", str(root)
            )
            self.assertEqual(rc, 0, err)
            self.assertEqual(sorted(p.name for p in out.iterdir()), ["Home.md", "Model-Card.md", "notes.txt"])

    def test_refuses_to_write_into_the_source(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            W.main(["--repo", "o/r", "--out", str(REPO / "wiki")])

    def test_slug_matches_github(self):
        self.assertEqual(
            W.slug("Results of the default model (`lean_cl1_edge`)"), "results-of-the-default-model-lean_cl1_edge"
        )
        self.assertEqual(
            W.slug("Deploying a model on a GPU: `gene-finder deploy`"), "deploying-a-model-on-a-gpu-gene-finder-deploy"
        )


if __name__ == "__main__":
    unittest.main()
