"""The PyPI description: README.md with its repository links made absolute at the release tag."""

import runpy
import unittest
from pathlib import Path

import gene_finder

ROOT = Path(__file__).resolve().parents[1]
SETUP = runpy.run_path(str(ROOT / "setup.py"), run_name="setup_py")
README = (ROOT / "README.md").read_text(encoding="utf-8")


def relative_targets(text):
    return SETUP["RELATIVE_LINK"].findall(text) + [t for _, t in SETUP["RELATIVE_ATTR"].findall(text)]


class PypiReadmeTest(unittest.TestCase):
    def test_every_relative_link_is_a_repository_file(self):
        targets = relative_targets(README)
        self.assertTrue(targets)
        for target in targets:
            self.assertTrue((ROOT / target.split("#")[0]).is_file(), target)

    def test_links_point_at_the_release_tag(self):
        text = SETUP["pypi_readme"]()
        self.assertEqual(relative_targets(text), [])
        repo, tag = "burstein-lab/DeepGeneFinder", f"v{gene_finder.__version__}"
        blob, raw = f"https://github.com/{repo}/blob/{tag}/", f"https://raw.githubusercontent.com/{repo}/{tag}/"
        self.assertIn(f"]({blob}wiki/Installation.md)", text)
        self.assertIn(f"]({raw}wiki/images/cami_f1_vs_throughput.png)", text)
        self.assertIn(f'src="{raw}wiki/images/dgf_logo.png"', text)
        self.assertIn(f'srcset="{raw}wiki/images/dgf_logo_dark.png"', text)
        self.assertIn(f'href="{blob}models/LICENSE.md"', text)
        self.assertEqual(text.replace(blob, "").replace(raw, ""), README)


if __name__ == "__main__":
    unittest.main()
