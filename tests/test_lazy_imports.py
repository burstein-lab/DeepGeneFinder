"""Tests for gene_finder._lazy_imports.make_lazy_getattr."""

import sys
import types
import unittest
from unittest.mock import patch

from gene_finder._lazy_imports import make_lazy_getattr

FAKE_PKG = "fake_test_pkg"


class TestMakeLazyGetattr(unittest.TestCase):
    def setUp(self):
        self.fake_pkg = types.ModuleType(FAKE_PKG)
        sys.modules[FAKE_PKG] = self.fake_pkg

        self.sub_alpha = types.ModuleType(f"{FAKE_PKG}.alpha")
        self.sub_alpha.foo = "alpha_foo_value"

        self.sub_beta = types.ModuleType(f"{FAKE_PKG}.beta")
        self.sub_beta.bar = "beta_bar_value"

        self.submodules = {
            "alpha": f"{FAKE_PKG}.alpha",
            "beta": f"{FAKE_PKG}.beta",
        }

    def tearDown(self):
        for key in list(sys.modules):
            if key.startswith(FAKE_PKG):
                del sys.modules[key]

    # -- Direct submodule access --

    def test_direct_submodule_access(self):
        getattr_fn = make_lazy_getattr(FAKE_PKG, self.submodules)
        with patch("importlib.import_module", return_value=self.sub_alpha) as mock_import:
            result = getattr_fn("alpha")
        mock_import.assert_called_once_with(f"{FAKE_PKG}.alpha")
        self.assertIs(result, self.sub_alpha)

    # -- Attribute lookup across submodules --

    def test_attribute_lookup_across_submodules(self):
        getattr_fn = make_lazy_getattr(FAKE_PKG, self.submodules)

        def fake_import(mod_path):
            if mod_path == f"{FAKE_PKG}.alpha":
                return self.sub_alpha
            if mod_path == f"{FAKE_PKG}.beta":
                return self.sub_beta
            raise ImportError(mod_path)

        with patch("importlib.import_module", side_effect=fake_import):
            result = getattr_fn("bar")
        self.assertEqual(result, "beta_bar_value")

    def test_attribute_found_on_first_submodule(self):
        getattr_fn = make_lazy_getattr(FAKE_PKG, self.submodules)

        def fake_import(mod_path):
            if mod_path == f"{FAKE_PKG}.alpha":
                return self.sub_alpha
            if mod_path == f"{FAKE_PKG}.beta":
                return self.sub_beta
            raise ImportError(mod_path)

        with patch("importlib.import_module", side_effect=fake_import) as mock_import:
            result = getattr_fn("foo")
        self.assertEqual(result, "alpha_foo_value")
        mock_import.assert_called_once_with(f"{FAKE_PKG}.alpha")

    # -- Missing attribute --

    def test_missing_attribute_raises_attribute_error(self):
        getattr_fn = make_lazy_getattr(FAKE_PKG, self.submodules)

        def fake_import(mod_path):
            if mod_path == f"{FAKE_PKG}.alpha":
                return self.sub_alpha
            if mod_path == f"{FAKE_PKG}.beta":
                return self.sub_beta
            raise ImportError(mod_path)

        with patch("importlib.import_module", side_effect=fake_import):
            with self.assertRaises(AttributeError) as ctx:
                getattr_fn("nonexistent")
        self.assertIn(FAKE_PKG, str(ctx.exception))
        self.assertIn("nonexistent", str(ctx.exception))

    # -- Caching --

    def test_caching_direct_submodule(self):
        getattr_fn = make_lazy_getattr(FAKE_PKG, self.submodules)
        with patch("importlib.import_module", return_value=self.sub_alpha):
            getattr_fn("alpha")
        self.assertIs(getattr(self.fake_pkg, "alpha"), self.sub_alpha)

    def test_caching_attribute_across_submodules(self):
        getattr_fn = make_lazy_getattr(FAKE_PKG, self.submodules)

        def fake_import(mod_path):
            if mod_path == f"{FAKE_PKG}.alpha":
                return self.sub_alpha
            if mod_path == f"{FAKE_PKG}.beta":
                return self.sub_beta
            raise ImportError(mod_path)

        with patch("importlib.import_module", side_effect=fake_import):
            getattr_fn("bar")
        self.assertEqual(getattr(self.fake_pkg, "bar"), "beta_bar_value")

    # -- swallow_import_errors=True --

    def test_swallow_import_errors_skips_broken_submodule(self):
        getattr_fn = make_lazy_getattr(FAKE_PKG, self.submodules, swallow_import_errors=True)

        def fake_import(mod_path):
            if mod_path == f"{FAKE_PKG}.alpha":
                raise ImportError("alpha is broken")
            if mod_path == f"{FAKE_PKG}.beta":
                return self.sub_beta
            raise ImportError(mod_path)

        with patch("importlib.import_module", side_effect=fake_import):
            result = getattr_fn("bar")
        self.assertEqual(result, "beta_bar_value")

    def test_swallow_all_broken_raises_attribute_error(self):
        getattr_fn = make_lazy_getattr(FAKE_PKG, self.submodules, swallow_import_errors=True)

        with patch("importlib.import_module", side_effect=ImportError("broken")):
            with self.assertRaises(AttributeError):
                getattr_fn("anything")

    def test_swallow_direct_submodule_still_raises_import_error(self):
        getattr_fn = make_lazy_getattr(FAKE_PKG, self.submodules, swallow_import_errors=True)
        with patch("importlib.import_module", side_effect=ImportError("broken")):
            with self.assertRaises(ImportError):
                getattr_fn("alpha")

    # -- swallow_import_errors=False (default) --

    def test_no_swallow_reraises_import_error(self):
        getattr_fn = make_lazy_getattr(FAKE_PKG, self.submodules)

        def fake_import(mod_path):
            if mod_path == f"{FAKE_PKG}.alpha":
                raise ImportError("alpha is broken")
            return self.sub_beta

        with patch("importlib.import_module", side_effect=fake_import):
            with self.assertRaises(ImportError):
                getattr_fn("bar")


if __name__ == "__main__":
    unittest.main()
