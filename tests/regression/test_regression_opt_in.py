"""Thin opt-in unittest wrapper around ``gene-finder regression`` (the suite is a CLI, not a unit test).

Skipped unless ``DGF_REGRESSION=1``, so ``python -m unittest discover -s tests`` stays fast and data-free:

    DGF_REGRESSION=1 python -m unittest -v tests.regression.test_regression_opt_in              # --quick
    DGF_REGRESSION=1 DGF_REGRESSION_TIER=full python -m unittest -v tests.regression.test_regression_opt_in
    DGF_REGRESSION=1 DGF_REGRESSION_RUNTIME=1 python -m unittest -v tests.regression.test_regression_opt_in
"""

import os
import unittest


@unittest.skipUnless(os.environ.get("DGF_REGRESSION") == "1", "regression suite is opt-in: set DGF_REGRESSION=1")
class RegressionSuite(unittest.TestCase):
    def test_regression_tier(self):
        from gene_finder.evaluation.regression import cli

        tier = os.environ.get("DGF_REGRESSION_TIER", "quick")
        argv = [f"--{tier}"]
        if os.environ.get("DGF_REGRESSION_RUNTIME") == "1":
            argv.append("--runtime")
        self.assertEqual(cli.main(argv), 0, f"gene-finder regression {' '.join(argv)} failed (see the table above)")


if __name__ == "__main__":
    unittest.main()
