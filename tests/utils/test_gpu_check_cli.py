"""`check-gpu --help` prints usage and exits 0 without running the diagnostic."""

import contextlib
import io
import unittest
from unittest.mock import patch

from gene_finder.utils import gpu_check


class CheckGpuHelpTests(unittest.TestCase):
    def test_help_does_not_run_the_diagnostic(self):
        out = io.StringIO()
        with patch.object(gpu_check, "check_gpu") as diag, contextlib.redirect_stdout(out):
            with self.assertRaises(SystemExit) as cm:
                gpu_check.main(["--help"])
        self.assertEqual(cm.exception.code, 0)
        self.assertIn("usage:", out.getvalue())
        diag.assert_not_called()


if __name__ == "__main__":
    unittest.main()
