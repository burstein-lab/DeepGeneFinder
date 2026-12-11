#!/usr/bin/env python3
"""Run an opt-in ctest: ``run_opt_in.py VAR -- cmd ...`` runs cmd only when $VAR is 1, else exits 77 (ctest
SKIP_RETURN_CODE: reported as skipped)."""

import os
import subprocess
import sys

if __name__ == "__main__":
    if len(sys.argv) < 4 or sys.argv[2] != "--":
        sys.exit("usage: run_opt_in.py VAR -- cmd ...")
    var = sys.argv[1]
    if os.environ.get(var) != "1":
        print(f"skipped (opt-in: set {var}=1)")
        sys.exit(77)
    sys.exit(subprocess.call(sys.argv[3:]))
