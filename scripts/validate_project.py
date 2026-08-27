#!/usr/bin/env python
from __future__ import annotations

import compileall
import subprocess
import sys
from pathlib import Path

from abcgsv.utils import project_root


def main() -> None:
    root = project_root()
    if not compileall.compile_dir(root, quiet=1):
        raise SystemExit("Python compilation failed")
    subprocess.run([sys.executable, "-m", "pytest", "-q", str(root / "tests")], check=True)
    subprocess.run([sys.executable, str(root / "scripts" / "smoke_test.py")], check=True)
    print("PROJECT_VALIDATION_PASSED")


if __name__ == "__main__":
    main()
