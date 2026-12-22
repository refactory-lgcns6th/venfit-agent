"""Run the same checks locally and in CI, stopping at the first failure."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    for args in (
        ("ruff", "check", "."),
        ("ruff", "format", "--check", "."),
        ("pytest", "-q", "-rs"),
    ):
        print("+ python -m", *args, flush=True)
        result = subprocess.run([sys.executable, "-m", *args], cwd=ROOT)
        if result.returncode:
            sys.exit(result.returncode)
