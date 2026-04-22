"""
Runs the real trainer in the repo parent folder (objectdetectorr/train_custom_yolo.py).

Usage from this directory:
    python train_custom_yolo.py --epochs 30
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

def main() -> None:
    root = Path(__file__).resolve().parents[1]
    script = root / "train_custom_yolo.py"
    if not script.is_file():
        print(f"ERROR: Expected trainer at {script}")
        sys.exit(1)
    cmd = [sys.executable, str(script), *sys.argv[1:]]
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
