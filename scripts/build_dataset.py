#!/usr/bin/env python
"""Build the controlled paired prompt dataset."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eval_awareness.cli import build_dataset_main

if __name__ == "__main__":
    raise SystemExit(build_dataset_main())
