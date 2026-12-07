#!/usr/bin/env python
"""Generate the research report from completed runs."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eval_awareness.cli import report_main

if __name__ == "__main__":
    raise SystemExit(report_main())
