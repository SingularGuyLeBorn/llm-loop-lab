#!/usr/bin/env python
"""Thin launcher: `python scripts/eval.py <target> [module args]`."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_lab.cli import eval_main  # noqa: E402

if __name__ == "__main__":
    eval_main()
