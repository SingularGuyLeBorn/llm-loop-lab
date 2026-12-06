"""Thin launcher for the Stage-4 GRPO/GSPO driver (see llm_lab.posttrain.rl)."""
from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from llm_lab.posttrain.rl.stage4_driver import main  # noqa: E402

if __name__ == "__main__":
    main()
