"""Thin launcher for the Stage-5 loop / depth driver."""
from pathlib import Path
import sys

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from llm_lab.pretrain.loop_arch.stage5_driver import main  # noqa: E402

if __name__ == "__main__":
    main()
