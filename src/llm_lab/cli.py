"""Thin CLI dispatchers for the three public command families."""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

TRAIN = {
    "soup": "llm_lab.posttrain.sft.soup_driver",
    "stage5": "llm_lab.posttrain.sft.stage5_driver",
    "pjit": "llm_lab.orchestration.run_pjit_now",
    "queue": "llm_lab.orchestration.master_gpu_chain",
    "stage4": "llm_lab.posttrain.rl.stage4_driver",
}
EVAL = {
    "stage1": "llm_lab.eval.baselines.stage1",
    "stage2": "llm_lab.eval.baselines.stage2",
}
DOWNLOAD = {
    "minicpm": "llm_lab.data.download.download_minicpm",
    "bench": "llm_lab.data.download.fetch_benches",
    "verify": "llm_lab.data.download.verify_sha",
}


def _run(table: dict[str, str], argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("target", choices=sorted(table))
    a, rest = ap.parse_known_args(argv)
    sys.argv = [a.target] + rest
    importlib.import_module(table[a.target]).main()


def train_main(argv: list[str] | None = None) -> None:
    _run(TRAIN, argv)


def eval_main(argv: list[str] | None = None) -> None:
    _run(EVAL, argv)


def download_main(argv: list[str] | None = None) -> None:
    _run(DOWNLOAD, argv)
