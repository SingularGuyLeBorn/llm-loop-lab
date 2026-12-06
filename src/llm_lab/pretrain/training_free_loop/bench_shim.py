"""Offline `load_dataset` shim backed by locally downloaded parquet files."""
from __future__ import annotations

# --- project root (self-locating; no drive-letter literals) -------------
from pathlib import Path as _Path
import sys as _sys
for _q in _Path(__file__).resolve().parents:
    if (_q / "pyproject.toml").is_file():
        ROOT = _q
        if str(_q / "src") not in _sys.path:
            _sys.path.insert(0, str(_q / "src"))
        break
else:
    raise RuntimeError("project root (pyproject.toml) not found")

import os

from datasets import DatasetDict, load_dataset as _hf_load

DROOT = str(ROOT / "data" / "raw_datasets")

# (repo, config) -> {split: relative parquet path}
MAP = {
    ("allenai/ai2_arc", "ARC-Challenge"): {
        "train": "ARC-Challenge__train-00000-of-00001.parquet",
        "test": "ARC-Challenge__test-00000-of-00001.parquet",
        "validation": "ARC-Challenge__validation-00000-of-00001.parquet",
    },
    ("allenai/openbookqa", "main"): {
        "train": "main__train-00000-of-00001.parquet",
        "test": "main__test-00000-of-00001.parquet",
        "validation": "main__validation-00000-of-00001.parquet",
    },
    ("allenai/hellaswag", None): {
        "train": "data__train-00000-of-00001.parquet",
        "test": "data__test-00000-of-00001.parquet",
        "validation": "data__validation-00000-of-00001.parquet",
    },
    ("allenai/winogrande", "winogrande_xl"): {
        "train": "winogrande_xl__train-00000-of-00001.parquet",
        "test": "winogrande_xl__test-00000-of-00001.parquet",
        "validation": "winogrande_xl__validation-00000-of-00001.parquet",
    },
}


def load_dataset(repo, name=None, split=None, **kwargs):
    repo_dir = repo.replace("/", "--")
    key = (repo, name)
    if key not in MAP:
        # fall back to the real loader (cached datasets still work offline)
        return _hf_load(repo, name, split=split, **kwargs)
    files = {s: os.path.join(DROOT, repo_dir, p) for s, p in MAP[key].items()}
    dsd = DatasetDict({s: _hf_load("parquet", data_files=f)["train"] for s, f in files.items()})
    if split is None:
        return dsd
    return dsd[split]


def install():
    """Patch evaluation.public_eval so bench cases come from local parquet."""
    import evaluation.public_eval as pe
    pe._require_datasets = lambda: load_dataset
    return pe

