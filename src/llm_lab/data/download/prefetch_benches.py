"""Prefetch the remaining official public_eval datasets (network, CPU only)."""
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

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ.pop("HF_HUB_OFFLINE", None)

from datasets import load_dataset

TARGETS = [
    ("allenai/ai2_arc", "ARC-Challenge"),
    ("allenai/openbookqa", "main"),
    ("allenai/hellaswag", None),
    ("allenai/winogrande", "winogrande_xl"),
    ("apple/GSM-Symbolic", "main"),
]

for repo, name in TARGETS:
    try:
        if name:
            ds = load_dataset(repo, name)
        else:
            ds = load_dataset(repo)
        sizes = {k: len(v) for k, v in ds.items()}
        print(f"[ok] {repo} {name or ''} {sizes}", flush=True)
    except Exception as e:
        print(f"[fail] {repo} {name or ''}: {type(e).__name__}: {e}", flush=True)

# BBH subtasks used by public_eval
import sys
sys.path.insert(0, str(ROOT / "repos" / "Recurloop"))
try:
    from evaluation.public_eval import BBH_SUBTASKS
except Exception:
    BBH_SUBTASKS = []
print(f"[bbh] {len(BBH_SUBTASKS)} subtasks", flush=True)
for sub in BBH_SUBTASKS:
    try:
        ds = load_dataset("lukaemon/bbh", sub, split="test")
        print(f"[ok] bbh/{sub} {len(ds)}", flush=True)
    except Exception as e:
        print(f"[fail] bbh/{sub}: {type(e).__name__}: {e}", flush=True)

print("[prefetch] DONE", flush=True)
