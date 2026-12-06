"""Fetch official paper benchmark datasets via hf-mirror for leak checks and eval."""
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

import json
import os
import sys

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HTTPS_PROXY"] = ""
os.environ["HTTP_PROXY"] = ""

from datasets import load_dataset

OUT = str(ROOT / "data" / "benches")
os.makedirs(OUT, exist_ok=True)

JOBS = [
    ("gsm8k", dict(path="openai/gsm8k", name="main", split="test"), "question"),
    ("math500", dict(path="HuggingFaceH4/MATH-500", split="test"), "problem"),
    ("humanevalplus", dict(path="evalplus/humanevalplus", split="test"), "prompt"),
    ("mbppplus", dict(path="evalplus/mbppplus", split="test"), "prompt"),
]

for name, kw, qfield in JOBS:
    print(f"[bench] loading {name} ...", flush=True)
    try:
        ds = load_dataset(**kw)
        rows = []
        for i, row in enumerate(ds):
            row = dict(row)
            q = row.get(qfield, "")
            rows.append({"id": str(row.get("task_id", i)), "question": q})
        p = os.path.join(OUT, f"{name}.jsonl")
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[bench] {name}: {len(rows)} rows -> {p}", flush=True)
    except Exception as e:
        print(f"[bench] {name} FAILED: {type(e).__name__}: {e}", flush=True)
print("[bench] done", flush=True)
