"""Fetch official bench datasets as parquet (hf-mirror), bypassing datasets' API calls."""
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

import json
import os
import subprocess
import sys

MIRROR = "https://hf-mirror.com"
OUT = str(ROOT / "data" / "raw_datasets")

REPOS = [
    "allenai/ai2_arc",
    "allenai/openbookqa",
    "allenai/hellaswag",
    "allenai/winogrande",
    "apple/GSM-Symbolic",
]


def tree(repo: str):
    url = f"{MIRROR}/api/datasets/{repo}/tree/main?recursive=true"
    raw = subprocess.check_output(["curl.exe", "-sL", "--max-time", "60", url])
    return json.loads(raw.decode("utf-8"))


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    for repo in REPOS:
        try:
            items = tree(repo)
        except Exception as e:
            print(f"[fail-tree] {repo}: {e}", flush=True)
            continue
        files = [it["path"] for it in items if it.get("type") == "file" and it["path"].endswith(".parquet")]
        print(f"[tree] {repo}: {len(files)} parquet files", flush=True)
        for path in files:
            dst = os.path.join(OUT, repo.replace("/", "--"), path.replace("/", "__"))
            if os.path.exists(dst) and os.path.getsize(dst) > 0:
                print(f"  [skip] {path}", flush=True)
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            url = f"{MIRROR}/datasets/{repo}/resolve/main/{path}"
            rc = subprocess.call(["curl.exe", "-sL", "--retry", "3", "--max-time", "600",
                                  "-o", dst, url])
            size = os.path.getsize(dst) if os.path.exists(dst) else 0
            print(f"  [{'ok' if rc == 0 and size > 0 else 'fail'}] {path} {size/1e6:.1f} MB", flush=True)
    print("[fetch] DONE", flush=True)


if __name__ == "__main__":
    main()
