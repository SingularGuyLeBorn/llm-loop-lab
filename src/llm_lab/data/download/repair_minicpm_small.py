#!/usr/bin/env python
"""Fill in missing non-weight files (config/tokenizer/code) for downloaded repos."""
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
import urllib.parse

MIRROR = "https://hf-mirror.com"
API = MIRROR + "/api/models/{}/tree/main"
RAW = MIRROR + "/{}/resolve/main/{}"
MROOT = str(ROOT / "models")
MAX = 30_000_000


def tree(repo: str):
    raw = subprocess.check_output(
        ["curl.exe", "-sL", "--retry", "2", "--max-time", "60", API.format(repo)],
        text=True, encoding="utf-8",
    )
    return json.loads(raw)


def main() -> None:
    base = os.path.join(MROOT, "base", "openbmb")
    targets = []
    for series in sorted(os.listdir(base)) if os.path.isdir(base) else []:
        sdir = os.path.join(base, series)
        if not os.path.isdir(sdir):
            continue
        for name in sorted(os.listdir(sdir)):
            mdir = os.path.join(sdir, name)
            if os.path.isdir(mdir):
                targets.append((f"openbmb/{name}", mdir))
    total = 0
    for label, out_dir in targets:
        repo = label
        try:
            entries = tree(repo)
        except Exception as exc:  # noqa: BLE001
            print(f"[skip] {repo}: {exc}")
            continue
        got = 0
        for e in entries:
            if e.get("type") != "file":
                continue
            p = e["path"]
            size = e.get("size") or 0
            if p.lower().endswith((".safetensors", ".bin", ".gguf", ".onnx")):
                continue
            if size > MAX or "/" in p:
                continue
            out = os.path.join(out_dir, p)
            if os.path.exists(out) and os.path.getsize(out) == size:
                continue
            subprocess.call(["curl.exe", "-sL", "--retry", "2", "--max-time", "120",
                             "-o", out, RAW.format(repo, urllib.parse.quote(p))])
            if os.path.exists(out):
                got += 1
                total += 1
        print(f"[ok] {repo}: +{got} small files")
    print(f"total repaired: {total}")


if __name__ == "__main__":
    main()
