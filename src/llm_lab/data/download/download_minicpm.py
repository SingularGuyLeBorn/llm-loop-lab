#!/usr/bin/env python
"""Download the openbmb MiniCPM text-model family (full weights) from hf-mirror.

- Every file is SHA256-verified against the Hub LFS oid.
- Large weights go through scripts/download/download_multi.py (resumable parts, 32 conns).
- Small files (config/tokenizer/code) are fetched directly.
- Repos are processed in size order so the edge models land first.

Usage: python download_minicpm.py [phase]
  phase = small | mid | large | all   (default: small)
"""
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
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request

MIRROR = "https://hf-mirror.com"
API = MIRROR + "/api/models/{}/tree/main"
RAW = MIRROR + "/{}/resolve/main/{}"
MROOT = str(ROOT / "models")
PY = str(ROOT / "envs" / "recurloop" / "Scripts" / "python.exe")
DL = str(ROOT / "scripts" / "download" / "download_multi.py")

PHASES = {
    "small": [
        "openbmb/MiniCPM4-0.5B",
        "openbmb/MiniCPM5-1B",
        "openbmb/MiniCPM5-1B-Base",
        "openbmb/MiniCPM-1B-sft-bf16",
        "openbmb/MiniCPM-S-1B-sft",
        "openbmb/MiniCPM5-2B",
        "openbmb/MiniCPM-2B-sft-bf16",
        "openbmb/MiniCPM-2B-dpo-bf16",
        "openbmb/MiniCPM-2B-128k",
    ],
    "mid": [
        "openbmb/MiniCPM3-4B",
        "openbmb/MiniCPM4-8B",
        "openbmb/MiniCPM4.1-8B",
    ],
    "large": [
        "openbmb/MiniCPM5-15B-A2.5B",
        "openbmb/MiniCPM-MoE-8x2B",
    ],
    # Multimodal (-V) and omni (-o) releases, full weights only.
    "mm_small": [
        "openbmb/MiniCPM-V-4.7-1B",
        "openbmb/MiniCPM-V-4.6",
        "openbmb/MiniCPM-V-4.6-Thinking",
        "openbmb/MiniCPM-OCR-1.0",
        "openbmb/MiniCPM-OCR-Jev",
        "openbmb/MiniCPM-V-2",
        "openbmb/MiniCPM-V-4",
    ],
    "mm_mid": [
        "openbmb/MiniCPM-V-2_6",
        "openbmb/MiniCPM-Llama3-V-2_5",
        "openbmb/MiniCPM-o-2_6",
        "openbmb/MiniCPM-V-4_5",
        "openbmb/MiniCPM-o-4_5",
    ],
    "mm_xl": [
        "openbmb/MiniCPM-V-4.7-35B-A3B",
    ],
}

QUEUE = (
    PHASES["mm_small"]
    + PHASES["small"]
    + PHASES["mid"]
    + PHASES["mm_mid"]
    + PHASES["large"]
    + PHASES["mm_xl"]
)

WEIGHT_EXT = (".safetensors", ".bin")


def series_for(name: str) -> str:
    """Map a MiniCPM repo name to its ``models/base/openbmb/<series>`` folder."""
    if name.startswith("MiniCPM-o"):
        return "MiniCPM-o"
    if name.startswith("MiniCPM-OCR") or "OCR" in name:
        return "MiniCPM-OCR"
    if name.startswith("MiniCPM-V") or name.startswith("MiniCPM-Llama3-V"):
        return "MiniCPM-V"
    if name.startswith("MiniCPM-MoE"):
        return "MiniCPM-4"
    if name.startswith("MiniCPM-S-"):
        return "MiniCPM-1"
    m = re.match(r"MiniCPM-?(\d+)", name)
    if m:
        return f"MiniCPM-{m.group(1)}"
    return "MiniCPM-1"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fetch_json(url: str, retries: int = 4):
    last = None
    for i in range(retries):
        try:
            # hf-mirror answers the API with 308; urllib on 3.10 does not follow it.
            raw = subprocess.check_output(
                ["curl.exe", "-sL", "--retry", "3", "--max-time", "60", url],
                text=True, encoding="utf-8",
            )
            return json.loads(raw)
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(3 * (i + 1))
    raise RuntimeError(f"cannot fetch {url}: {last}")


def curl(url: str, out: str) -> bool:
    os.makedirs(os.path.dirname(out), exist_ok=True)
    for attempt in range(2):
        rc = subprocess.call([
            "curl.exe", "-sL", "--retry", "1",
            "--connect-timeout", "20", "--max-time", "90",
            "-o", out, url,
        ])
        if rc == 0 and os.path.exists(out) and os.path.getsize(out) > 0:
            return True
        time.sleep(3)
    if os.path.exists(out) and os.path.getsize(out) == 0:
        os.remove(out)
    return False


def is_gated(repo: str) -> bool:
    try:
        meta = fetch_json(f"{MIRROR}/api/models/{repo}", retries=2)
        g = meta.get("gated", False)
        return bool(g) and str(g).lower() != "false"
    except Exception:
        return False


def series_for(name: str) -> str:
    if "OCR" in name:
        return "MiniCPM-OCR"
    if "-o-" in name:
        return "MiniCPM-o"
    if "-V-" in name:
        return "MiniCPM-V"
    if name.startswith("MiniCPM5"):
        return "MiniCPM-5"
    if name.startswith("MiniCPM4"):
        return "MiniCPM-4"
    if name.startswith("MiniCPM3"):
        return "MiniCPM-3"
    if name.startswith("MiniCPM-2B"):
        return "MiniCPM-2"
    if name.startswith(("MiniCPM-1B", "MiniCPM-S-1B")):
        return "MiniCPM-1"
    if "MoE" in name:
        return "MiniCPM-MoE"
    return "MiniCPM-Other"


def download_repo(repo: str) -> None:
    name = repo.split("/")[-1]
    out_dir = os.path.join(MROOT, "base", "openbmb", series_for(name), name)
    if is_gated(repo):
        log(f"SKIP gated repo (requires HF auth): {repo}")
        return
    os.makedirs(out_dir, exist_ok=True)
    log(f"repo {repo}")
    tree = fetch_json(API.format(repo))
    weights = []
    smalls = []
    for entry in tree:
        if entry.get("type") != "file":
            continue
        path = entry["path"]
        size = entry.get("size") or 0
        if path.lower().endswith((".gguf", ".onnx", ".mlx", ".pth", ".pt")):
            continue
        if path.lower().endswith(WEIGHT_EXT):
            weights.append((path, size, entry.get("lfs", {}).get("oid")))
        elif size <= 30_000_000:
            smalls.append((path, size))

    for path, size, sha in sorted(weights, key=lambda x: -x[1]):
        out = os.path.join(out_dir, path)
        if os.path.exists(out) and os.path.getsize(out) == size:
            log(f"skip existing {name}/{path}")
            continue
        os.makedirs(os.path.dirname(out), exist_ok=True)
        for attempt in range(3):
            log(f"start {name}/{path} ({size / 1e9:.2f} GB, try {attempt + 1})")
            cmd = [PY, DL, "--url", RAW.format(repo, urllib.parse.quote(path)),
                   "--out", out, "--conns", "32", "--part-mb", "8", "--size", str(size)]
            if sha:
                cmd += ["--sha256", sha]
            rc = subprocess.call(cmd)
            if rc == 0 and os.path.exists(out) and os.path.getsize(out) == size:
                log(f"ok {name}/{path}")
                break
            log(f"retry {name}/{path} rc={rc}")
            time.sleep(5)
        else:
            log(f"FAILED {name}/{path}")

    for path, _size in smalls:
        out = os.path.join(out_dir, path)
        if os.path.exists(out) and os.path.getsize(out) > 0 and "/" not in path:
            continue
        curl(RAW.format(repo, urllib.parse.quote(path)), out)


def main() -> None:
    phase = sys.argv[1] if len(sys.argv) > 1 else "small"
    if phase == "all":
        repos = PHASES["small"] + PHASES["mid"] + PHASES["large"]
    elif phase == "queue":
        repos = QUEUE
    else:
        repos = PHASES[phase]
    log(f"phase={phase} repos={len(repos)}")
    for repo in repos:
        download_repo(repo)
    log(f"phase={phase} DONE")


if __name__ == "__main__":
    main()
