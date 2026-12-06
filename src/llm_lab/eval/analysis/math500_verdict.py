"""Turn the MATH500 format diagnostic into a machine-checkable verdict.

Reads the JSONL files produced by `diag_math500_format.py` and writes a small
JSON summary to `runs/eval_results/math500_format_verdict.json`.

Rules (pre-registered before seeing the numbers):
  * format_artifact = loose_only >= 25% of cases (>=4/15)
  * format_learned  = boxed rate >= 0.8 in the format-mix diag
  * action:
      - format_artifact & not format_learned -> "fix format training / alpha"
      - format_artifact & format_learned     -> "format solved; reasoning is next"
      - not format_artifact                  -> "SFT hurt reasoning; use math data"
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

RES = str(ROOT / "runs" / "eval_results")


def load(name: str):
    path = os.path.join(RES, name)
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def stats(rows):
    n = len(rows)
    if not n:
        return None
    return {
        "n": n,
        "judge": sum(r["judge_ok"] for r in rows),
        "loose": sum(r["loose_ok"] for r in rows),
        "boxed": sum(r["boxed"] for r in rows),
        "loose_only": sum(r["loose_ok"] and not r["judge_ok"] for r in rows),
    }


def main() -> None:
    out = {}
    for tag, file in (("base", "diag_math500_base.jsonl"),
                      ("soup2", "diag_math500_soup2.jsonl"),
                      ("formatmix", "diag_math500_formatmix.jsonl")):
        s = stats(load(file))
        if s:
            out[tag] = s

    verdict = {"stats": out}
    if "soup2" in out:
        s = out["soup2"]
        artifact = s["loose_only"] >= max(4, 0.25 * s["n"])
        verdict["soup2_format_artifact"] = artifact
        if "formatmix" in out:
            f = out["formatmix"]
            learned = f["boxed"] >= 0.8 * f["n"]
            verdict["formatmix_boxed_rate"] = f["boxed"] / f["n"]
            verdict["formatmix_format_learned"] = learned
            if artifact and not learned:
                verdict["action"] = "fix format training / raise alpha"
            elif artifact and learned:
                verdict["action"] = "format solved; reasoning is the bottleneck"
            else:
                verdict["action"] = "SFT hurt reasoning; use math data (stage34 / MATH train)"
        else:
            verdict["action"] = ("format artifact suspected; run formatmix diag"
                                 if artifact else "reasoning degradation suspected")

    path = os.path.join(RES, "math500_format_verdict.json")
    json.dump(verdict, open(path, "w", encoding="utf-8"), indent=2)
    print(json.dumps(verdict, indent=2))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
