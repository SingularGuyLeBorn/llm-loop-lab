"""Print a compact comparison table of all evaluation JSONs."""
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

D = str(ROOT / "runs" / "eval_results")
rows = []
for fn in sorted(os.listdir(D)):
    if not fn.endswith(".json"):
        continue
    try:
        j = json.load(open(os.path.join(D, fn), encoding="utf-8"))
    except Exception:
        continue
    if "tasks" in j:
        for task, v in j["tasks"].items():
            rows.append((fn, task, v.get("correct"), v.get("evaluated"), v.get("accuracy")))
    else:
        rows.append((fn, j.get("task", "?"), j.get("correct"), j.get("evaluated"), j.get("accuracy")))
print(f"{'file':48} {'task':12} {'correct':>7} {'n':>6} {'acc%':>7}")
for r in rows:
    print(f"{r[0][:48]:48} {str(r[1])[:12]:12} {str(r[2]):>7} {str(r[3]):>6} {str(r[4]):>7}")
