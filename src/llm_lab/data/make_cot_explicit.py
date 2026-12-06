"""Post-process generated answers so every arithmetic step shows its result.

Input:  generated/all.jsonl (+ generated/gen_stage2.jsonl if present)
Output: generated/gen_cot_full.jsonl
This is deterministic template data; no benchmark item is touched.
"""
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

SRC = [
    str(ROOT / "data" / "synthesis" / "generated" / "all.jsonl"),
    str(ROOT / "data" / "synthesis" / "generated" / "gen_stage2.jsonl"),
]
OUT = str(ROOT / "data" / "synthesis" / "generated" / "gen_cot_full.jsonl")
EXPR = re.compile(r"(\d+(?:\.\d+)?(?:\s*[-+*/]\s*\d+(?:\.\d+)?)+)")


def ev(expr):
    try:
        v = eval(expr, {"__builtins__": {}}, {})
        if isinstance(v, float) and v.is_integer():
            v = int(v)
        return str(v)
    except Exception:
        return None


def explicit(answer):
    def repl(m):
        e = m.group(1)
        v = ev(e)
        return f"{e} = {v}" if v is not None else e
    return EXPR.sub(repl, answer)


def main():
    rows = []
    for p in SRC:
        if not os.path.exists(p):
            continue
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            r["answer"] = explicit(r.get("answer", ""))
            r["text"] = f"Question: {r.get('question','')}\nAnswer: {r['answer']}"
            rows.append(r)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[cot] wrote {len(rows)} rows -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
