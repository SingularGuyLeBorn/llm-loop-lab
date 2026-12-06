"""Generate synthetic SFT data from author-written, parameterised templates.

No benchmark item is ever read here. Templates are original families authored for
this project; random names/objects/numbers are substituted at generation time.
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

import argparse
import json
import math
import os
import random
import re

BASE = str(ROOT / "data" / "synth")
OUT = str(ROOT / "data" / "synthesis" / "generated")


def numeric(v, rng):
    if isinstance(v, dict):
        return rng.randint(int(v["min"]), int(v["max"]))
    return v


def sample_vars(spec, rng):
    out = {}
    # base variables first
    for k, v in spec.items():
        if isinstance(v, dict) and "min" in v:
            out[k] = numeric(v, rng)
        elif isinstance(v, list):
            out[k] = rng.choice(v)
        elif isinstance(v, dict) and "derive" not in v:
            out[k] = v
    # derived variables (e.g. {"p": {"derive": "a*b"}})
    for _ in range(3):
        changed = False
        for k, v in spec.items():
            if isinstance(v, dict) and "derive" in v and k not in out:
                try:
                    out[k] = safe_eval(v["derive"], out)
                    changed = True
                except Exception:
                    pass
        if not changed:
            break
    return out


def safe_eval(expr, vals):
    env = {"__builtins__": {}}
    for name in ("abs", "min", "max", "sum", "len", "round", "int", "str", "float"):
        env[name] = getattr(__builtins__, name, None) or __builtins__[name]
    env["math"] = math
    env["__import__"] = lambda name: math if name == "math" else None
    return eval(expr, env, dict(vals))


def fmt_answer(x):
    if isinstance(x, float) and x.is_integer():
        return str(int(x))
    return str(x)


def gen_family(t, n, rng, kind):
    rows = []
    for i in range(n):
        vars_ = sample_vars(t.get("vars", {}), rng)
        ans = None
        if "answer_expr" in t:
            try:
                ans = safe_eval(t["answer_expr"], vars_)
            except Exception as ex:
                print(f"[gen] skip {t['family']}: {ex}", flush=True)
                continue
            vars_["expr"] = fmt_answer(ans)
        try:
            if kind == "code":
                q = t["prompt_template"].format(**vars_)
                a = t["solution_template"].format(**vars_)
            else:
                q = t["template"].format(**vars_)
                a = t["solution"].format(**vars_)
        except Exception as ex:
            print(f"[gen] format fail {t['family']}: {ex}", flush=True)
            continue
        q_clean = q.strip()
        a_clean = a.strip()
        if q_clean.startswith("Question:"):
            q_clean = q_clean[len("Question:"):].strip()
        if a_clean.startswith("Answer:"):
            a_clean = a_clean[len("Answer:"):].strip()
        rows.append({
            "text": f"Question: {q_clean}\nAnswer: {a_clean}",
            "question": q_clean,
            "answer": a_clean,
            "family": t["family"],
            "gold": fmt_answer(ans) if ans is not None else "",
            "type": kind,
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-template", type=int, default=120)
    ap.add_argument("--seed", type=int, default=20261205)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    os.makedirs(OUT, exist_ok=True)

    specs = [
        ("templates_math_gsm.json", "math"),
        ("templates_math_symbolic.json", "math"),
        ("templates_code.json", "code"),
        ("templates_stage2.json", "rl"),
        ("templates_cot_full.json", "math"),
    ]
    allrows = []
    for fn, kind in specs:
        p = os.path.join(BASE, fn)
        if not os.path.exists(p):
            print(f"[gen] missing {p}", flush=True)
            continue
        templates = json.load(open(p, encoding="utf-8"))
        rows = []
        for t in templates:
            rows.extend(gen_family(t, a.per_template, rng, kind))
        out = os.path.join(OUT, fn.replace("templates_", "gen_").replace(".json", ".jsonl"))
        with open(out, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[gen] {fn}: {len(templates)} templates -> {len(rows)} rows -> {out}", flush=True)
        allrows.extend(rows)

    p = os.path.join(OUT, "all.jsonl")
    with open(p, "w", encoding="utf-8") as f:
        for r in allrows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[gen] TOTAL {len(allrows)} rows -> {p}", flush=True)


if __name__ == "__main__":
    main()
