"""Stage-3 deterministic math data generator.

Reads an original template library (templates_stage3.json) and instantiates each
family with a seeded RNG.  Every answer is computed by Python from the same
integers that appear in the question; no model is involved.  Output follows the
explicit-CoT format used by the stage-3 SFT run:

    Question: ...
    Let me solve step by step.
    Step 1: ...
    ...
    The answer is <number>.

Usage:
  python generate_stage3.py --per-family 220 --target 6300
"""
import argparse
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TEMPLATES = os.path.join(ROOT, "data", "synthesis", "templates", "templates_stage3.json")
OUT = os.path.join(ROOT, "data", "synthesis", "generated", "gen_stage3_cot.jsonl")

MAX_ABS = 100000


def fmt_num(v):
    if isinstance(v, bool):
        return str(int(v))
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if abs(v - round(v)) < 1e-9:
            return str(int(round(v)))
        return f"{v:.2f}".rstrip("0").rstrip(".")
    return str(v)


def eval_expr(expr, env):
    safe = {"__builtins__": {}, "abs": abs, "min": min, "max": max,
            "round": round, "int": int, "float": float}
    return eval(expr, safe, dict(env))


def sample_base(vars_spec, rng):
    out = {}
    for k, v in vars_spec.items():
        if isinstance(v, dict) and "derive" in v:
            continue
        if isinstance(v, dict) and "min" in v:
            lo, hi = int(v["min"]), int(v["max"])
            step = int(v.get("step", 1))
            out[k] = rng.randrange(lo, hi + 1, step)
        elif isinstance(v, dict) and "const" in v:
            out[k] = v["const"]
        elif isinstance(v, list):
            out[k] = rng.choice(v)
        else:
            out[k] = v
    return out


def resolve(vars_spec, env):
    for _ in range(12):
        changed = False
        for k, v in vars_spec.items():
            if isinstance(v, dict) and "derive" in v and k not in env:
                try:
                    env[k] = eval_expr(v["derive"], env)
                    changed = True
                except Exception:
                    pass
        if not changed:
            break
    return env


def instantiate(fam, rng):
    env = sample_base(fam["vars"], rng)
    env = resolve(fam["vars"], env)
    if fam.get("check") and not eval_expr(fam["check"], env):
        return None
    try:
        ans = eval_expr(fam["answer_expr"], env)
    except Exception:
        return None
    if isinstance(ans, float):
        if abs(ans - round(ans)) > 1e-9:
            return None
        ans = int(round(ans))
    if not isinstance(ans, int) or abs(ans) > MAX_ABS:
        return None
    env["ans"] = ans
    disp = {k: fmt_num(v) for k, v in env.items()}
    try:
        q = fam["template"].format(**disp).strip()
        steps = [s.format(**disp).strip() for s in fam["steps"]]
    except Exception:
        return None
    if any("{" in s or "}" in s for s in steps + [q]):
        return None
    text = ("Question: " + q + "\nLet me solve step by step.\n"
            + "\n".join(f"Step {i}: {s}" for i, s in enumerate(steps, 1))
            + f"\nThe answer is {fmt_num(ans)}.")
    return {
        "text": text,
        "question": q,
        "answer": fmt_num(ans),
        "family": fam["family"],
        "gold": fmt_num(ans),
        "type": "math_stage3",
        "steps_count": len(steps),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--templates", default=TEMPLATES)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--per-family", type=int, default=220)
    ap.add_argument("--target", type=int, default=6300)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--max-attempt-factor", type=int, default=60)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    fams = json.load(open(a.templates, encoding="utf-8"))
    print(f"[gen3] {len(fams)} families loaded", flush=True)

    rows = []
    seen = set()
    per_fam = {}
    remaining_quota = {f["family"]: a.per_family for f in fams}
    attempts = {f["family"]: 0 for f in fams}
    cap = {f["family"]: a.per_family * a.max_attempt_factor for f in fams}

    # Pass 1: fill quotas.
    for fam in fams:
        name = fam["family"]
        got = 0
        while got < remaining_quota[name] and attempts[name] < cap[name]:
            attempts[name] += 1
            row = instantiate(fam, rng)
            if row is None or row["text"] in seen:
                continue
            seen.add(row["text"])
            rows.append(row)
            got += 1
        per_fam[name] = got

    # Pass 2: top up from families that still have parameter space.
    round_no = 0
    while len(rows) < a.target and round_no < 40:
        round_no += 1
        progressed = False
        for fam in fams:
            name = fam["family"]
            if len(rows) >= a.target:
                break
            want = 20
            got = 0
            tries = 0
            while got < want and tries < 4000 and attempts[name] < cap[name]:
                tries += 1
                attempts[name] += 1
                row = instantiate(fam, rng)
                if row is None or row["text"] in seen:
                    continue
                seen.add(row["text"])
                rows.append(row)
                per_fam[name] += 1
                got += 1
            if got:
                progressed = True
        if not progressed:
            break

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[gen3] wrote {len(rows)} unique rows -> {a.out}", flush=True)
    print(f"[gen3] families: {len(fams)}, per-family counts:", flush=True)
    for k, v in per_fam.items():
        print(f"    {k:38s} {v}", flush=True)
    print("[gen3] summary " + json.dumps(
        {"families": len(fams), "rows": len(rows), "per_family": per_fam},
        ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
