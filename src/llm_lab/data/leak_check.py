"""Fast proof that generated training data does not leak official benchmark items.

Checks: exact normalised match, 5-gram overlap, and long common token runs.
Optimised with a global 5-gram index so 6000 x 2361 comparisons stay cheap.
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
import os
import re
import sys
from collections import defaultdict

BENCH = str(ROOT / "data" / "benches")
DEFAULT_INPUT = str(ROOT / "data" / "synthesis" / "generated" / "all.jsonl")
STOP = set("the a an of to and is how many much what if in for has had are was were with did does do "
           "you your from on at by be been will would can could there their they them this that "
           "given find write python function return example".split())
TOK = re.compile(r"[a-z0-9]+")
N = 5


def toks(s):
    return [w for w in TOK.findall(s.lower()) if w not in STOP]


def grams(ts):
    return set(tuple(ts[i:i + N]) for i in range(max(0, len(ts) - N + 1)))


def lcr(a, b):
    prev = [0] * (len(b) + 1)
    best = 0
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            if x == y:
                cur.append(prev[j] + 1)
                best = max(best, prev[j] + 1)
            else:
                cur.append(0)
        prev = cur
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=DEFAULT_INPUT)
    a = ap.parse_args()

    bnorm = set()
    index = defaultdict(list)          # 5-gram -> [(bench_id, tokens)]
    for fn in os.listdir(BENCH):
        if not fn.endswith(".jsonl"):
            continue
        for i, line in enumerate(open(os.path.join(BENCH, fn), encoding="utf-8")):
            try:
                q = json.loads(line).get("question", "")
            except Exception:
                continue
            if not q:
                continue
            bnorm.add(re.sub(r"[^a-z0-9]+", " ", q.lower()).strip())
            ts = toks(q)
            for g in grams(ts):
                index[g].append((f"{fn}:{i}", ts))
    bench_grams = {}
    for rows in index.values():
        for bid, ts in rows:
            bench_grams[bid] = grams(ts)
    print(f"[leak] benchmark questions loaded: {len(bnorm)}; gram index: {len(index)}", flush=True)

    rejected = []
    total = 0
    for line in open(a.input, encoding="utf-8"):
        r = json.loads(line)
        q = r.get("question", "")
        total += 1
        if re.sub(r"[^a-z0-9]+", " ", q.lower()).strip() in bnorm:
            rejected.append((r.get("family"), "exact", q[:100]))
            continue
        ts = toks(q)
        g = grams(ts)
        candidates = defaultdict(set)
        for gr in g:
            for bid, _ in index.get(gr, ()):
                candidates[bid].add(gr)
        hit = False
        for bid, shared in candidates.items():
            bg = bench_grams[bid]
            j = len(shared) / len(g | bg) if (g | bg) else 0
            if j >= 0.30:
                rejected.append((r.get("family"), f"ngram_jaccard={j:.2f} ({bid})", q[:100]))
                hit = True
                break
            if len(shared) >= 3:
                bts = next(v for k, v in index[next(iter(shared))] if k == bid)
                if lcr(ts, bts) >= 10:
                    rejected.append((r.get("family"), f"long_run ({bid})", q[:100]))
                    hit = True
                    break
        if hit:
            continue
    print(f"[leak] checked {total} generated items; rejected {len(rejected)}", flush=True)
    for x in rejected[:20]:
        print("[leak] REJECT", x, flush=True)
    if rejected:
        sys.exit(2)
    print("[leak] PASS: zero benchmark leakage detected", flush=True)


if __name__ == "__main__":
    main()
