"""Probe: does 'rename the variables / reorder the story' count as leakage?

Takes real GSM8K questions and applies meaning-preserving edits
(entity renaming, synonym substitution, clause reordering of the same
facts). No numbers are changed, so the maths and the answer are identical.

If our leak standard (exact match OR 5-gram Jaccard >= 0.30 OR longest
common token run >= 10) rejects them, then 'rewrite the original problem'
is leakage by the very rule we enforce on our own synthetic data.

Output: paraphrase_probe.jsonl (question + text, same schema as training data)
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
import re

SRC = str(ROOT / "data" / "benches" / "gsm8k.jsonl")
OUT = str(ROOT / "data" / "synthesis" / "leak_probe" / "paraphrase_probe.jsonl")

# entity-level substitutions: names change, meaning and numbers do not
SUBS = [
    (r"\bJanet’s\b", "Marta's"), (r"\bJanet's\b", "Marta's"),
    (r"\bJanet\b", "Marta"),
    (r"\bducks\b", "geese"), (r"\bduck\b", "goose"),
    (r"\bmuffins\b", "cakes"), (r"\bmuffin\b", "cake"),
    (r"\bfarmers' market\b", "street bazaar"),
    (r"\bfriends\b", "neighbours"), (r"\bfriend\b", "neighbour"),
    (r"\bsells\b", "peddles"), (r"\bsell\b", "peddle"),
    (r"\beats\b", "consumes"), (r"\bbakes\b", "makes"),
    (r"\bremainder\b", "rest"), (r"\bbreakfast\b", "morning meal"),
    (r"\bShe\b", "Marta"), (r"\bHer\b", "Her"),
]


def rewrite(q: str) -> str:
    out = q
    for pat, rep in SUBS:
        out = re.sub(pat, rep, out)
    return out


def reorder(q: str) -> str:
    """Move the trailing question to the front, keeping all facts verbatim."""
    m = re.match(r"^(.*?)(How much .*\?|How many .*\?|What .*\?)$", q.strip(), re.S)
    if not m:
        return q
    body, question = m.group(1).strip(), m.group(2).strip()
    return f"{question} {body}"


def main() -> None:
    rows = [json.loads(line) for line in open(SRC, encoding="utf-8")][:8]
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            q1 = rewrite(r["question"])
            q2 = reorder(q1)
            f.write(json.dumps({
                "family": f"paraphrase_probe/{r['id']}",
                "question": q2,
                "text": f"Question: {q2}\nLet me solve step by step.\nStep 1: ...\nThe answer is 0.",
            }, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} renamed/reordered GSM8K items -> {OUT}")
    print("original :", rows[0]["question"][:120])
    print("rewritten:", reorder(rewrite(rows[0]["question"]))[:120])


if __name__ == "__main__":
    main()
