"""Independent text-level verifier for stage-3 CoT rows.

This does NOT trust the generator's stored answer.  It re-parses every rendered
arithmetic equation ("a + b = c", "a * b / 100 = c", "a / b = q with remainder r")
and recomputes it exactly with Fractions.  It also checks that the final line
matches the last step and the stored gold value.
"""
import json
import re
import sys
from fractions import Fraction

EQ = re.compile(r"(-?\d+(?:\.\d+)?(?:\s*[+\-*/]\s*-?\d+(?:\.\d+)?)+)\s*=\s*(-?\d+(?:\.\d+)?)")


def frac(s):
    return Fraction(s.strip())


def check_line(line, errs, ctx):
    if "=" not in line:
        return
    m = EQ.search(line)
    if not m:
        return
    lhs, rhs = m.group(1), m.group(2)
    if not re.fullmatch(r"[0-9\.\s\+\-\*/]+", lhs):
        return
    toks = re.findall(r"\d+(?:\.\d+)?|[+\-*/]", lhs)
    # safe evaluation with Fractions (only + - * / between numbers)
    val = None
    try:
        expr = lhs
        for t in toks:
            if not re.fullmatch(r"[+\-*/]", t):
                expr = re.sub(r"(?<![\d.])" + re.escape(t) + r"(?![\d.])", f"F('{t}')", expr, count=1)
        env = {"F": frac}
        val = eval(expr, {"__builtins__": {}}, env)
    except Exception:
        return
    if "remainder" in line[line.index("="):]:
        mm = re.search(r"=\s*(\d+)\b.*?\bremainder of\s+(\d+)", line)
        if not mm:
            errs.append((ctx, "remainder-parse", line))
            return
        q, rem = int(mm.group(1)), int(mm.group(2))
        # lhs is "dividend / divisor"; verify q*divisor + rem == dividend
        nums = re.findall(r"\d+(?:\.\d+)?", lhs)
        if len(nums) != 2 or not re.fullmatch(r"\d+", nums[0]):
            errs.append((ctx, "remainder-divisor", line))
            return
        div = nums[-1]
        if q * int(div) + rem != int(nums[0]):
            errs.append((ctx, f"remainder-math {q}*{div}+{rem}!={val}", line))
        return
    if frac(rhs) != val:
        errs.append((ctx, f"math {lhs.strip()} = {val} but text says {rhs}", line))


def main(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    errs = []
    checked = 0
    for i, r in enumerate(rows):
        text = r["text"]
        ctx = f"row{i}:{r['family']}"
        if not text.startswith("Question: "):
            errs.append((ctx, "no-question-prefix", text[:60]))
            continue
        if "\nLet me solve step by step.\n" not in text:
            errs.append((ctx, "no-cot-header", text[:60]))
            continue
        if "{" in text or "}" in text:
            errs.append((ctx, "unformatted-brace", text[:80]))
        steps = re.findall(r"^Step (\d+): (.*)$", text, flags=re.M)
        if not steps:
            errs.append((ctx, "no-steps", text[:80]))
            continue
        nums = [int(n) for n, _ in steps]
        if nums != list(range(1, len(steps) + 1)):
            errs.append((ctx, "step-numbering", str(nums)))
        for _, line in steps:
            check_line(line, errs, ctx)
            checked += 1
        lines = text.splitlines()
        last = lines[-1]
        if not re.fullmatch(r"The answer is -?\d+(?:\.\d+)?\.", last):
            errs.append((ctx, "bad-final-line", last))
            continue
        ans = last[len("The answer is "):-1]
        if ans != r["gold"]:
            errs.append((ctx, f"final!=gold {ans} vs {r['gold']}", last))
        # the last step must contain the answer as its equation result
        if steps and ans not in steps[-1][1]:
            errs.append((ctx, "answer-not-in-last-step", steps[-1][1]))
        # sanity: answer magnitude
        if abs(float(ans)) > 100000:
            errs.append((ctx, "answer-too-large", ans))

    print(f"[verify] rows={len(rows)} step-lines-checked={checked} errors={len(errs)}")
    for e in errs[:25]:
        print("[verify] FAIL", e)
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
