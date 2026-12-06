"""Independent checker for stage-5 data.

For every math row it re-evaluates every arithmetic relation written in the CoT
with exact fractions and recomputes the answer from the stored parameters using
formulas written separately from the generator.  For every code row it extracts
the function and the three assertions from the text and executes them.
Exit code is 0 only when every check passes.
"""
import argparse
import json
import math
import os
import re
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
INPUT = os.path.join(ROOT, "data", "synthesis", "generated", "gen_stage5_cot.jsonl")

MATH_FAMILIES = {
    "crt_two_congruences", "euler_totient", "gcd_lcm_two_numbers",
    "stars_and_bars", "inclusion_exclusion_divisibility", "derangements",
    "bayes_urn_reversal", "conditional_non_green", "expected_successes",
    "vieta_sum_of_squares", "remainder_theorem_eval",
    "telescoping_unit_fractions", "linear_recurrence_term",
    "determinant_2x2", "determinant_3x3", "vector_dot_product",
    "vector_length_pythagorean", "shoelace_triangle_area",
    "midpoint_coordinate_sum", "log_equation_solve", "exponent_equation_solve",
    "am_gm_minimum", "max_product_fixed_sum", "base_to_decimal",
    "decimal_to_base_digit_sum", "modular_exponentiation", "geometric_series_sum",
}
CODE_FAMILIES = {
    "code_dp_stairs", "code_dp_max_subarray", "code_interval_overlap_pairs",
    "code_sliding_window_min", "code_bfs_grid_distance",
    "code_stack_balanced_parens", "code_binary_search_peak",
}

REL = re.compile(r"(-?\d+(?:\.\d+)?)\s*([+\-*/])\s*(-?\d+(?:\.\d+)?)\s*=\s*(-?\d+(?:\.\d+)?)")
MOD = re.compile(r"(-?\d+(?:\.\d+)?)\s*mod\s*(-?\d+(?:\.\d+)?)\s*=\s*(-?\d+(?:\.\d+)?)")


def F(x):
    return Fraction(str(x))


def phi(n):
    result, m, p = n, n, 2
    while p * p <= m:
        if m % p == 0:
            while m % p == 0:
                m //= p
            result -= result // p
        p += 1
    if m > 1:
        result -= result // m
    return result


def derange(n):
    d = [0, 1]
    for k in range(3, n + 1):
        d.append((k - 1) * (d[-1] + d[-2]))
    return d[n - 1]


def solve(family, p):
    if family == "crt_two_congruences":
        m1, m2, a1, a2 = p["m1"], p["m2"], p["a1"], p["a2"]
        for x in range(1, m1 * m2 + 1):
            if x % m1 == a1 and x % m2 == a2:
                return F(x)
        return None
    if family == "euler_totient":
        return F(phi(p["n"]))
    if family == "gcd_lcm_two_numbers":
        return F(p["g"] * (p["x"] + p["y"]))
    if family == "stars_and_bars":
        return F(math.comb(p["n"] + p["k"] - 1, p["k"] - 1))
    if family == "inclusion_exclusion_divisibility":
        N, a, b = p["N"], p["a"], p["b"]
        return F(N // a + N // b - N // math.lcm(a, b))
    if family == "derangements":
        return F(derange(p["n"]))
    if family == "bayes_urn_reversal":
        X = p["a"] * (p["c"] + p["d"])
        Y = p["c"] * (p["a"] + p["b"])
        return Fraction(X, X + Y)
    if family == "conditional_non_green":
        return Fraction(p["r"], p["r"] + p["b"])
    if family == "expected_successes":
        return Fraction(p["n"] * p["a"], p["b"])
    if family == "vieta_sum_of_squares":
        return F(p["r1"] * p["r1"] + p["r2"] * p["r2"])
    if family == "remainder_theorem_eval":
        a = p["a"]
        return F(p["c3"] * a ** 3 + p["c2"] * a ** 2 + p["c1"] * a + p["c0"])
    if family == "telescoping_unit_fractions":
        return Fraction(p["n"], p["n"] + 1)
    if family == "linear_recurrence_term":
        seq = [0, 1, 1]
        for k in range(3, p["n"] + 1):
            seq.append(p["p"] * seq[-1] + p["q"] * seq[-2])
        return F(seq[p["n"]])
    if family == "determinant_2x2":
        return F(p["a"] * p["d"] - p["b"] * p["c"])
    if family == "determinant_3x3":
        (a, b, c), (d, e, f), (g, h, i) = p["m"]
        return F(a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g))
    if family == "vector_dot_product":
        return F(p["a"] * p["c"] + p["b"] * p["d"])
    if family == "vector_length_pythagorean":
        return F(math.isqrt(p["a"] ** 2 + p["b"] ** 2))
    if family == "shoelace_triangle_area":
        (x1, y1), (x2, y2), (x3, y3) = p["pts"]
        twice = x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2)
        return Fraction(abs(twice), 2)
    if family == "midpoint_coordinate_sum":
        return Fraction(p["x1"] + p["x2"], 2) + Fraction(p["y1"] + p["y2"], 2)
    if family == "log_equation_solve":
        return F(p["b"] ** p["k"])
    if family == "exponent_equation_solve":
        b, N, k = p["b"], p["N"], 1
        while b ** k < N:
            k += 1
        return F(k) if b ** k == N else None
    if family == "am_gm_minimum":
        return F(2 * p["t"])
    if family == "max_product_fixed_sum":
        return F((p["S"] // 2) ** 2)
    if family == "base_to_decimal":
        return F(int(p["numeral"], p["b"]))
    if family == "decimal_to_base_digit_sum":
        cur, total = p["N"], 0
        while cur:
            total += cur % p["b"]
            cur //= p["b"]
        return F(total)
    if family == "modular_exponentiation":
        return F(pow(p["a"], p["n"], p["m"]))
    if family == "geometric_series_sum":
        return F((p["r"] ** p["n"] - 1) // (p["r"] - 1))
    raise KeyError(family)


def check_relations(text, answer):
    vals = []
    for m in REL.finditer(text):
        a, op, b, c = F(m.group(1)), m.group(2), F(m.group(3)), F(m.group(4))
        if op == "+":
            got = a + b
        elif op == "-":
            got = a - b
        elif op == "*":
            got = a * b
        else:
            if b == 0:
                return "division by zero: " + m.group(0), vals
            got = a / b
        if got != c:
            return "bad relation %r -> %s" % (m.group(0), got), vals
        vals.append(c)
    for m in MOD.finditer(text):
        a, b, c = F(m.group(1)), F(m.group(2)), F(m.group(3))
        if b == 0:
            return "mod zero", vals
        if a % b != c:
            return "bad mod %r" % m.group(0), vals
        vals.append(c)
    return None, vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=INPUT)
    args = ap.parse_args()
    rows = [json.loads(line) for line in open(args.input, encoding="utf-8")]
    seen = set()
    errors = []
    code_ok = code_fail = n_math = n_code = 0

    for i, r in enumerate(rows):
        fam = r.get("family")
        text = r.get("text", "")
        ans_s = r.get("answer", "")
        tag = "row %d [%s]" % (i, fam)
        if text in seen:
            errors.append(tag + ": duplicate text")
        seen.add(text)
        if fam in CODE_FAMILIES:
            n_code += 1
            try:
                body = text.split("\nAnswer:\n", 1)[1]
            except IndexError:
                code_fail += 1
                errors.append(tag + ": missing Answer block")
                continue
            lines = body.split("\n")
            idx = next((j for j, ln in enumerate(lines)
                        if ln.strip().startswith("assert ")), None)
            if idx is None:
                code_fail += 1
                errors.append(tag + ": no assertions")
                continue
            code = "\n".join(lines[:idx]).rstrip()
            asserts = [ln.strip() for ln in lines[idx:] if ln.strip().startswith("assert ")]
            if len(asserts) != 3:
                code_fail += 1
                errors.append(tag + ": expected 3 asserts, got %d" % len(asserts))
                continue
            if "def " not in code:
                code_fail += 1
                errors.append(tag + ": no function definition")
                continue
            ns = {}
            try:
                exec(code, ns)
                for a in asserts:
                    exec(a, ns)
                code_ok += 1
            except Exception as e:
                code_fail += 1
                errors.append(tag + ": exec failed %r" % (e,))
            continue

        if fam not in MATH_FAMILIES:
            errors.append(tag + ": unknown family")
            continue
        n_math += 1
        if not text.startswith("Question: "):
            errors.append(tag + ": bad text prefix")
            continue
        if "\nLet me solve step by step.\n" not in text:
            errors.append(tag + ": missing CoT opener")
        tail = "\nThe answer is " + ans_s + "."
        if not text.endswith(tail):
            errors.append(tag + ": tail mismatch")
        if "{" in text or "}" in text:
            errors.append(tag + ": stray placeholder")
        try:
            ans = F(ans_s)
        except Exception:
            errors.append(tag + ": non numeric answer %r" % ans_s)
            continue
        if abs(ans) > 10 ** 6:
            errors.append(tag + ": answer too large")
        if "params" not in r:
            errors.append(tag + ": missing params")
            continue
        try:
            want = solve(fam, r["params"])
        except Exception as e:
            errors.append(tag + ": solver error %r" % (e,))
            continue
        if want is None or want != ans:
            errors.append(tag + ": independent solve %s != answer %s" % (want, ans))
        err, vals = check_relations(text, ans)
        if err:
            errors.append(tag + ": " + err)
        if not vals:
            errors.append(tag + ": no arithmetic relation parsed")
        lines_txt = text.split("\n")
        last_step = lines_txt[-2] if len(lines_txt) > 1 else ""
        if ans not in vals and ans_s not in last_step:
            errors.append(tag + ": answer not supported by parsed relations")

    fam_count = {}
    for r in rows:
        fam_count[r["family"]] = fam_count.get(r["family"], 0) + 1
    print("[verify5] rows=%d unique=%d math=%d code=%d families=%d" %
          (len(rows), len(seen), n_math, n_code, len(fam_count)))
    print("[verify5] code rows executed ok=%d failed=%d" % (code_ok, code_fail))
    for e in errors[:30]:
        print("[verify5] ERROR " + e)
    print("[verify5] errors=%d" % len(errors))
    if errors or code_fail:
        sys.exit(1)
    print("[verify5] PASS")


if __name__ == "__main__":
    main()
