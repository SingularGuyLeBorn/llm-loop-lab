"""Independent checker for stage-4 data.

For every math row it re-parses the arithmetic relations written inside the CoT
and re-evaluates them exactly with fractions; it then recomputes the answer from
the sampled parameters with *separately written* formulas.  For every code row
it re-extracts the function and the three assertions from the text and executes
them.  Exit code is 0 only when every check passes.
"""
import json
import math
import os
import re
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
INPUT = os.path.join(ROOT, "data", "synthesis", "generated", "gen_stage4_cot.jsonl")
TEMPLATES = os.path.join(ROOT, "data", "synthesis", "templates", "templates_stage4.json")

REL = re.compile(r"(-?\d+(?:\.\d+)?)\s*([+\-*/])\s*(-?\d+(?:\.\d+)?)\s*=\s*(-?\d+(?:\.\d+)?)")
MOD = re.compile(r"(-?\d+(?:\.\d+)?)\s*mod\s*(-?\d+(?:\.\d+)?)\s*=\s*(-?\d+(?:\.\d+)?)")


def F(x):
    return Fraction(str(x))


def solve(family, p):
    if family == "sys2_sum_diff":
        return F(p["S"] + p["D"]) / 2
    if family == "sys2_ticket_revenue":
        N = p["A"] + p["C"]
        R = p["pa"] * p["A"] + p["pc"] * p["C"]
        return F(R - p["pc"] * N) / (p["pa"] - p["pc"])
    if family == "quad_factor_integer_roots":
        return F(p["q"] - p["p"])
    if family == "quad_vertex_max_height":
        return F(p["c"] + p["a"] * p["t0"] * p["t0"])
    if family == "inequality_compound_count":
        return F(p["hi"] - p["lo"])
    if family == "abs_equation_solutions":
        return F(2 * p["h"])
    if family == "log_exp_simplify":
        if p["op"] == "/":
            return F(p["b"] ** (p["p"] - p["q"]))
        return F(p["b"] ** (p["p"] + p["q"]))
    if family == "piecewise_compose":
        return F((p["k"] + p["a"]) * p["b"])
    if family == "seq_insert_arith_means":
        return F(p["d"])
    if family == "seq_sum_first_n_odds":
        return F(p["n"] * p["n"])
    if family == "comb_committee_mixed":
        return F(p["g"] * (p["g"] - 1) // 2 * p["b"])
    if family == "perm_office_slate":
        n = p["n"]
        return F(n * (n - 1) * (n - 2))
    if family == "prob_exact_successes":
        return F(math.comb(p["n"], p["k"])) / (2 ** p["n"])
    if family == "expect_uniform_payout":
        return F(p["m"] * (p["n"] + 1)) / 2
    if family == "gcd_lcm_find_other":
        return F(p["g"] * p["l"]) / p["a"]
    if family == "mod_linear_congruence":
        for x in range(1, p["m"]):
            if (p["a"] * x - p["b"]) % p["m"] == 0:
                return F(x)
        return None
    if family == "factorial_prime_exponent":
        total, power = 0, p["p"]
        while power <= p["n"]:
            total += p["n"] // power
            power *= p["p"]
        return F(total)
    if family == "divisor_count_factorized":
        return F((p["a"] + 1) * (p["b"] + 1))
    if family == "units_digit_power_cycle":
        return F(pow(p["b"], p["n"], 10))
    if family == "geo_right_triangle_area":
        return F(p["a"] * p["b"]) / 2
    if family == "geo_circle_circumference":
        return F(314) / 100 * 2 * p["r"]
    if family == "geo_rectangle_perimeter_ratio":
        return F((p["m"] * p["u"]) * (p["n"] * p["u"]))
    if family == "geo_pythagorean_hypotenuse":
        return F(math.isqrt(p["a"] ** 2 + p["b"] ** 2))
    if family == "geo_similar_area_scale":
        return F(p["A"] * p["k"] * p["k"])
    if family == "geo_coordinate_distance":
        dx = p["x2"] - p["x1"]
        dy = p["y2"] - p["y1"]
        return F(math.isqrt(dx * dx + dy * dy))
    if family == "rate_round_trip_average":
        return F(2 * p["D"]) / (F(p["D"]) / p["v1"] + F(p["D"]) / p["v2"])
    if family == "percent_compound_interest_2y":
        return F(p["P"]) * (1 + F(p["r"]) / 100) ** 2
    if family == "percent_reverse_discount":
        return F(p["p"]) / (F(100 - p["d"]) / 100)
    raise KeyError(family)


def check_relations(text, answer):
    vals = []
    for m in REL.finditer(text):
        a, op, b, c = m.group(1), m.group(2), m.group(3), m.group(4)
        a, b, c = F(a), F(b), F(c)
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
    fams = {f["family"]: f for f in json.load(open(TEMPLATES, encoding="utf-8"))}
    rows = [json.loads(line) for line in open(INPUT, encoding="utf-8")]
    seen = set()
    errors = []
    code_fail = 0
    code_ok = 0
    n_math = n_code = 0

    for i, r in enumerate(rows):
        fam = r.get("family")
        text = r.get("text", "")
        ans_s = r.get("answer", "")
        tag = "row %d [%s]" % (i, fam)
        if text in seen:
            errors.append(tag + ": duplicate text")
        seen.add(text)
        if fam not in fams:
            errors.append(tag + ": unknown family")
            continue
        if fams[fam]["kind"] == "code":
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
        n_rel = len(vals)
        if n_rel == 0:
            errors.append(tag + ": no arithmetic relation parsed")
        last_step = text.split("\n")[-2] if len(text.split("\n")) > 1 else ""
        if ans not in vals and ans_s not in last_step:
            errors.append(tag + ": answer not supported by parsed relations")

    fam_count = {}
    for r in rows:
        fam_count[r["family"]] = fam_count.get(r["family"], 0) + 1
    missing = [f for f in fams if f not in fam_count]

    print("[verify] rows=%d unique=%d math=%d code=%d families=%d" %
          (len(rows), len(seen), n_math, n_code, len(fam_count)))
    print("[verify] code rows executed ok=%d failed=%d" % (code_ok, code_fail))
    if missing:
        print("[verify] families without rows: %s" % missing)
    for e in errors[:25]:
        print("[verify] ERROR " + e)
    print("[verify] errors=%d" % len(errors))
    if errors or code_fail:
        sys.exit(1)
    print("[verify] PASS")


if __name__ == "__main__":
    main()
