"""Stage-4 deterministic generator: MATH500 skill coverage + code-task families.

Every answer is computed from sampled integers by this file; no model is used.
Text follows the project CoT format for math and the code-task format for code.
"""
import argparse
import json
import math
import os
import random
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TEMPLATES = os.path.join(ROOT, "data", "synthesis", "templates", "templates_stage4.json")
OUT = os.path.join(ROOT, "data", "synthesis", "generated", "gen_stage4_cot.jsonl")
MAX_ABS = 10 ** 6


def fmt(v):
    if isinstance(v, bool):
        return str(int(v))
    if isinstance(v, int):
        return str(v)
    f = Fraction(v)
    if f.denominator == 1:
        return str(f.numerator)
    den = f.denominator
    a = b = 0
    while den % 2 == 0:
        den //= 2
        a += 1
    while den % 5 == 0:
        den //= 5
        b += 1
    if den != 1:
        raise ValueError("non terminating decimal: %s" % f)
    k = max(a, b)
    scaled = abs(f.numerator) * (10 ** k) // f.denominator
    s = str(scaled).rjust(k + 1, "0")
    out = (s[:-k] + "." + s[-k:]) if k else s
    out = out.rstrip("0").rstrip(".")
    if out in ("", "-"):
        out = "0"
    return ("-" if f.numerator < 0 else "") + out


def coprime(a, b):
    return math.gcd(a, b) == 1


# ---------------------------------------------------------------- math builders
def m_sys2_sum_diff(rng):
    x = rng.randint(5, 300)
    D = rng.randint(1, 80)
    S = 2 * x + D
    return ({"S": S, "D": D, "twice_small": 2 * x, "x": x, "ans": x + D},
            {"S": S, "D": D}, x + D)


def m_sys2_ticket(rng):
    pa = rng.randint(12, 40)
    pc = rng.randint(5, pa - 4)
    A = rng.randint(2, 60)
    C = rng.randint(2, 80)
    N = A + C
    R = pa * A + pc * C
    base = N * pc
    return ({"pa": pa, "pc": pc, "N": N, "R": R, "base": base,
             "extra": R - base, "diff": pa - pc, "ans": A},
            {"pa": pa, "pc": pc, "A": A, "C": C}, A)


def m_quad_roots(rng):
    p = rng.randint(2, 30)
    q = rng.randint(p + 1, 45)
    return ({"p": p, "q": q, "s": p + q, "c": p * q, "ans": q - p},
            {"p": p, "q": q}, q - p)


def m_vertex(rng):
    a = rng.randint(1, 5)
    t0 = rng.randint(1, 15)
    c = rng.randint(0, 40)
    b = 2 * a * t0
    at = a * t0
    at2 = at * t0
    bt = b * t0
    d1 = bt - at2
    return ({"a": a, "b": b, "c": c, "two_a": 2 * a, "t0": t0, "at": at,
             "at2": at2, "bt": bt, "d1": d1, "ans": d1 + c},
            {"a": a, "t0": t0, "c": c}, d1 + c)


def m_ineq(rng):
    lo = rng.randint(1, 40)
    hi = lo + rng.randint(1, 30)
    m = rng.randint(2, 6)
    k = rng.randint(1, 12)
    L = m * lo + k
    U = m * hi + k
    return ({"L": L, "U": U, "m": m, "k": k, "mlo": m * lo, "mhi": m * hi,
             "lo": lo, "hi": hi, "lo1": lo + 1, "ans": hi - lo},
            {"lo": lo, "hi": hi, "m": m, "k": k}, hi - lo)


def m_abs(rng):
    a = rng.randint(2, 9)
    h = rng.randint(1, 40)
    d = rng.randint(1, 20)
    b = a * d
    return ({"a": a, "h": h, "d": d, "b": b, "s1": h + d, "s2": h - d,
             "ans": 2 * h}, {"a": a, "h": h, "d": d}, 2 * h)


def m_log(rng):
    for _ in range(200):
        b = rng.choice([2, 3, 5])
        pmax = 1
        while b ** (pmax + 1) <= 500000:
            pmax += 1
        p = rng.randint(2, min(pmax, 8))
        q = rng.randint(1, p - 1)
        op = rng.choice(["/", "*"])
        if op == "*" and b ** (p + q) > 500000:
            continue
        M, N = b ** p, b ** q
        ans = Fraction(M, N) if op == "/" else M * N
        return ({"lead": rng.choice(["Simplify the following expression.",
                                    "Evaluate the expression.",
                                    "A worksheet asks for the exact value of the expression below.",
                                    "Compute the value of this expression.",
                                    "Find the exact value of the expression."]),
                 "b": b, "p": p, "q": q, "M": M, "N": N, "opsym": op,
                 "opword": "divided by" if op == "/" else "multiplied by",
                 "pq": p - q if op == "/" else p + q, "ans": ans},
                {"b": b, "p": p, "q": q, "op": op}, ans)
    return None


def m_piecewise(rng):
    t = rng.randint(10, 40)
    k = rng.randint(1, t - 1)
    a = max(rng.randint(2, 15), t - k)
    v = k + a
    if v > 80:
        return None
    b = rng.randint(2, 9)
    return ({"k": k, "a": a, "b": b, "t": t, "v": v, "ans": v * b},
            {"k": k, "a": a, "b": b, "t": t}, v * b)


def m_means(rng):
    A = rng.randint(1, 50)
    d = rng.randint(2, 15)
    k = rng.randint(2, 10)
    B = A + (k + 1) * d
    return ({"A": A, "B": B, "k": k, "kt": k + 2, "k1": k + 1,
             "diff": B - A, "ans": d}, {"A": A, "d": d, "k": k}, d)


def m_odds(rng):
    n = rng.randint(3, 90)
    lead = rng.choice(["Tiles are laid in expanding L-shaped rings.",
                       "A number wall is built from odd-numbered bricks.",
                       "A classroom pattern uses consecutive odd blocks.",
                       "An art panel grows through a sequence of odd strips.",
                       "A puzzle asks about a run of consecutive odd values.",
                       "A staircase is numbered with consecutive odd labels.",
                       "A bead pattern follows the odd numbers.",
                       "A worksheet lists consecutive odd numbers."])
    return ({"lead": lead, "n": n, "n2": 2 * n, "last": 2 * n - 1,
             "ans": n * n}, {"n": n}, n * n)


def m_comb(rng):
    g = rng.randint(4, 30)
    b = rng.randint(3, 25)
    cg = g * (g - 1) // 2
    return ({"g": g, "b": b, "g1": g - 1, "gp": g * (g - 1),
             "cg": cg, "ans": cg * b}, {"g": g, "b": b}, cg * b)


ROLE_SCENES = [
    ("A student council election is being organised.",
     ("president", "vice president", "treasurer")),
    ("A relay team is being assembled.",
     ("first runner", "second runner", "third runner")),
    ("A ceremony needs three speakers.",
     ("first speaker", "second speaker", "third speaker")),
    ("A startup is assigning its first officers.",
     ("chief executive", "chief technology officer", "chief financial officer")),
    ("A photography club is planning a group portrait.",
     ("left photographer", "centre photographer", "right photographer")),
    ("A tournament is awarding three different titles.",
     ("gold medalist", "silver medalist", "bronze medalist")),
]


def m_perm(rng):
    n = rng.randint(10, 80)
    lead, roles = rng.choice(ROLE_SCENES)
    r1, r2, r3 = roles
    n1, n2 = n - 1, n - 2
    p1 = n * n1
    return ({"lead": lead, "n": n, "r1": r1, "r2": r2, "r3": r3,
             "n1": n1, "n2": n2, "p1": p1, "ans": p1 * n2},
            {"n": n}, p1 * n2)


PROB_LEADS = ["Each of {n} fair coins is tossed once, and heads counts as a success.",
              "Each of {n} true-or-false questions is answered at random, and a correct answer counts as a success.",
              "Each of {n} switches is set on or off independently with equal chance, and on counts as a success.",
              "Each of {n} signals is sent as a zero or a one with equal chance, and a one counts as a success.",
              "Each of {n} babies is equally likely to be a boy or a girl, and a boy counts as a success.",
              "Each of {n} free throws is made with probability one half, and a made shot counts as a success.",
              "Each of {n} two-option questions is guessed, and the right option counts as a success.",
              "Each of {n} fair coins is flipped, and tails counts as a success."]


def m_prob(rng):
    n = rng.randint(2, 8)
    k = rng.randint(0, n)
    comb = math.comb(n, k)
    total = 2 ** n
    return ({"lead": rng.choice(PROB_LEADS).format(n=n), "n": n, "k": k,
             "comb": comb, "total": total, "ans": Fraction(comb, total)},
            {"n": n, "k": k}, Fraction(comb, total))


def m_expect(rng):
    n = rng.randint(4, 20)
    m = rng.randint(1, 10)
    tries = 0
    while (m * (n + 1)) % 2 and tries < 20:
        m = rng.randint(1, 10)
        tries += 1
    if (m * (n + 1)) % 2:
        return None
    lead = rng.choice(["A fair {n}-sided die is rolled once.",
                       "A fair spinner with {n} equal sectors numbered 1 to {n} is spun once.",
                       "A bag holds tiles numbered 1 to {n} and one tile is drawn at random.",
                       "A fair {n}-sided counter is tossed once."]).format(n=n)
    s = n * (n + 1) // 2
    return ({"lead": lead, "n": n, "n1": n + 1, "m": m, "sum": s,
             "prod": n * (n + 1), "facesum": s, "avg": Fraction(n + 1, 2),
             "ans": Fraction(m * (n + 1), 2)}, {"n": n, "m": m},
            Fraction(m * (n + 1), 2))


def m_gcd_lcm(rng):
    g = rng.randint(2, 12)
    for _ in range(200):
        x = rng.randint(2, 12)
        y = rng.randint(2, 12)
        if x != y and coprime(x, y):
            break
    else:
        return None
    a = g * x
    l = g * x * y
    prod = g * l
    return ({"g": g, "l": l, "a": a, "prod": prod, "ans": g * y},
            {"g": g, "a": a, "l": l}, g * y)


def m_congruence(rng):
    m = rng.choice([5, 7, 11, 13, 17, 19, 23, 29, 31])
    a = rng.randint(2, m - 1)
    b = rng.randint(1, m - 1)
    inv = pow(a, -1, m)
    ans = (b * inv) % m
    if ans == 0:
        return None
    return ({"m": m, "a": a, "b": b, "inv": inv, "prod": a * inv,
             "bi": b * inv, "ans": ans}, {"a": a, "b": b, "m": m}, ans)


def m_factorial_exp(rng):
    p = rng.choice([2, 3, 5, 7])
    n = rng.randint(p ** 3, p ** 4 - 1)
    q1, r1 = divmod(n, p)
    q2, r2 = divmod(q1, p)
    q3, r3 = divmod(q2, p)
    return ({"p": p, "n": n, "q1": q1, "r1": r1, "q2": q2, "r2": r2,
             "q3": q3, "r3": r3, "prod1": p * q1, "prod2": p * q2,
             "prod3": p * q3, "part": q1 + q2, "ans": q1 + q2 + q3},
            {"p": p, "n": n}, q1 + q2 + q3)


def m_divisors(rng):
    p, q = rng.sample([2, 3, 5, 7], 2)
    if rng.random() < 0.5:
        p, q = q, p
    a = rng.randint(2, 6)
    b = rng.randint(1, 5)
    return ({"p": p, "q": q, "a": a, "b": b, "a1": a + 1, "b1": b + 1,
             "ans": (a + 1) * (b + 1)}, {"p": p, "q": q, "a": a, "b": b},
            (a + 1) * (b + 1))


def m_units(rng):
    b = rng.choice([2, 3, 7, 8])
    n = rng.randint(10, 250)
    cyc = [pow(b, i, 10) for i in range(1, 5)]
    r = n % 4
    r_eff = r if r else 4
    powval = b ** r_eff
    ans = powval % 10
    return ({"b": b, "n": n, "c1": cyc[0], "c2": cyc[1], "c3": cyc[2],
             "c4": cyc[3], "r": r, "r_eff": r_eff, "powval": powval,
             "ans": ans}, {"b": b, "n": n}, ans)


def m_right_area(rng):
    a = rng.randint(3, 45)
    b = rng.randint(3, 45)
    if (a * b) % 2:
        b += 1
    return ({"a": a, "b": b, "ab": a * b, "ans": Fraction(a * b, 2)},
            {"a": a, "b": b}, Fraction(a * b, 2))


def m_circle(rng):
    r = rng.randint(3, 180)
    unit = rng.choice(["cm", "m", "inches", "feet"])
    d = 2 * r
    return ({"r": r, "unit": unit, "d": d,
             "ans": Fraction(314, 100) * d}, {"r": r}, Fraction(314, 100) * d)


def m_rect_ratio(rng):
    m = rng.randint(2, 8)
    n = rng.randint(2, 8)
    if m == n:
        n = m + 1
    u = rng.randint(2, 20)
    P = 2 * (m + n) * u
    return ({"m": m, "n": n, "u": u, "P": P, "semi": P // 2,
             "parts": m + n, "l": m * u, "w": n * u, "ans": m * u * n * u},
            {"m": m, "n": n, "u": u}, m * u * n * u)


PYTH_TRIPLES = [(3, 4, 5), (5, 12, 13), (8, 15, 17), (7, 24, 25),
                (9, 40, 41), (20, 21, 29), (12, 35, 37), (28, 45, 53)]


def m_pythag(rng):
    ta, tb, tc = rng.choice(PYTH_TRIPLES)
    k = rng.randint(1, 30)
    a, b, c = ta * k, tb * k, tc * k
    return ({"a": a, "b": b, "a2": a * a, "b2": b * b, "c2": a * a + b * b,
             "c": c, "ans": c}, {"a": a, "b": b}, c)


def m_similar(rng):
    shape = rng.choice(["triangles", "rectangles", "pentagons"])
    k = rng.randint(2, 7)
    m = rng.randint(1, 5)
    n = m * k
    A = rng.randint(5, 90)
    return ({"shape": shape, "m": m, "n": n, "k": k, "k2": k * k, "A": A,
             "ans": A * k * k}, {"k": k, "A": A}, A * k * k)


def m_coord(rng):
    ta, tb, tc = rng.choice(PYTH_TRIPLES)
    k = rng.randint(1, 20)
    dx0, dy0 = ta * k, tb * k
    x1 = rng.randint(0, 60)
    y1 = rng.randint(0, 60)
    sx = rng.choice([1, -1])
    sy = rng.choice([1, -1])
    x2, y2 = x1 + sx * dx0, y1 + sy * dy0
    dx, dy = x2 - x1, y2 - y1
    return ({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "dx": dx, "dy": dy,
             "dx2": dx * dx, "dy2": dy * dy, "c2": dx * dx + dy * dy,
             "c": tc * k, "ans": tc * k}, {"x1": x1, "y1": y1, "x2": x2,
                                            "y2": y2}, tc * k)


def m_round_trip(rng):
    for _ in range(400):
        v1 = rng.randint(20, 90)
        v2 = rng.randint(20, 90)
        if v1 == v2:
            continue
        if (2 * v1 * v2) % (v1 + v2) == 0:
            break
    else:
        return None
    L = v1 * v2 // math.gcd(v1, v2)
    D = L * rng.randint(1, 12)
    if D > 400000:
        return None
    t1, t2 = D // v1, D // v2
    return ({"v1": v1, "v2": v2, "D": D, "t1": t1, "t2": t2,
             "tt": t1 + t2, "D2": 2 * D,
             "ans": Fraction(2 * v1 * v2, v1 + v2)},
            {"v1": v1, "v2": v2, "D": D}, Fraction(2 * v1 * v2, v1 + v2))


def m_compound(rng):
    P = rng.randrange(200, 20001, 100)
    r = rng.choice([10, 20, 50])
    f = Fraction(100 + r, 100)
    v1 = P * f
    return ({"P": P, "r": r, "rp": Fraction(r, 100), "f": f, "v1": v1,
             "ans": v1 * f}, {"P": P, "r": r}, v1 * f)


def m_reverse_discount(rng):
    d = rng.choice([10, 20, 25, 50])
    O = rng.randrange(200, 20001, 100)
    rem = 100 - d
    p = O * rem // 100
    return ({"d": d, "rem": rem, "p": p, "frac": Fraction(rem, 100),
             "ans": O}, {"d": d, "p": p}, O)


MATH_BUILDERS = {
    "sys2_sum_diff": m_sys2_sum_diff,
    "sys2_ticket_revenue": m_sys2_ticket,
    "quad_factor_integer_roots": m_quad_roots,
    "quad_vertex_max_height": m_vertex,
    "inequality_compound_count": m_ineq,
    "abs_equation_solutions": m_abs,
    "log_exp_simplify": m_log,
    "piecewise_compose": m_piecewise,
    "seq_insert_arith_means": m_means,
    "seq_sum_first_n_odds": m_odds,
    "comb_committee_mixed": m_comb,
    "perm_office_slate": m_perm,
    "prob_exact_successes": m_prob,
    "expect_uniform_payout": m_expect,
    "gcd_lcm_find_other": m_gcd_lcm,
    "mod_linear_congruence": m_congruence,
    "factorial_prime_exponent": m_factorial_exp,
    "divisor_count_factorized": m_divisors,
    "units_digit_power_cycle": m_units,
    "geo_right_triangle_area": m_right_area,
    "geo_circle_circumference": m_circle,
    "geo_rectangle_perimeter_ratio": m_rect_ratio,
    "geo_pythagorean_hypotenuse": m_pythag,
    "geo_similar_area_scale": m_similar,
    "geo_coordinate_distance": m_coord,
    "rate_round_trip_average": m_round_trip,
    "percent_compound_interest_2y": m_compound,
    "percent_reverse_discount": m_reverse_discount,
}


# ----------------------------------------------------------------- code builders
def _ref_merge(intervals):
    items = sorted([list(p) for p in intervals])
    merged = [items[0][:]]
    for s, e in items[1:]:
        if s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return merged


def c_unique(rng):
    out = []
    for _ in range(3):
        vals = [rng.randint(0, 9) for _ in range(rng.randint(4, 12))]
        exp = []
        for v in vals:
            if v not in exp:
                exp.append(v)
        out.append("assert unique_in_order(%r) == %r" % (vals, exp))
    return out


def c_merge(rng):
    out = []
    for _ in range(3):
        iv = []
        for _ in range(rng.randint(3, 5)):
            s = rng.randint(0, 30)
            iv.append([s, s + rng.randint(0, 9)])
        out.append("assert merge_intervals(%r) == %r" % (iv, _ref_merge(iv)))
    return out


def c_count(rng):
    alphabet = "abcXYZ0123 _-!"
    out = []
    for _ in range(3):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(5, 15)))
        exp = (sum(1 for ch in text if ch.isupper()),
               sum(1 for ch in text if ch.islower()),
               sum(1 for ch in text if ch.isdigit()))
        out.append("assert count_case_digits(%r) == %r" % (text, exp))
    return out


def c_group(rng):
    out = []
    for _ in range(3):
        nums = [rng.randint(-20, 40) for _ in range(rng.randint(4, 10))]
        exp = {"even": [v for v in nums if v % 2 == 0],
               "odd": [v for v in nums if v % 2 != 0]}
        out.append("assert group_by_parity(%r) == %r" % (nums, exp))
    return out


def c_window(rng):
    out = []
    for _ in range(3):
        vals = [rng.randint(0, 50) for _ in range(rng.randint(5, 12))]
        k = rng.randint(2, 4)
        exp = [max(vals[i:i + k]) for i in range(len(vals) - k + 1)]
        out.append("assert window_maxima(%r, %d) == %r" % (vals, k, exp))
    return out


def c_bsearch(rng):
    out = []
    for _ in range(3):
        vals = sorted(rng.sample(range(0, 50), rng.randint(5, 10)))
        target = rng.randint(0, 50)
        exp = next((i for i, v in enumerate(vals) if v >= target), len(vals))
        out.append("assert first_at_least(%r, %d) == %d" % (vals, target, exp))
    return out


def c_factorial(rng):
    out = []
    for _ in range(3):
        n = rng.randint(0, 9)
        out.append("assert factorial_recursive(%d) == %d" % (n, math.factorial(n)))
    return out


def c_fib(rng):
    def fib(n):
        a, b = 0, 1
        for _ in range(n):
            a, b = b, a + b
        return a
    out = []
    for _ in range(3):
        n = rng.randint(0, 14)
        out.append("assert fib_recursive(%d) == %d" % (n, fib(n)))
    return out


def c_transpose(rng):
    out = []
    for _ in range(3):
        rows = rng.randint(2, 4)
        cols = rng.randint(2, 4)
        mat = [[rng.randint(0, 9) for _ in range(cols)] for _ in range(rows)]
        exp = [list(r) for r in zip(*mat)]
        out.append("assert transpose_matrix(%r) == %r" % (mat, exp))
    return out


CODE_GENS = {
    "code_unique_in_order": c_unique,
    "code_merge_intervals": c_merge,
    "code_count_case_digits": c_count,
    "code_group_by_parity": c_group,
    "code_sliding_window_max": c_window,
    "code_first_at_least": c_bsearch,
    "code_factorial_recursive": c_factorial,
    "code_fib_recursive": c_fib,
    "code_transpose_matrix": c_transpose,
}


def instantiate_math(fam, rng):
    fn = MATH_BUILDERS[fam["family"]]
    for _ in range(400):
        out = fn(rng)
        if not out:
            continue
        ctx, params, ans = out
        if abs(Fraction(ans)) > MAX_ABS:
            continue
        try:
            c = {k: (fmt(v) if isinstance(v, (int, float, Fraction)) else str(v))
                 for k, v in ctx.items()}
            c["ans"] = fmt(ans)
            q = fam["template"].format(**c)
            steps = [s.format(**c) for s in fam["steps"]]
        except Exception:
            continue
        if any("{" in x or "}" in x for x in [q] + steps):
            continue
        text = ("Question: " + q + "\nLet me solve step by step.\n" +
                "\n".join("Step %d: %s" % (i, s) for i, s in enumerate(steps, 1)) +
                "\nThe answer is " + fmt(ans) + ".")
        return {"text": text, "question": q, "answer": fmt(ans),
                "family": fam["family"], "kind": "math", "params": params,
                "type": "math_stage4"}
    return None


def instantiate_code(fam, rng):
    gen = CODE_GENS[fam["family"]]
    for _ in range(120):
        asserts = gen(rng)
        if not asserts or len(asserts) != 3:
            continue
        ns = {}
        try:
            exec(fam["code"], ns)
            for a in asserts:
                exec(a, ns)
        except Exception:
            continue
        text = ("Question: " + fam["description"] + "\nAnswer:\n" +
                fam["code"] + "\n\n" + "\n".join(asserts))
        return {"text": text, "question": fam["description"],
                "answer": fam["code"], "family": fam["family"],
                "kind": "code", "asserts": asserts, "type": "code_stage4"}
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--templates", default=TEMPLATES)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--target", type=int, default=9000)
    ap.add_argument("--seed", type=int, default=20261205)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    fams = json.load(open(a.templates, encoding="utf-8"))
    math_fams = [f for f in fams if f["kind"] == "math"]
    code_fams = [f for f in fams if f["kind"] == "code"]
    print("[gen4] %d families (%d math, %d code)" %
          (len(fams), len(math_fams), len(code_fams)), flush=True)

    rows, seen, per_fam = [], set(), {f["family"]: 0 for f in fams}

    def add(row):
        if row is None or row["text"] in seen:
            return False
        seen.add(row["text"])
        rows.append(row)
        per_fam[row["family"]] += 1
        return True

    # Pass 1: quotas.
    for fam in fams:
        quota = int(fam.get("quota", 300))
        got, tries = 0, 0
        while got < quota and tries < quota * 60:
            tries += 1
            row = (instantiate_math(fam, rng) if fam["kind"] == "math"
                   else instantiate_code(fam, rng))
            if add(row):
                got += 1
        print("[gen4] %-32s %d" % (fam["family"], got), flush=True)

    # Pass 2: top up from math families until target.
    round_no = 0
    while len(rows) < a.target and round_no < 30:
        round_no += 1
        progressed = False
        for fam in math_fams:
            if len(rows) >= a.target:
                break
            got, tries = 0, 0
            while got < 25 and tries < 3000:
                tries += 1
                if add(instantiate_math(fam, rng)):
                    got += 1
            if got:
                progressed = True
        if not progressed:
            break

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("[gen4] wrote %d unique rows -> %s" % (len(rows), a.out), flush=True)
    print("[gen4] summary " + json.dumps(
        {"families": len(fams), "rows": len(rows), "per_family": per_fam},
        ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
