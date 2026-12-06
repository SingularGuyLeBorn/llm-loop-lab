"""Stage-5 deterministic generator: brand-new math and coding families.

Every answer is computed from sampled integers by this file; no model is used.
Math rows follow the project CoT format
    "Question: <q>\nLet me solve step by step.\nStep k: ...\nThe answer is <ans>."
Code rows follow the code-task format
    "Question: <q>\nAnswer:\n<def>\n\n<assert>\n<assert>\n<assert>".
"""
import argparse
import json
import math
import os
import random
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "data", "synthesis", "generated", "gen_stage5_cot.jsonl")
MAX_ABS = 10 ** 6

LEADS = [
    "On a practice worksheet", "During a maths club warm-up", "In a weekend puzzle column",
    "While preparing for a quiz", "At an after-school study group", "In a recreational maths letter",
    "During a teacher's review session", "On a community handout", "In a puzzle book chapter",
    "At a training camp", "During a lunchtime brain teaser", "On a revision card",
    "In an enrichment class", "At a library study table", "During a contest preparation hour",
    "On a home practice sheet", "In a tutor's example set", "At a science fair maths booth",
    "During a rainy afternoon lesson", "In a school newsletter challenge", "On a study blog",
    "At a family game night", "During a maths relay round", "In a classroom warm-up",
    "On a museum activity card", "At a online learning forum", "During a summer revision course",
    "In a hobbyist problem set", "At a peer tutoring session", "On a printed problem sheet",
]

FLAVORS = [
    "hats", "coats", "letters", "seats", "gifts", "badges", "keys", "books", "cups", "tickets",
    "photos", "medals", "pens", "mugs", "caps", "cards", "bags", "tools", "toys", "flags",
    "buttons", "ribbons", "stickers", "pencils",
]


def fmt(v):
    """Exact, deterministic rendering: int, terminating decimal, or p/q fraction."""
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
        return "%d/%d" % (f.numerator, f.denominator)
    k = max(a, b)
    scaled = abs(f.numerator) * (10 ** k) // f.denominator
    s = str(scaled).rjust(k + 1, "0")
    out = (s[:-k] + "." + s[-k:]) if k else s
    out = out.rstrip("0").rstrip(".")
    if out in ("", "-"):
        out = "0"
    return ("-" if f.numerator < 0 else "") + out


# --------------------------------------------------------------- math builders
def b_crt(rng):
    m1, m2 = rng.sample([5, 7, 9, 11, 13, 16, 17, 19, 23, 25, 29], 2)
    if math.gcd(m1, m2) != 1:
        return None
    a1, a2 = rng.randint(1, m1 - 1), rng.randint(1, m2 - 1)
    inv = pow(m1 % m2, -1, m2)
    diff, kk, k0 = a2 - a1, (a2 - a1) * inv, ((a2 - a1) * inv) % m2
    x0, M, prod = a1 + m1 * k0, m1 * m2, m1 * inv
    mk = m1 * k0
    assert x0 % m1 == a1 and x0 % m2 == a2 and prod % m2 == 1
    ctx = dict(lead=rng.choice(LEADS), m1=m1, m2=m2, a1=a1, a2=a2, M=M, inv=inv,
               prod=prod, diff=diff, kk=kk, k0=k0, mk=mk, x0=x0)
    steps = [
        "Since {m1} and {m2} share no common factor, work modulo their product.",
        "Their product is {m1} * {m2} = {M}.",
        "Write the unknown as {a1} plus {m1} times an integer k.",
        "Reducing modulo {m2} gives k congruent to {a2} minus {a1} = {diff}, up to {m2}.",
        "The inverse of {m1} modulo {m2} is {inv} because {m1} * {inv} = {prod}.",
        "Indeed {prod} mod {m2} = 1.",
        "Multiply the difference by the inverse: {diff} * {inv} = {kk}.",
        "Reduce it: {kk} mod {m2} = {k0}.",
        "Then {m1} * {k0} = {mk}.",
        "Add the first residue: {a1} + {mk} = {x0}.",
        "So the smallest positive solution is {ans}.",
    ]
    return ctx, {"m1": m1, "m2": m2, "a1": a1, "a2": a2}, x0, steps


def b_totient(rng):
    p, q = rng.sample([2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37], 2)
    a, b = rng.randint(1, 3), rng.randint(1, 3)
    n = p ** a * q ** b
    if n > 200000:
        return None
    pm, pp, qm, qq = p - 1, p ** (a - 1), q - 1, q ** (b - 1)
    cp, cq, phi = pm * pp, qm * qq, pm * pp * qm * qq
    ctx = dict(lead=rng.choice(LEADS), p=p, q=q, a=a, b=b, n=n, pm=pm, pp=pp,
               qm=qm, qq=qq, cp=cp, cq=cq, phi=phi)
    steps = [
        "Factor the modulus as a power {a} of {p} times a power {b} of {q}.",
        "The first prime contributes {pm} * {pp} = {cp}.",
        "The second prime contributes {qm} * {qq} = {cq}.",
        "Euler's totient multiplies the two contributions: {cp} * {cq} = {phi}.",
        "So the totient of {n} is {ans}.",
    ]
    return ctx, {"n": n}, phi, steps


def b_gcdlcm(rng):
    # Distinct primes guarantee l/g = x*y has a UNIQUE non-trivial coprime factorization.
    primes = [2, 3, 5, 7, 11, 13, 17, 19, 23]
    g = rng.randint(2, 15)
    x, y = sorted(rng.sample(primes, 2))
    a, b, l = g * x, g * y, g * x * y
    gl, ab, xy, xs = g * l, a * b, x * y, x + y
    ans = a + b
    ctx = dict(lead=rng.choice(LEADS), g=g, x=x, y=y, a=a, b=b, l=l,
               gl=gl, ab=ab, xy=xy, xs=xs)
    steps = [
        "Divide lcm by gcd to get the coprime cofactor product: {l} / {g} = {xy}.",
        "Since neither integer equals {g}, factor {xy} into two factors greater than 1: {x} * {y} = {xy}.",
        "Scale by the gcd: {g} * {x} = {a} and {g} * {y} = {b}.",
        "Check: gcd({a}, {b}) = {g} and lcm({a}, {b}) = {l}.",
        "Their sum is {a} + {b} = {ans}.",
    ]
    return ctx, {"g": g, "l": l, "x": x, "y": y}, ans, steps


def b_stars(rng):
    k, n = rng.randint(2, 6), rng.randint(1, 30)
    N, R, nk = n + k - 1, k - 1, n + k
    ans = math.comb(N, R)
    ctx = dict(lead=rng.choice(LEADS), k=k, n=n, N=N, R=R, nk=nk)
    steps = [
        "Think of placing {n} identical counters into {k} distinct boxes, empty boxes allowed.",
        "First combine the counts: {n} + {k} = {nk}.",
        "Then subtract one: {nk} - 1 = {N}.",
        "The number of dividers is {k} - 1 = {R}.",
        "Stars and bars gives the binomial coefficient C({N}, {R}).",
        "So the number of distributions is {ans}.",
    ]
    return ctx, {"n": n, "k": k}, ans, steps


def b_incl(rng):
    a, b = rng.choice([(3, 4), (2, 5), (3, 5), (4, 7), (5, 6), (2, 7),
                       (3, 7), (5, 7), (7, 9), (8, 9)])
    t = rng.randint(2, 200)
    N, ab, qa, qb, qab, s = a * b * t, a * b, b * t, a * t, t, b * t + a * t
    ans = s - qab
    ctx = dict(lead=rng.choice(LEADS), a=a, b=b, N=N, ab=ab, qa=qa,
               qb=qb, qab=qab, s=s)
    steps = [
        "Count integers from 1 through {N} divisible by {a} or by {b}.",
        "The multiples of {a} number {N} / {a} = {qa}.",
        "The multiples of {b} number {N} / {b} = {qb}.",
        "The common multiple is {a} * {b} = {ab}.",
        "So subtract the double count: {N} / {ab} = {qab}.",
        "Add the first two counts: {qa} + {qb} = {s}.",
        "Remove the double count: {s} - {qab} = {ans}.",
    ]
    return ctx, {"N": N, "a": a, "b": b}, ans, steps


def b_derange(rng):
    n = rng.randint(3, 9)
    d = [0, 1]
    for k in range(3, n + 1):
        d.append((k - 1) * (d[-1] + d[-2]))
    dprev, dprev2 = d[n - 2], d[n - 3]
    s, nm1 = dprev + dprev2, n - 1
    ans = nm1 * s
    ctx = dict(lead=rng.choice(LEADS), flavor=rng.choice(FLAVORS), n=n,
               dprev=dprev, dprev2=dprev2, s=s, nm1=nm1)
    steps = [
        "The count depends only on how many objects are scrambled.",
        "A derangement leaves none of the {n} objects in its own place.",
        "We start from D_1 = 0 and D_2 = 1.",
        "The recurrence is D(k) = (k minus 1) times the sum of D(k-1) and D(k-2).",
        "The two earlier values are {dprev} and {dprev2}.",
        "Add them: {dprev} + {dprev2} = {s}.",
        "Multiply by one less than the count: {nm1} * {s} = {ans}.",
    ]
    return ctx, {"n": n}, ans, steps


def b_bayes(rng):
    a, b, c, d = [rng.randint(1, 7) for _ in range(4)]
    na, nb = a + b, c + d
    X, Y, S = a * nb, c * na, a * nb + c * na
    ans = Fraction(X, S)
    ctx = dict(lead=rng.choice(LEADS), a=a, b=b, c=c, d=d, na=na, nb=nb,
               X=X, Y=Y, S=S)
    steps = [
        "The two urns are chosen with equal chance.",
        "Urn A holds {a} red and {b} blue balls, urn B holds {c} red and {d} blue balls.",
        "A red ball was drawn, so we reweight the two urns.",
        "Weight for urn A: {a} * {nb} = {X}.",
        "Weight for urn B: {c} * {na} = {Y}.",
        "The total weight is {X} + {Y} = {S}.",
        "So the conditional probability is {ans}.",
    ]
    return ctx, {"a": a, "b": b, "c": c, "d": d}, ans, steps


def b_cond(rng):
    r, b, g = rng.randint(2, 12), rng.randint(2, 12), rng.randint(1, 9)
    rb, tot = r + b, r + b + g
    ans = Fraction(r, rb)
    ctx = dict(lead=rng.choice(LEADS), flavor=rng.choice(FLAVORS), r=r, b=b,
               g=g, rb=rb, tot=tot)
    steps = [
        "A bag contains {r} red, {b} blue and {g} green {flavor}.",
        "Ignoring the green ones leaves {r} + {b} = {rb} possibilities.",
        "Counting every marble gives {rb} + {g} = {tot} possibilities.",
        "Among the non-green ones the red share is {ans}.",
    ]
    return ctx, {"r": r, "b": b, "g": g}, ans, steps


def b_expect_binom(rng):
    b = rng.choice([2, 4, 5, 10])
    a, n = rng.randint(1, b - 1), rng.randint(2, 20)
    p, np = Fraction(a, b), Fraction(n * a, b)
    ctx = dict(lead=rng.choice(LEADS), a=a, b=b, n=n, p=p, np=np)
    steps = [
        "Each independent trial succeeds with probability {a} / {b} = {p}.",
        "So one trial contributes an expected {p} successes.",
        "By linearity of expectation, {n} trials give {n} * {p} = {np}.",
        "Hence the expected number of successes is {ans}.",
    ]
    return ctx, {"n": n, "a": a, "b": b}, np, steps


def b_vieta(rng):
    r1 = rng.randint(1, 25)
    r2 = rng.randint(r1 + 1, 30)
    s, p = r1 + r2, r1 * r2
    s2, twice, ans = s * s, 2 * p, s * s - 2 * p
    ctx = dict(lead=rng.choice(LEADS), r1=r1, r2=r2, s=s, p=p, s2=s2, twice=twice)
    steps = [
        "By Vieta's formulas for x^2 - {s}x + {p} = 0, the sum of roots is s = {s} and the product is p = {p}.",
        "Square the sum: {s} * {s} = {s2}.",
        "Twice the product is 2 * {p} = {twice}.",
        "Subtract to get r1^2 + r2^2 = s^2 - 2p = {s2} - {twice} = {ans}.",
    ]
    return ctx, {"r1": r1, "r2": r2, "s": s, "p": p}, ans, steps


def b_remainder(rng):
    c3, c2, c1, c0 = [rng.randint(0, 15) for _ in range(4)]
    if c3 == 0:
        c3 = 1
    a = rng.randint(1, 9)
    h1 = c3 * a
    h2 = h1 + c2
    h3 = h2 * a
    h4 = h3 + c1
    h5 = h4 * a
    ans = h5 + c0
    ctx = dict(lead=rng.choice(LEADS), c3=c3, c2=c2, c1=c1, c0=c0, a=a,
               h1=h1, h2=h2, h3=h3, h4=h4, h5=h5)
    steps = [
        "The remainder theorem says the answer is the polynomial evaluated at {a}.",
        "Horner step one: {c3} * {a} = {h1}.",
        "Add the next coefficient: {h1} + {c2} = {h2}.",
        "Multiply again: {h2} * {a} = {h3}.",
        "Add the next coefficient: {h3} + {c1} = {h4}.",
        "Multiply again: {h4} * {a} = {h5}.",
        "Add the constant term: {h5} + {c0} = {ans}.",
    ]
    return ctx, {"c3": c3, "c2": c2, "c1": c1, "c0": c0, "a": a}, ans, steps


def b_telescope(rng):
    n = rng.randint(2, 60)
    N = n + 1
    ans = Fraction(n, N)
    ctx = dict(lead=rng.choice(LEADS), n=n, N=N)
    steps = [
        "A fraction with denominator k times (k+1) splits into 1/k minus 1/(k+1).",
        "In the long sum every middle piece cancels with its neighbour.",
        "The final denominator is {n} + 1 = {N}.",
        "The surviving numerator is {N} - 1 = {n}.",
        "So the total of the series is {ans}.",
    ]
    return ctx, {"n": n}, ans, steps


def b_recurrence(rng):
    for _ in range(300):
        p, q, n = rng.randint(1, 3), rng.randint(1, 3), rng.randint(5, 12)
        seq = [0, 1, 1]
        for k in range(3, n + 1):
            seq.append(p * seq[-1] + q * seq[-2])
        if abs(seq[n]) <= MAX_ABS:
            break
    else:
        return None
    A, B = seq[n - 1], seq[n - 2]
    pa, qb, ans = p * A, q * B, seq[n]
    ctx = dict(lead=rng.choice(LEADS), p=p, q=q, n=n, A=A, B=B, pa=pa, qb=qb)
    steps = [
        "The sequence begins with 1 and 1.",
        "Each later term is {p} times the previous term plus {q} times the term before it.",
        "The two most recent terms are {A} and {B}.",
        "Compute {p} * {A} = {pa}.",
        "Compute {q} * {B} = {qb}.",
        "Their sum is {pa} + {qb} = {ans}.",
    ]
    return ctx, {"p": p, "q": q, "n": n}, ans, steps


def b_det2(rng):
    a, b, c, d = [rng.randint(-9, 9) for _ in range(4)]
    ad, bc, ans = a * d, b * c, a * d - b * c
    ctx = dict(lead=rng.choice(LEADS), a=a, b=b, c=c, d=d, ad=ad, bc=bc)
    steps = [
        "For a two by two matrix the determinant is the first diagonal minus the second.",
        "Compute {a} * {d} = {ad}.",
        "Compute {b} * {c} = {bc}.",
        "Subtract: {ad} - {bc} = {ans}.",
    ]
    return ctx, {"a": a, "b": b, "c": c, "d": d}, ans, steps


def b_det3(rng):
    m = [[rng.randint(-5, 5) for _ in range(3)] for _ in range(3)]
    a, b, c = m[0]
    d, e, f = m[1]
    g, h, i = m[2]
    ei, fh, m1 = e * i, f * h, e * i - f * h
    di, fg, m2 = d * i, f * g, d * i - f * g
    dh, eg, m3 = d * h, e * g, d * h - e * g
    t1, t2, t3 = a * m1, b * m2, c * m3
    u, ans = t1 - t2, t1 - t2 + t3
    ctx = dict(lead=rng.choice(LEADS), a=a, b=b, c=c, d=d, e=e, f=f, g=g, h=h, i=i,
               ei=ei, fh=fh, m1=m1, di=di, fg=fg, m2=m2, dh=dh, eg=eg, m3=m3,
               t1=t1, t2=t2, t3=t3, u=u)
    steps = [
        "Expand the three by three determinant along the first row.",
        "First minor: {e} * {i} = {ei} and {f} * {h} = {fh}, so {ei} - {fh} = {m1}.",
        "Second minor: {d} * {i} = {di} and {f} * {g} = {fg}, so {di} - {fg} = {m2}.",
        "Third minor: {d} * {h} = {dh} and {e} * {g} = {eg}, so {dh} - {eg} = {m3}.",
        "Weight the first minor: {a} * {m1} = {t1}.",
        "Weight the second minor: {b} * {m2} = {t2}.",
        "Weight the third minor: {c} * {m3} = {t3}.",
        "Alternate the signs: {t1} - {t2} = {u}.",
        "Finish the expansion: {u} + {t3} = {ans}.",
    ]
    return ctx, {"m": m}, ans, steps


def b_dot(rng):
    a, b, c, d = [rng.randint(-12, 12) for _ in range(4)]
    ac, bd, ans = a * c, b * d, a * c + b * d
    ctx = dict(lead=rng.choice(LEADS), a=a, b=b, c=c, d=d, ac=ac, bd=bd)
    steps = [
        "A dot product adds the products of matching components.",
        "First components: {a} * {c} = {ac}.",
        "Second components: {b} * {d} = {bd}.",
        "Add them: {ac} + {bd} = {ans}.",
    ]
    return ctx, {"a": a, "b": b, "c": c, "d": d}, ans, steps


def b_vmagnitude(rng):
    ta, tb, tc = rng.choice([(3, 4, 5), (5, 12, 13), (8, 15, 17), (7, 24, 25),
                             (9, 40, 41), (20, 21, 29)])
    k = rng.randint(1, 9)
    a, b = ta * k, tb * k
    a2, b2, c2, ans = a * a, b * b, a * a + b * b, tc * k
    ctx = dict(lead=rng.choice(LEADS), a=a, b=b, a2=a2, b2=b2, c2=c2)
    steps = [
        "The vector has components {a} and {b}.",
        "Square the first component: {a} * {a} = {a2}.",
        "Square the second component: {b} * {b} = {b2}.",
        "Add the squares: {a2} + {b2} = {c2}.",
        "The length of the vector is {ans}.",
    ]
    return ctx, {"a": a, "b": b}, ans, steps


def b_shoelace(rng):
    for _ in range(300):
        x1, y1 = rng.randint(0, 14), rng.randint(0, 14)
        x2, y2 = rng.randint(0, 14), rng.randint(0, 14)
        x3, y3 = rng.randint(0, 14), rng.randint(0, 14)
        d1, d2, d3 = y2 - y3, y3 - y1, y1 - y2
        t1, t2, t3 = x1 * d1, x2 * d2, x3 * d3
        s1, s2 = t1 + t2, t1 + t2 + t3
        if s2 != 0:
            break
    else:
        return None
    A2 = abs(s2)
    ans = Fraction(A2, 2)
    ctx = dict(lead=rng.choice(LEADS), x1=x1, y1=y1, x2=x2, y2=y2, x3=x3, y3=y3,
               d1=d1, d2=d2, d3=d3, t1=t1, t2=t2, t3=t3, s1=s1, s2=s2)
    steps = [
        "Use the shoelace formula for a triangle with vertices at the three grid points.",
        "First difference: {y2} - {y3} = {d1}.",
        "First product: {x1} * {d1} = {t1}.",
        "Second difference: {y3} - {y1} = {d2}.",
        "Second product: {x2} * {d2} = {t2}.",
        "Third difference: {y1} - {y2} = {d3}.",
        "Third product: {x3} * {d3} = {t3}.",
        "Add the first two products: {t1} + {t2} = {s1}.",
        "Add the third product: {s1} + {t3} = {s2}.",
        "Halve the magnitude of that sum; the area is {ans}.",
    ]
    return ctx, {"pts": [[x1, y1], [x2, y2], [x3, y3]]}, ans, steps


def b_midpoint(rng):
    x1, y1 = rng.randint(-25, 25), rng.randint(-25, 25)
    x2 = x1 + 2 * rng.randint(-12, 12)
    y2 = y1 + 2 * rng.randint(-12, 12)
    sx, sy = x1 + x2, y1 + y2
    mx, my, ans = sx // 2, sy // 2, sx // 2 + sy // 2
    ctx = dict(lead=rng.choice(LEADS), x1=x1, y1=y1, x2=x2, y2=y2,
               sx=sx, sy=sy, mx=mx, my=my)
    steps = [
        "The midpoint averages the two x values and the two y values.",
        "Add the x values: {x1} + {x2} = {sx}.",
        "Average them: {sx} / 2 = {mx}.",
        "Add the y values: {y1} + {y2} = {sy}.",
        "Average them: {sy} / 2 = {my}.",
        "Add the two midpoint coordinates: {mx} + {my} = {ans}.",
    ]
    return ctx, {"x1": x1, "y1": y1, "x2": x2, "y2": y2}, ans, steps


def b_logeq(rng):
    b, k = rng.choice([2, 3, 5]), rng.randint(2, 7)
    p, prev = [1, b], b
    for _ in range(2, k + 1):
        p.append(prev * b)
        prev = p[-1]
    ans = p[k]
    ctx = dict(lead=rng.choice(LEADS), b=b, k=k)
    steps = [
        "Rewrite the logarithmic statement in exponential form.",
        "The unknown equals {b} raised to the power {k}.",
    ]
    prev = b
    for i in range(2, k + 1):
        cur = p[i]
        ctx["q%d" % (i - 1)] = prev
        ctx["p%d" % i] = cur
        steps.append("Multiply: {q%d} * {b} = {p%d}." % (i - 1, i))
        prev = cur
    steps.append("So the exact value of the unknown is {ans}.")
    return ctx, {"b": b, "k": k}, ans, steps


def b_expeq(rng):
    b, k = rng.choice([2, 3, 5]), rng.randint(2, 7)
    N = b ** k
    if N > MAX_ABS:
        return None
    ctx = dict(lead=rng.choice(LEADS), b=b, k=k, N=N)
    steps = ["Express {N} as a power of {b} by dividing it down repeatedly."]
    cur = N
    for i in range(k):
        nxt = cur // b
        ctx["n%d" % i], ctx["q%d" % i] = cur, nxt
        steps.append("Divide: {n%d} / {b} = {q%d}." % (i, i))
        cur = nxt
    steps.append("After {k} divisions the value is 1, so the exponent is {ans}.")
    return ctx, {"b": b, "N": N}, k, steps


def b_amgm(rng):
    t = rng.randint(2, 25)
    a, ans = t * t, 2 * t
    ctx = dict(lead=rng.choice(LEADS), t=t, a=a)
    steps = [
        "For a positive quantity the sum with its reciprocal multiple is smallest when the terms match.",
        "The balance point squared is {t} * {t} = {a}.",
        "At the minimum the two terms are equal, so {t} + {t} = {ans}.",
        "Thus the least possible value of the expression is {ans}.",
    ]
    return ctx, {"t": t}, ans, steps


def b_maxprod(rng):
    S = 2 * rng.randint(2, 40)
    h, ans = S // 2, (S // 2) ** 2
    ctx = dict(lead=rng.choice(LEADS), S=S, h=h)
    steps = [
        "For a fixed sum the product is greatest when the two numbers are equal.",
        "Split the sum evenly: {S} / 2 = {h}.",
        "Multiply the equal parts: {h} * {h} = {ans}.",
        "So the greatest possible product is {ans}.",
    ]
    return ctx, {"S": S}, ans, steps


def b_base2dec(rng):
    b = rng.choice([2, 3, 4, 5, 6, 7, 8, 9, 16])
    length = rng.randint(3, 6)
    digits = [rng.randint(1, b - 1)] + [rng.randint(0, b - 1) for _ in range(length - 1)]
    symbol = lambda d: str(d) if d < 10 else chr(55 + d)
    numeral = "".join(symbol(d) for d in digits)
    v = 0
    ctx = dict(lead=rng.choice(LEADS), b=b, s=numeral)
    steps = ["Read the numeral from left to right, carrying a running value in base {b}."]
    for idx, d in enumerate(digits):
        vb, v2 = v * b, v * b + d
        ctx["v%d" % idx], ctx["d%d" % idx] = v, d
        ctx["vb%d" % idx], ctx["v2%d" % idx] = vb, v2
        steps.append("Scale the running value: {v%d} * {b} = {vb%d}." % (idx, idx))
        steps.append("Add the next digit: {vb%d} + {d%d} = {v2%d}." % (idx, idx, idx))
        v = v2
    ans = v
    steps.append("So the ordinary decimal value is {ans}.")
    return ctx, {"b": b, "numeral": numeral}, ans, steps


def b_dec2base(rng):
    b, N = rng.randint(2, 9), rng.randint(20, 8000)
    cur, digs = N, []
    ctx = dict(lead=rng.choice(LEADS), b=b, N=N)
    steps = ["Rewrite {N} in base {b} using repeated division."]
    while cur:
        q, r = divmod(cur, b)
        digs.append(r)
        idx = len(digs) - 1
        prod = b * q
        ctx["n%d" % idx], ctx["q%d" % idx] = cur, q
        ctx["prod%d" % idx], ctx["r%d" % idx] = prod, r
        steps.append("Since {b} * {q%d} = {prod%d}, the remainder is {n%d} - {prod%d} = {r%d}."
                     % (idx, idx, idx, idx, idx))
        cur = q
    ans = sum(digs)
    ctx["digs"] = "".join(map(str, reversed(digs)))
    steps.append("Reading the remainders backwards gives base {b} digits whose sum is {ans}.")
    return ctx, {"b": b, "N": N}, ans, steps


def b_modexp(rng):
    m = rng.choice([7, 11, 13, 17, 19, 23, 29, 31, 97, 101])
    a, n = rng.randint(2, 25), rng.randint(2, 31)
    ans = pow(a, n, m)
    res = 1 % m
    ctx = dict(lead=rng.choice(LEADS), a=a, n=n, m=m)
    steps = ["Reduce powers of {a} modulo {m} using repeated squaring."]
    for idx, bit in enumerate(bin(n)[2:]):
        before = res
        sq = before * before
        after = sq % m
        ctx["e%d" % idx], ctx["sq%d" % idx], ctx["r%d" % idx] = before, sq, after
        steps.append("Square the residue: {e%d} * {e%d} = {sq%d}." % (idx, idx, idx))
        steps.append("Reduce it: {sq%d} mod {m} = {r%d}." % (idx, idx))
        res = after
        if bit == "1":
            mul = res * a
            res2 = mul % m
            ctx["mul%d" % idx], ctx["r2_%d" % idx] = mul, res2
            steps.append("Fold in a factor: {r%d} * {a} = {mul%d}." % (idx, idx))
            steps.append("Reduce again: {mul%d} mod {m} = {r2_%d}." % (idx, idx))
            res = res2
    assert res == ans
    steps.append("So the final residue is {ans}.")
    return ctx, {"a": a, "n": n, "m": m}, ans, steps


def b_geom(rng):
    r, n = rng.randint(2, 5), rng.randint(2, 9)
    p = 1
    for _ in range(n):
        p *= r
    if p > MAX_ABS:
        return None
    pn, num, den, ans = p, p - 1, r - 1, (p - 1) // (r - 1)
    ctx = dict(lead=rng.choice(LEADS), r=r, n=n, nlast=n - 1, pn=pn, num=num, den=den)
    steps = [
        "Use the geometric series formula with ratio {r} and {n} terms.",
        "The highest power involved is {r} to the power {n}.",
    ]
    prev = 1
    ctx["g0"] = 1
    for i in range(1, n + 1):
        cur = prev * r
        ctx["g%d" % (i - 1)], ctx["g%d" % i] = prev, cur
        steps.append("Multiply: {g%d} * {r} = {g%d}." % (i - 1, i))
        prev = cur
    steps.append("Subtract one from the highest power: {pn} - 1 = {num}.")
    steps.append("Subtract one from the ratio: {r} - 1 = {den}.")
    steps.append("Divide: {num} / {den} = {ans}.")
    return ctx, {"r": r, "n": n}, ans, steps


MATH_SPECS = [
    dict(family="crt_two_congruences", category="number_theory", difficulty="hard",
         template="{lead}, a number leaves remainder {a1} on division by {m1} and remainder {a2} on division by {m2}. What is the smallest positive number with both properties?",
         build=b_crt),
    dict(family="euler_totient", category="number_theory", difficulty="hard",
         template="{lead}, how many positive integers up to {n} share no common factor with {n} other than 1? Give the exact count.",
         build=b_totient),
    dict(family="gcd_lcm_two_numbers", category="number_theory", difficulty="medium",
         template="{lead}, two positive integers strictly greater than {g} have greatest common divisor {g} and least common multiple {l}. What is the sum of those two integers?",
         build=b_gcdlcm),
    dict(family="stars_and_bars", category="combinatorics", difficulty="medium",
         template="{lead}, {n} identical tokens must be shared among {k} distinct jars and a jar may receive nothing. In how many ways can this be done?",
         build=b_stars),
    dict(family="inclusion_exclusion_divisibility", category="combinatorics", difficulty="medium",
         template="{lead}, among the integers from 1 to {N}, how many are divisible by {a} or by {b}?",
         build=b_incl),
    dict(family="derangements", category="combinatorics", difficulty="hard",
         template="{lead}, {n} {flavor} are handed back to {n} owners at random. In how many ways does no owner receive their own item?",
         build=b_derange),
    dict(family="bayes_urn_reversal", category="probability", difficulty="hard",
         template="{lead}, urn A holds {a} red and {b} blue balls and urn B holds {c} red and {d} blue balls. An urn is chosen at random and a drawn ball is red. What is the probability that urn A was chosen?",
         build=b_bayes),
    dict(family="conditional_non_green", category="probability", difficulty="medium",
         template="{lead}, a sack holds {r} red, {b} blue and {g} green {flavor}. One item is drawn and it is not green. What is the probability that it is red?",
         build=b_cond),
    dict(family="expected_successes", category="probability", difficulty="medium",
         template="{lead}, {n} independent trials are run and each succeeds with probability {a} out of {b}. What is the expected total number of successes?",
         build=b_expect_binom),
    dict(family="vieta_sum_of_squares", category="algebra", difficulty="medium",
         template="{lead}, the quadratic equation x^2 - {s}x + {p} = 0 has two real roots. What is the sum of the squares of its roots?",
         build=b_vieta),
    dict(family="remainder_theorem_eval", category="algebra", difficulty="medium",
         template="{lead}, consider the polynomial {c3}x^3 + {c2}x^2 + {c1}x + {c0}. What remainder is left when it is divided by x minus {a}?",
         build=b_remainder),
    dict(family="telescoping_unit_fractions", category="sequences", difficulty="medium",
         template="{lead}, a sum adds the fractions 1 over k times (k+1) for k from 1 to {n}. What is the exact total?",
         build=b_telescope),
    dict(family="linear_recurrence_term", category="sequences", difficulty="hard",
         template="{lead}, a sequence starts with 1, 1 and each later term is {p} times the previous term plus {q} times the term before that. What is term number {n}?",
         build=b_recurrence),
    dict(family="determinant_2x2", category="linear_algebra", difficulty="medium",
         template="{lead}, a matrix has first row [{a}, {b}] and second row [{c}, {d}]. What is its determinant?",
         build=b_det2),
    dict(family="determinant_3x3", category="linear_algebra", difficulty="hard",
         template="{lead}, a matrix has rows [{a}, {b}, {c}], [{d}, {e}, {f}] and [{g}, {h}, {i}]. Compute its determinant.",
         build=b_det3),
    dict(family="vector_dot_product", category="linear_algebra", difficulty="medium",
         template="{lead}, one arrow has components ({a}, {b}) and another has components ({c}, {d}). What is their dot product?",
         build=b_dot),
    dict(family="vector_length_pythagorean", category="geometry", difficulty="medium",
         template="{lead}, an arrow in the plane has components ({a}, {b}). What is its exact length?",
         build=b_vmagnitude),
    dict(family="shoelace_triangle_area", category="geometry", difficulty="hard",
         template="{lead}, a triangle has corners at ({x1}, {y1}), ({x2}, {y2}) and ({x3}, {y3}) on a coordinate grid. What is its area?",
         build=b_shoelace),
    dict(family="midpoint_coordinate_sum", category="geometry", difficulty="medium",
         template="{lead}, a segment joins ({x1}, {y1}) to ({x2}, {y2}). What is the sum of the coordinates of its midpoint?",
         build=b_midpoint),
    dict(family="log_equation_solve", category="algebra", difficulty="medium",
         template="{lead}, the logarithm to base {b} of an unknown number equals {k}. What is that number?",
         build=b_logeq),
    dict(family="exponent_equation_solve", category="algebra", difficulty="medium",
         template="{lead}, a number {N} is written as {b} raised to an integer power. What is that power?",
         build=b_expeq),
    dict(family="am_gm_minimum", category="inequalities", difficulty="medium",
         template="{lead}, for a positive number t, find the least possible value of t plus {a} divided by t.",
         build=b_amgm),
    dict(family="max_product_fixed_sum", category="inequalities", difficulty="medium",
         template="{lead}, two positive numbers add up to {S}. What is the greatest product they can have?",
         build=b_maxprod),
    dict(family="base_to_decimal", category="number_theory", difficulty="hard",
         template="{lead}, the base-{b} numeral {s} appears in a puzzle. What is its value written as an ordinary decimal integer?",
         build=b_base2dec),
    dict(family="decimal_to_base_digit_sum", category="number_theory", difficulty="hard",
         template="{lead}, write the decimal number {N} in base {b}. What is the sum of the digits of the result?",
         build=b_dec2base),
    dict(family="modular_exponentiation", category="number_theory", difficulty="hard",
         template="{lead}, a code club reduces {a} to the power {n} modulo {m}. What final residue do they obtain?",
         build=b_modexp),
    dict(family="geometric_series_sum", category="sequences", difficulty="medium",
         template="{lead}, a display adds the powers of {r} from exponent zero through exponent {nlast}. What total does it reach?",
         build=b_geom),
]


# --------------------------------------------------------------- code builders
def c_dp_stairs(rng):
    def ref(n):
        if n <= 2:
            return n
        a, b = 1, 2
        for _ in range(n - 2):
            a, b = b, a + b
        return b
    return ["assert climb_stairs(%d) == %d" % (n, ref(n))
            for n in sorted(rng.sample(range(1, 25), 3))]


def c_dp_maxsub(rng):
    def ref(a):
        best = cur = a[0]
        for x in a[1:]:
            cur = max(x, cur + x)
            best = max(best, cur)
        return best
    out = []
    for _ in range(3):
        a = [rng.randint(-9, 9) for _ in range(rng.randint(3, 9))]
        out.append("assert max_subarray(%r) == %d" % (a, ref(a)))
    return out


def c_overlap(rng):
    def ref(iv):
        return sum(1 for i in range(len(iv))
                   for j in range(i + 1, len(iv))
                   if max(iv[i][0], iv[j][0]) <= min(iv[i][1], iv[j][1]))
    out = []
    for _ in range(3):
        iv = []
        for _ in range(rng.randint(3, 6)):
            s = rng.randint(0, 25)
            iv.append([s, s + rng.randint(0, 12)])
        out.append("assert count_overlaps(%r) == %d" % (iv, ref(iv)))
    return out


def c_winmin(rng):
    out = []
    for _ in range(3):
        vals = [rng.randint(0, 60) for _ in range(rng.randint(5, 12))]
        k = rng.randint(2, 4)
        exp = [min(vals[i:i + k]) for i in range(len(vals) - k + 1)]
        out.append("assert window_minima(%r, %d) == %r" % (vals, k, exp))
    return out


def c_bfs(rng):
    def ref(grid, target):
        rows, cols = len(grid), len(grid[0])
        seen = {(0, 0)}
        q = [(0, 0, 0)]
        head = 0
        while head < len(q):
            r, c, depth = q[head]
            head += 1
            if (r, c) == target:
                return depth
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = r + dr, c + dc
                if (0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == 0
                        and (nr, nc) not in seen):
                    seen.add((nr, nc))
                    q.append((nr, nc, depth + 1))
        return -1
    out = []
    for _ in range(3):
        rows, cols = rng.randint(3, 5), rng.randint(3, 5)
        grid = [[1 if rng.random() < 0.25 else 0 for _ in range(cols)]
                for _ in range(rows)]
        for c in range(cols):
            grid[0][c] = 0
        for r in range(rows):
            grid[r][cols - 1] = 0
        target = (rows - 1, cols - 1)
        out.append("assert grid_distance(%r, %r) == %d" % (grid, target, ref(grid, target)))
    return out


def c_parens(rng):
    out = []
    for _ in range(3):
        s = "".join(rng.choice("()") for _ in range(rng.randint(4, 14)))
        bal, ok = 0, True
        for ch in s:
            bal += 1 if ch == "(" else -1
            if bal < 0:
                ok = False
                break
        ok = ok and bal == 0
        out.append("assert is_balanced(%r) == %r" % (s, ok))
    return out


def c_peak(rng):
    out = []
    for _ in range(3):
        n = rng.randint(5, 9)
        p = rng.randint(1, n - 2)
        step = rng.randint(2, 4)
        inc = [rng.randint(1, 6) + i * step for i in range(p + 1)]
        dec = [inc[-1] - (i + 1) * rng.randint(1, 3) for i in range(n - 1 - p)]
        arr = inc + dec
        out.append("assert peak_index(%r) == %d" % (arr, p))
    return out


CODE_SPECS = [
    dict(family="code_dp_stairs", category="coding", difficulty="medium",
         description="{lead}, a small robot climbs a staircase taking either one or two steps per move. Define climb_stairs(n) to count the distinct sequences that reach step n.",
         code=("def climb_stairs(n):\n"
               "    if n <= 2:\n"
               "        return n\n"
               "    a, b = 1, 2\n"
               "    for _ in range(n - 2):\n"
               "        a, b = b, a + b\n"
               "    return b"),
         gen=c_dp_stairs),
    dict(family="code_dp_max_subarray", category="coding", difficulty="medium",
         description="{lead}, a sensor records a short list of signed readings. Define max_subarray(nums) to return the largest sum of a contiguous block of readings.",
         code=("def max_subarray(nums):\n"
               "    best = cur = nums[0]\n"
               "    for x in nums[1:]:\n"
               "        cur = max(x, cur + x)\n"
               "        best = max(best, cur)\n"
               "    return best"),
         gen=c_dp_maxsub),
    dict(family="code_interval_overlap_pairs", category="coding", difficulty="medium",
         description="{lead}, several time slots are written as [start, end] pairs. Define count_overlaps(intervals) to count unordered pairs of slots that share at least one point.",
         code=("def count_overlaps(intervals):\n"
               "    total = 0\n"
               "    for i in range(len(intervals)):\n"
               "        for j in range(i + 1, len(intervals)):\n"
               "            a = intervals[i]\n"
               "            b = intervals[j]\n"
               "            if max(a[0], b[0]) <= min(a[1], b[1]):\n"
               "                total += 1\n"
               "    return total"),
         gen=c_overlap),
    dict(family="code_sliding_window_min", category="coding", difficulty="medium",
         description="{lead}, a gauge outputs a short series of readings. Define window_minima(vals, k) to return the minimum of each consecutive window of length k.",
         code=("def window_minima(vals, k):\n"
               "    result = []\n"
               "    for i in range(len(vals) - k + 1):\n"
               "        result.append(min(vals[i:i + k]))\n"
               "    return result"),
         gen=c_winmin),
    dict(family="code_bfs_grid_distance", category="coding", difficulty="hard",
         description="{lead}, a tiny maze uses 0 for an open cell and 1 for a wall. Define grid_distance(grid, target) to return the shortest walk length from (0,0) to target, or -1 when unreachable.",
         code=("def grid_distance(grid, target):\n"
               "    from collections import deque\n"
               "    rows, cols = len(grid), len(grid[0])\n"
               "    queue = deque([(0, 0, 0)])\n"
               "    seen = {(0, 0)}\n"
               "    while queue:\n"
               "        r, c, depth = queue.popleft()\n"
               "        if (r, c) == target:\n"
               "            return depth\n"
               "        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):\n"
               "            nr, nc = r + dr, c + dc\n"
               "            if (0 <= nr < rows and 0 <= nc < cols\n"
               "                    and grid[nr][nc] == 0 and (nr, nc) not in seen):\n"
               "                seen.add((nr, nc))\n"
               "                queue.append((nr, nc, depth + 1))\n"
               "    return -1"),
         gen=c_bfs),
    dict(family="code_stack_balanced_parens", category="coding", difficulty="medium",
         description="{lead}, a text buffer contains only round brackets. Define is_balanced(s) to return whether every opening bracket has a matching closing bracket in the correct order.",
         code=("def is_balanced(s):\n"
               "    balance = 0\n"
               "    for ch in s:\n"
               "        if ch == '(':\n"
               "            balance += 1\n"
               "        else:\n"
               "            balance -= 1\n"
               "            if balance < 0:\n"
               "                return False\n"
               "    return balance == 0"),
         gen=c_parens),
    dict(family="code_binary_search_peak", category="coding", difficulty="hard",
         description="{lead}, a hill is recorded as heights that rise and then fall. Define peak_index(arr) to return the index of the highest point using a logarithmic number of comparisons.",
         code=("def peak_index(arr):\n"
               "    lo, hi = 0, len(arr) - 1\n"
               "    while lo < hi:\n"
               "        mid = (lo + hi) // 2\n"
               "        if arr[mid] < arr[mid + 1]:\n"
               "            lo = mid + 1\n"
               "        else:\n"
               "            hi = mid\n"
               "    return lo"),
         gen=c_peak),
]


def instantiate_math(spec, rng):
    fn = spec["build"]
    for _ in range(400):
        out = fn(rng)
        if not out:
            continue
        ctx, params, ans, steps = out
        if abs(Fraction(ans)) > MAX_ABS:
            continue
        ans_s = fmt(ans)
        try:
            c = {k: (fmt(v) if isinstance(v, (int, float, Fraction)) else str(v))
                 for k, v in ctx.items()}
            c["ans"] = ans_s
            q = spec["template"].format(**c)
            made = [s.format(**c) for s in steps]
        except Exception:
            continue
        if any("{" in x or "}" in x for x in [q] + made):
            continue
        text = ("Question: " + q + "\nLet me solve step by step.\n" +
                "\n".join("Step %d: %s" % (i, s) for i, s in enumerate(made, 1)) +
                "\nThe answer is " + ans_s + ".")
        return {"text": text, "question": q, "answer": ans_s,
                "family": spec["family"], "kind": "math",
                "category": spec["category"], "difficulty": spec["difficulty"],
                "params": params, "type": "math_stage5"}
    return None


def instantiate_code(spec, rng):
    for _ in range(200):
        desc = spec["description"].format(lead=rng.choice(LEADS))
        asserts = spec["gen"](rng)
        if not asserts or len(asserts) != 3:
            continue
        ns = {}
        try:
            exec(spec["code"], ns)
            for a in asserts:
                exec(a, ns)
        except Exception:
            continue
        text = ("Question: " + desc + "\nAnswer:\n" + spec["code"] + "\n\n" +
                "\n".join(asserts))
        return {"text": text, "question": desc, "answer": spec["code"],
                "family": spec["family"], "kind": "code",
                "category": spec["category"], "difficulty": spec["difficulty"],
                "asserts": asserts, "type": "code_stage5"}
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--math-quota", type=int, default=400)
    ap.add_argument("--code-quota", type=int, default=100)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    print("[gen5] %d math families, %d code families" % (len(MATH_SPECS), len(CODE_SPECS)),
          flush=True)
    rows, seen, per = [], set(), {}
    for spec, quota in ([(s, args.math_quota) for s in MATH_SPECS] +
                        [(s, args.code_quota) for s in CODE_SPECS]):
        got, tries = 0, 0
        limit = quota * 200
        while got < quota and tries < limit:
            tries += 1
            row = (instantiate_math(spec, rng) if spec in MATH_SPECS
                   else instantiate_code(spec, rng))
            if row is None or row["text"] in seen:
                continue
            seen.add(row["text"])
            rows.append(row)
            got += 1
        per[spec["family"]] = got
        print("[gen5] %-34s %d" % (spec["family"], got), flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("[gen5] wrote %d unique rows -> %s" % (len(rows), args.out), flush=True)
    print("[gen5] summary " + json.dumps({"families": len(per), "rows": len(rows),
                                           "per_family": per}, ensure_ascii=False),
          flush=True)


if __name__ == "__main__":
    main()
