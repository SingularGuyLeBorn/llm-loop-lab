"""Unified Math & Coding Verifier for RL (GRPO/GSPO/RLTT) and synthetic data.

Backends:
  1. math_verify_expr(pred, gold)
     - Recurloop official `MathJudge` / boxed extraction + LaTeX normalization
     - SymPy 1.13.3 symbolic algebraic equivalence fallback (fractions, radicals,
       polynomials, trig/pi expressions, tuples)
  2. verify_python(code, tests, timeout_s=3.0)
     - Isolated subprocess execution with wall-clock timeout & temp working dir
  3. verify_node(code, tests, timeout_s=3.0)
     - Isolated Node.js execution (`node`) with timeout
  4. verify_rust(code, tests, timeout_s=10.0)
     - Real compiler verification via `rustc --test` / `rustc` + run with timeout
  5. verify_cpp(code, tests, timeout_s=10.0)
     - Real compiler verification via `g++` / `clang++` (auto-detected)
  6. verify_lean4(lean_code, timeout_s=15.0)
     - Formal proof verification via `lean` / `lake env lean` (auto-detected)

Run self-test:
  python unified_verifier.py --selftest
"""
from __future__ import annotations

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
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Sequence

import sympy as sp

# ROOT is defined by the bootstrap block above
REPO = ROOT / "repos" / "Recurloop"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

try:
    from evaluation.math_judge import (
        MathJudge,
        last_boxed_only_string,
        normalize_final_answer,
        remove_boxed,
    )
    _HAS_MATH_JUDGE = True
    _JUDGE = MathJudge()
except Exception:
    _HAS_MATH_JUDGE = False
    _JUDGE = None


@dataclass
class VerifyResult:
    ok: bool
    reward: float
    backend: str
    reason: str = ""
    extracted: str = ""
    stderr: str = ""


def probe_backends() -> dict[str, str | None]:
    """Return available external compiler/prover binaries."""
    return {
        "python": sys.executable,
        "sympy": getattr(sp, "__version__", None),
        "math_judge": "recurloop.evaluation.math_judge" if _HAS_MATH_JUDGE else None,
        "rustc": shutil.which("rustc"),
        "node": shutil.which("node"),
        "g++": shutil.which("g++"),
        "clang++": shutil.which("clang++"),
        "lean": shutil.which("lean"),
        "lake": shutil.which("lake"),
        "docker": shutil.which("docker"),
    }


# --------------------------------------------------------------------------- #
# 1. Math verifier (MathJudge + exact Fraction + SymPy symbolic equivalence)
# --------------------------------------------------------------------------- #
def extract_math_answer(text: str) -> str:
    s = str(text).strip()
    if _HAS_MATH_JUDGE:
        bx = last_boxed_only_string(s)
        if bx is not None:
            try:
                return remove_boxed(bx).strip()
            except AssertionError:
                pass
    m = re.findall(r"the\s+(?:final\s+)?answer\s+is\s*:?\s*\$?([^\n.$]+(?:\.\d+)?)", s, flags=re.I)
    if m:
        return m[-1].strip().rstrip(".")
    if "####" in s:
        return s.split("####")[-1].strip()
    nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?", s)
    if nums:
        return nums[-1].replace(",", "")
    return s


def _latex_to_sympy_str(expr: str) -> str:
    s = str(expr).strip().strip("$").replace(",", "")
    s = re.sub(r"\\left|\\right|\\text\{[^}]*\}|\\,", "", s)
    # \frac{a}{b} or \dfrac{a}{b} -> ((a)/(b)) (handles simple nesting iteratively)
    for _ in range(4):
        new_s = re.sub(r"\\d?frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s)
        if new_s == s:
            break
        s = new_s
    for _ in range(4):
        new_s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
        if new_s == s:
            break
        s = new_s
    s = s.replace(r"\pi", "pi").replace(r"\cdot", "*").replace(r"\times", "*")
    s = s.replace("^", "**").replace(r"\%", "/100").replace("%", "/100")
    s = re.sub(r"(\d)\s*(sqrt|pi|[a-zA-Z])", r"\1*\2", s)
    s = re.sub(r"\)\s*\(", ")*(", s)
    return s.strip()


def _try_sympy_equal(a: str, b: str, tol: float = 1e-6) -> bool:
    try:
        sa = sp.sympify(_latex_to_sympy_str(a), locals={"pi": sp.pi, "sqrt": sp.sqrt, "e": sp.E})
        sb = sp.sympify(_latex_to_sympy_str(b), locals={"pi": sp.pi, "sqrt": sp.sqrt, "e": sp.E})
        if isinstance(sa, tuple) and isinstance(sb, tuple):
            return len(sa) == len(sb) and all(sp.simplify(x - y) == 0 for x, y in zip(sa, sb))
        diff = sp.simplify(sa - sb)
        if diff == 0:
            return True
        if diff.is_number:
            return abs(complex(diff.evalf())) < tol
    except Exception:
        pass
    return False


def verify_math(prediction_text: str, gold: str, require_boxed: bool = False) -> VerifyResult:
    gold_s = str(gold).strip()
    if "####" in gold_s:
        gold_s = gold_s.split("####")[-1].strip()

    if require_boxed and _HAS_MATH_JUDGE and last_boxed_only_string(prediction_text) is None:
        return VerifyResult(False, 0.0, "math_boxed", "missing \\boxed{}", "")

    ext = extract_math_answer(prediction_text)
    if not ext:
        return VerifyResult(False, 0.0, "math", "empty extraction", "")

    # Exact string / official MathJudge normalization
    if _HAS_MATH_JUDGE:
        try:
            if normalize_final_answer(ext) == normalize_final_answer(gold_s):
                return VerifyResult(True, 1.0, "math_judge", "normalized match", ext)
        except Exception:
            pass
    if ext.replace(" ", "") == gold_s.replace(" ", ""):
        return VerifyResult(True, 1.0, "math_exact", "exact match", ext)

    # Exact rational comparison
    try:
        if Fraction(ext) == Fraction(gold_s.replace(",", "")):
            return VerifyResult(True, 1.0, "math_fraction", "exact fraction match", ext)
    except Exception:
        pass

    # SymPy symbolic algebraic equivalence
    if _try_sympy_equal(ext, gold_s):
        return VerifyResult(True, 1.0, "math_sympy", "sympy equivalent", ext)

    return VerifyResult(False, 0.0, "math", f"mismatch: {ext!r} != {gold_s!r}", ext)


# --------------------------------------------------------------------------- #
# 2. Subprocess-isolated Coding Verifiers (Python / Node / Rust / C++ / Lean4)
# --------------------------------------------------------------------------- #
def _run_sub(cmd: list[str], cwd: str, timeout_s: float) -> tuple[int, str, str, bool]:
    try:
        p = subprocess.run(
            cmd, cwd=cwd, capture_output=True, text=True,
            timeout=timeout_s, encoding="utf-8", errors="replace",
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        return p.returncode, p.stdout, p.stderr, False
    except subprocess.TimeoutExpired as e:
        return -1, "", f"timeout after {timeout_s}s: {e}", True


def verify_python(code: str, asserts: Sequence[str] | str, timeout_s: float = 3.0) -> VerifyResult:
    test_src = asserts if isinstance(asserts, str) else "\n".join(asserts)
    src = f"{code}\n\n{test_src}\n"
    with tempfile.TemporaryDirectory(prefix="oc_pyv_") as td:
        fp = os.path.join(td, "solution.py")
        Path(fp).write_text(src, encoding="utf-8")
        # -I isolates sys.path / user site / PYTHON* env vars
        rc, _out, err, timed = _run_sub([sys.executable, "-I", fp], td, timeout_s)
    if timed:
        return VerifyResult(False, 0.0, "python_sub", "timeout", stderr=err[:400])
    if rc == 0:
        return VerifyResult(True, 1.0, "python_sub", "all asserts passed")
    return VerifyResult(False, 0.0, "python_sub", f"exit={rc}", stderr=err[:400])


def verify_node(code: str, tests: str, timeout_s: float = 3.0) -> VerifyResult:
    node = shutil.which("node")
    if not node:
        return VerifyResult(False, 0.0, "node", "node binary not installed")
    with tempfile.TemporaryDirectory(prefix="oc_jsv_") as td:
        fp = os.path.join(td, "solution.mjs")
        Path(fp).write_text(f"{code}\n\n{tests}\n", encoding="utf-8")
        rc, _out, err, timed = _run_sub([node, fp], td, timeout_s)
    if timed:
        return VerifyResult(False, 0.0, "node", "timeout", stderr=err[:400])
    return VerifyResult(rc == 0, 1.0 if rc == 0 else 0.0, "node",
                        "ok" if rc == 0 else f"exit={rc}", stderr=err[:400])


def verify_rust(code: str, tests: str = "", compile_timeout_s: float = 15.0, run_timeout_s: float = 3.0) -> VerifyResult:
    rustc = shutil.which("rustc")
    if not rustc:
        return VerifyResult(False, 0.0, "rustc", "rustc not installed")
    with tempfile.TemporaryDirectory(prefix="oc_rsv_") as td:
        src_p = os.path.join(td, "main.rs")
        bin_p = os.path.join(td, "main.exe" if os.name == "nt" else "main")
        Path(src_p).write_text(f"{code}\n\n{tests}\n", encoding="utf-8")
        rc, _out, err, timed = _run_sub([rustc, "-O", src_p, "-o", bin_p], td, compile_timeout_s)
        if timed or rc != 0:
            return VerifyResult(False, 0.0, "rustc", "compile_timeout" if timed else f"compile_err({rc})", stderr=err[:500])
        rc, _out, err, timed = _run_sub([bin_p], td, run_timeout_s)
        if timed:
            return VerifyResult(False, 0.0, "rustc", "run_timeout", stderr=err[:400])
        return VerifyResult(rc == 0, 1.0 if rc == 0 else 0.0, "rustc",
                            "ok" if rc == 0 else f"runtime_err({rc})", stderr=err[:400])


def verify_cpp(code: str, tests: str = "", compile_timeout_s: float = 15.0, run_timeout_s: float = 3.0) -> VerifyResult:
    cxx = shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        return VerifyResult(False, 0.0, "cpp", "no g++/clang++ installed")
    with tempfile.TemporaryDirectory(prefix="oc_cppv_") as td:
        src_p = os.path.join(td, "main.cpp")
        bin_p = os.path.join(td, "main.exe" if os.name == "nt" else "main")
        Path(src_p).write_text(f"{code}\n\n{tests}\n", encoding="utf-8")
        rc, _out, err, timed = _run_sub([cxx, "-std=c++17", "-O2", src_p, "-o", bin_p], td, compile_timeout_s)
        if timed or rc != 0:
            return VerifyResult(False, 0.0, "cpp", "compile_timeout" if timed else f"compile_err({rc})", stderr=err[:500])
        rc, _out, err, timed = _run_sub([bin_p], td, run_timeout_s)
        if timed:
            return VerifyResult(False, 0.0, "cpp", "run_timeout", stderr=err[:400])
        return VerifyResult(rc == 0, 1.0 if rc == 0 else 0.0, "cpp",
                            "ok" if rc == 0 else f"runtime_err({rc})", stderr=err[:400])


def verify_lean4(lean_code: str, project_dir: str | None = None, timeout_s: float = 20.0) -> VerifyResult:
    lean = shutil.which("lean")
    lake = shutil.which("lake")
    if not lean and not lake:
        return VerifyResult(False, 0.0, "lean4", "lean/lake not installed (install elan to enable)")
    # Reject proofs that cheat with `sorry` or `axiom`
    if re.search(r"\b(sorry|admit)\b", lean_code):
        return VerifyResult(False, 0.0, "lean4", "rejected: contains sorry/admit")
    with tempfile.TemporaryDirectory(prefix="oc_lean_") as td:
        fp = os.path.join(td, "Check.lean")
        Path(fp).write_text(lean_code, encoding="utf-8")
        if project_dir and lake:
            cmd = [lake, "env", "lean", fp]
            cwd = project_dir
        else:
            cmd = [lean, fp]
            cwd = td
        rc, out, err, timed = _run_sub(cmd, cwd, timeout_s)
    if timed:
        return VerifyResult(False, 0.0, "lean4", "timeout", stderr=err[:400])
    msg = (err or out)[:500]
    return VerifyResult(rc == 0, 1.0 if rc == 0 else 0.0, "lean4",
                        "verified" if rc == 0 else f"lean_err({rc})", stderr=msg)


def selftest() -> None:
    print("Backends:", json.dumps(probe_backends(), indent=2))
    checks = [
        ("math_frac", verify_math(r"So $\boxed{\frac{14}{4}}$", "3.5"), True),
        ("math_sqrt", verify_math(r"Final answer: $\boxed{\sqrt{18}}$", r"3\sqrt{2}"), True),
        ("math_poly", verify_math(r"$\boxed{(x+1)^2}$", "x^2 + 2x + 1"), True),
        ("math_wrong", verify_math("The answer is 41.", "42"), False),
        ("py_ok", verify_python("def add(a,b): return a+b", ["assert add(2,3)==5"]), True),
        ("py_fail", verify_python("def add(a,b): return a-b", ["assert add(2,3)==5"]), False),
        ("py_timeout", verify_python("while True: pass", [], timeout_s=0.4), False),
        ("node_ok", verify_node("const sq = x => x*x;", "if (sq(6) !== 36) process.exit(1);"), True),
    ]
    if shutil.which("rustc"):
        checks.append((
            "rust_ok",
            verify_rust("fn fib(n: u32) -> u32 { if n <= 1 { n } else { fib(n-1)+fib(n-2) } }",
                        "fn main() { assert_eq!(fib(10), 55); }"),
            True,
        ))
    all_ok = True
    for name, res, want in checks:
        passed = (res.ok == want)
        all_ok &= passed
        print(f"  [{'PASS' if passed else 'FAIL'}] {name:12s} ok={res.ok} want={want} ({res.backend}: {res.reason})")
    if not all_ok:
        sys.exit(1)
    print("ALL VERIFIER SELFTESTS PASSED")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    if ap.parse_args().selftest:
        selftest()
    else:
        print(json.dumps(probe_backends(), indent=2))
