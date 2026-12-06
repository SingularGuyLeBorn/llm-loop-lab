"""End-to-end smoke pipeline for one local model.

Stages: data leak check -> LoRA SFT -> adapter merge -> model soup ->
GSM8K evaluation (official recurloop harness) -> JSON/Markdown report.

All paths come from ``llm_lab.config``; no drive letters or hard-coded roots.

Example::

    python -m llm_lab.orchestration.full_pipeline --model Recurloop-766M \
        --steps 20 --rows 400 --eval-n 100
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

from llm_lab.config import (
    EVAL_RESULTS_DIR,
    RUNS_DIR,
    SYNTHESIS_DIR,
    resolve_model,
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd: list[str], env: dict[str, str]) -> None:
    log("RUN " + " ".join(str(c) for c in cmd))
    t0 = time.time()
    subprocess.run([str(c) for c in cmd], check=True, env=env, cwd=str(RUNS_DIR.parent))
    log(f"DONE in {time.time() - t0:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Recurloop-766M")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--rows", type=int, default=400)
    ap.add_argument("--eval-n", type=int, default=100)
    ap.add_argument("--alpha", type=float, default=0.25)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--skip-sft", action="store_true", help="reuse existing adapter/soup")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--reuse-base-eval", action="store_true",
                    help="reuse an existing base evaluation JSON from a previous run")
    a = ap.parse_args()

    base = resolve_model(a.model)
    out = RUNS_DIR / f"full_pipeline_{a.model.lower()}"
    adapter = out / "adapter"
    # Derived checkpoints are experiment artifacts: keep them under runs/,
    # never in models/derived (which is reserved for curated, registered models).
    merged = out / "merged"
    soup = out / f"soup-{a.alpha}"
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": "1"}

    log(f"model={base} | out={out} | steps={a.steps} rows={a.rows} eval_n={a.eval_n}")

    # 1. data: zero-leak check on the full synthetic corpus ------------------
    run([sys.executable, "-m", "llm_lab.data.leak_check",
         "--input", SYNTHESIS_DIR / "generated" / "all.jsonl"], env)

    # 2. data: deterministic slice for a short LoRA run ----------------------
    src = SYNTHESIS_DIR / "generated" / "gen_cot_full.jsonl"
    rows = [json.loads(line) for line in src.open(encoding="utf-8") if line.strip()]
    random.Random(20261206).shuffle(rows)
    train_file = out / "train_slice.jsonl"
    with train_file.open("w", encoding="utf-8") as f:
        for r in rows[: a.rows]:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    log(f"train slice: {min(a.rows, len(rows))} rows -> {train_file}")

    # 3-5. SFT / merge / soup -------------------------------------------------
    if not a.skip_sft:
        run([sys.executable, "-m", "llm_lab.posttrain.sft.train_synth",
             "--model", base, "--data", train_file, "--output_dir", adapter,
             "--max_steps", a.steps, "--max-length", 256, "--rank", 8], env)
        run([sys.executable, "-m", "llm_lab.posttrain.sft.merge_lora",
             "--base", base, "--adapter", adapter, "--out", merged], env)
        run([sys.executable, "-m", "llm_lab.posttrain.sft.soup",
             "--base", base, "--tuned", merged, "--alpha", a.alpha, "--out", soup], env)

    # 6. evaluation: official GSM8K harness, base vs soup --------------------
    results: dict[str, dict] = {}
    if not a.skip_eval:
        for label, model_dir in (("base", base), ("soup", soup)):
            target = EVAL_RESULTS_DIR / f"full_pipeline_{a.model.lower()}_{label}.json"
            if label == "base" and a.reuse_base_eval and target.is_file():
                log(f"reusing base evaluation: {target}")
            else:
                run([sys.executable, "-m", "llm_lab.eval.analysis.eval_slice",
                 "--model", model_dir, "--task", "gsm8k",
                 "--start", 0, "--end", a.eval_n,
                 "--depth", a.depth, "--passes", a.passes, "--out", target], env)
            results[label] = json.loads(target.read_text(encoding="utf-8"))

    # 7. report ---------------------------------------------------------------
    report = {
        "model": a.model,
        "base_path": str(base),
        "adapter": str(adapter),
        "merged": str(merged),
        "soup": str(soup),
        "alpha": a.alpha,
        "train_rows": min(a.rows, len(rows)),
        "steps": a.steps,
        "eval_n": a.eval_n,
        "results": {k: {kk: v[kk] for kk in ("correct", "n", "accuracy", "seconds") if kk in v}
                    for k, v in results.items()},
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [f"# Full pipeline report: {a.model}", "",
             f"- base: `{base}`", f"- LoRA steps: {a.steps} (rows {a.rows})",
             f"- soup alpha: {a.alpha}", f"- GSM8K items: {a.eval_n} (passes={a.passes}, depth={a.depth})",
             "", "| variant | correct | accuracy |", "|---|---:|---:|"]
    for label, r in report["results"].items():
        lines.append(f"| {label} | {r['correct']}/{r['n']} | {r['accuracy']}% |")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log("REPORT " + str(out / "report.md"))
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
