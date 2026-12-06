"""Sequential, resumable post-training pipeline runner for small HF causal LMs.

Runs each stage as a separate subprocess so VRAM is fully released between stages
(the 16 GB card cannot hold two models). Every stage records exit code, wall time
and log path in ``status.json``; a stage with exit==0 is skipped on re-run.

Usage
-----
  python run_all.py --model E:\\llm-research\\models\\base\\openbmb\\MiniCPM-5\\MiniCPM5-1B --tag minicpm5-1b
  python run_all.py --model ... --tag ... --stages infer,sft,gspo
  python run_all.py --model ... --tag ... --dry-run

Stages (in order): infer, sft, eval_sft, gspo, eval_gspo, opd, eval_opd,
                   mopd_pg, eval_mopd_pg, mopd_topk, eval_mopd_topk, eval_final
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
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PIPELINE = os.path.join(HERE, "pipeline.py")
# ROOT is defined by the bootstrap block above
PY = os.path.join(ROOT, "envs", "recurloop", "Scripts", "python.exe")
RUNS = os.path.join(ROOT, "runs", "pipelines")
LOGS = os.path.join(ROOT, "runs", "logs")

ALL_STAGES = [
    "infer", "eval_base", "sft", "eval_sft",
    "grpo", "eval_grpo",
    "gspo", "eval_gspo",
    "opd", "eval_opd",
    "mopd_pg", "eval_mopd_pg",
    "mopd_topk", "eval_mopd_topk",
]


def log(line: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {line}", flush=True)


def load_status(path: str) -> dict:
    if os.path.exists(path):
        try:
            return json.load(open(path, encoding="utf-8"))
        except Exception:
            pass
    return {}


def save_status(path: str, st: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def build_cmd(stage: str, a, run_dir: str) -> list[str]:
    py = [PY, PIPELINE]
    model = a.model
    trust = ["--trust_remote_code"] if a.trust_remote_code else []

    def common(mmax: int) -> list[str]:
        return ["--model", model, "--max_length", str(mmax)] + trust

    data = a.data or os.path.join(ROOT, "data", "synthesis", "generated", "gen_cot_full.jsonl")
    data3 = a.data_hard or os.path.join(ROOT, "data", "synthesis", "generated", "gen_stage3_cot.jsonl")
    # eval prompts need room for the 8-shot prefix (~730 tokens) + generation
    EV = max(2048, a.max_length)

    if stage == "infer":
        return py + ["eval"] + common(EV) + [
            "--limit", "5", "--max_new", "64", "--zero_shot",
            "--out", os.path.join(run_dir, "infer.json")]
    if stage == "sft":
        return py + ["sft"] + common(a.max_length) + [
            "--data", data, "--out", os.path.join(run_dir, "sft"),
            "--max_steps", str(a.sft_steps), "--lr", str(a.lr_sft)]
    if stage == "eval_sft":
        return py + ["eval"] + common(EV) + [
            "--adapter", os.path.join(run_dir, "sft"), "--limit", str(a.eval_limit),
            "--out", os.path.join(run_dir, "eval_sft.json")]
    if stage == "grpo":
        return py + ["grpo"] + common(max(a.max_length, 1024)) + [
            "--data", data3, "--out", os.path.join(run_dir, "grpo"),
            "--steps", str(a.rl_steps), "--prompts", "4", "--group", "8",
            "--max_new", "64", "--lr", "1e-5", "--eps", "0.2"]
    if stage == "eval_grpo":
        return py + ["eval"] + common(EV) + [
            "--adapter", os.path.join(run_dir, "grpo"), "--limit", str(a.eval_limit),
            "--out", os.path.join(run_dir, "eval_grpo.json")]
    if stage == "gspo":
        return py + ["gspo"] + common(max(a.max_length, 1024)) + [
            "--data", data3, "--out", os.path.join(run_dir, "gspo"),
            "--steps", str(a.rl_steps), "--prompts", "4", "--group", "8",
            "--max_new", "64", "--lr", "1e-5", "--eps", "3e-4", "--eps_high", "4e-4"]
    if stage == "eval_gspo":
        return py + ["eval"] + common(EV) + [
            "--adapter", os.path.join(run_dir, "gspo"), "--limit", str(a.eval_limit),
            "--out", os.path.join(run_dir, "eval_gspo.json")]
    if stage == "opd":
        return py + ["opd"] + common(a.max_length) + [
            "--data", data3, "--out", os.path.join(run_dir, "opd"),
            "--steps", str(a.rl_steps), "--prompts", "4", "--max_new", "64",
            "--lr", "1e-5", "--kl", "forward"]
    if stage == "eval_opd":
        return py + ["eval"] + common(EV) + [
            "--adapter", os.path.join(run_dir, "opd"), "--limit", str(a.eval_limit),
            "--out", os.path.join(run_dir, "eval_opd.json")]
    if stage == "mopd_pg":
        return py + ["mopd"] + common(a.max_length) + [
            "--algo", "pg", "--data", data3, "--out", os.path.join(run_dir, "mopd_pg"),
            "--teacher", model, "--steps", str(a.rl_steps), "--prompts", "4",
            "--max_new", "64", "--lr", "1e-5"]
    if stage == "eval_mopd_pg":
        return py + ["eval"] + common(EV) + [
            "--adapter", os.path.join(run_dir, "mopd_pg"), "--limit", str(a.eval_limit),
            "--out", os.path.join(run_dir, "eval_mopd_pg.json")]
    if stage == "mopd_topk":
        return py + ["mopd"] + common(a.max_length) + [
            "--algo", "topk", "--data", data3, "--out", os.path.join(run_dir, "mopd_topk"),
            "--teacher", model, "--steps", str(a.rl_steps), "--prompts", "4",
            "--max_new", "64", "--lr", "1e-5", "--topk", "16"]
    if stage == "eval_mopd_topk":
        return py + ["eval"] + common(EV) + [
            "--adapter", os.path.join(run_dir, "mopd_topk"), "--limit", str(a.eval_limit),
            "--out", os.path.join(run_dir, "eval_mopd_topk.json")]
    if stage == "eval_base":
        return py + ["eval"] + common(EV) + [
            "--limit", str(a.eval_limit),
            "--out", os.path.join(run_dir, "eval_base.json")]
    raise SystemExit(f"unknown stage {stage}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--stages", default="all")
    ap.add_argument("--data")
    ap.add_argument("--data_hard", help="harder prompts for RL/OPD (pass-rate 0.2-0.8)")
    ap.add_argument("--sft_steps", type=int, default=30)
    ap.add_argument("--rl_steps", type=int, default=10)
    ap.add_argument("--lr_sft", type=float, default=2e-5)
    ap.add_argument("--eval_limit", type=int, default=100)
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--trust_remote_code", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()

    if a.stages == "all":
        stages = ALL_STAGES
    else:
        stages = [s.strip() for s in a.stages.split(",") if s.strip()]
        bad = [s for s in stages if s not in ALL_STAGES]
        if bad:
            raise SystemExit(f"unknown stages: {bad}")

    run_dir = os.path.join(RUNS, a.tag)
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(LOGS, exist_ok=True)
    status_path = os.path.join(run_dir, "status.json")
    st = load_status(status_path)
    st.setdefault("model", a.model)
    st.setdefault("tag", a.tag)
    st.setdefault("stages", {})

    log(f"tag={a.tag} model={a.model}")
    log(f"run_dir={run_dir}")

    for stage in stages:
        rec = st["stages"].get(stage, {})
        if rec.get("exit") == 0:
            log(f"skip {stage} (already ok)")
            continue
        cmd = build_cmd(stage, a, run_dir)
        if a.dry_run:
            log("DRY " + " ".join(cmd))
            continue
        log_path = os.path.join(LOGS, f"pl_{a.tag}_{stage}.log")
        rec.update({"cmd": cmd, "log": log_path, "start": time.strftime("%Y-%m-%d %H:%M:%S")})
        st["stages"][stage] = rec
        save_status(status_path, st)

        t0 = time.time()
        log(f"run {stage} -> {log_path}")
        with open(log_path, "w", encoding="utf-8") as lf:
            p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT,
                                 cwd=ROOT, env={**os.environ, "PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": "1"})
            rc = p.wait()
        dt = round(time.time() - t0, 1)
        rec.update({"exit": rc, "seconds": dt,
                    "end": time.strftime("%Y-%m-%d %H:%M:%S")})
        st["stages"][stage] = rec
        save_status(status_path, st)
        log(f"{stage} exit={rc} in {dt}s")
        if rc != 0:
            log(f"ABORT at {stage}; see {log_path}")
            sys.exit(rc)

    log(f"PIPELINE DONE {a.tag}")


if __name__ == "__main__":
    main()
