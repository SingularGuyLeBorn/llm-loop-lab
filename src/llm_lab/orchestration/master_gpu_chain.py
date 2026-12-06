"""Master strictly-serial, resumable GPU experiment runner (Plan A).

Replaces ad-hoc overlapping file-polling watchers with ONE linear runner backed
by `runs/logs/master_status.json`. Each step runs in its own subprocess
so VRAM returns to baseline between steps. Completed steps (exit == 0) are
skipped automatically on restart.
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

# ROOT is defined by the bootstrap block above
PY = os.path.join(ROOT, "envs", "recurloop", "Scripts", "python.exe")
LOGS = os.path.join(ROOT, "runs", "logs")
RES = os.path.join(ROOT, "runs", "eval_results")
LOG = os.path.join(LOGS, "master_gpu.log")
STATUS = os.path.join(LOGS, "master_status.json")


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    os.makedirs(LOGS, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_status() -> dict:
    if os.path.exists(STATUS):
        try:
            return json.load(open(STATUS, encoding="utf-8"))
        except Exception:
            pass
    return {"steps": {}}


def save_status(st: dict) -> None:
    os.makedirs(LOGS, exist_ok=True)
    tmp = STATUS + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(st, f, indent=2, ensure_ascii=False)
    os.replace(tmp, STATUS)


def gpu_used_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=20,
        )
        return max(int(x.strip()) for x in out.strip().splitlines() if x.strip())
    except Exception:
        return 99999


def wait_gpu_idle(threshold: int = 2500) -> None:
    streak = 0
    while streak < 2:
        u = gpu_used_mib()
        if u < threshold:
            streak += 1
            if streak < 2:
                time.sleep(8)
        else:
            streak = 0
            time.sleep(15)


STEPS: list[tuple[str, list[str], str]] = [
    # 1) Tier-1 MiniCPM full 7-stage LoRA pipelines (infer/eval/sft/grpo/gspo/opd/mopd_pg/mopd_topk)
    ("pipeline_tier1", [
        PY, os.path.join(ROOT, "scripts", "queues", "pipeline_queue.py"),
        "--tier", "tier1", "--no-wait", "--eval-limit", "100",
    ], ROOT),

    # 2) Stage-5 harder MATH500-skill SFT (60 steps, soup 0.25) -> directly addresses diag_math500 finding
    ("stage5fmt_s60", [
        PY, os.path.join(ROOT, "scripts", "train", "run_stage5_sft.py"),
        "--tag", "stage5fmt_s60", "--steps", "60", "--alpha", "0.25",
    ], ROOT),

    # 3) TFL (arXiv:2605.23872) mechanism verification on Qwen2.5-1.5B base (3 benches x 300)
    ("tfl_qwen15b", [
        PY, os.path.join(ROOT, "src", "llm_lab", "pretrain", "training_free_loop", "run_tfl.py"),
        "--model", os.path.join(ROOT, "models", "base", "Qwen", "Qwen2.5", "Qwen2.5-1.5B"),
        "--tasks", "arc_challenge,openbookqa,hellaswag",
        "--limit", "300", "--configs", "all",
        "--out", os.path.join(RES, "tfl_qwen15b_300.json"),
    ], ROOT),

    # 4) E1b: passes jitter (ctrl_p2 vs pjit U{1,2,3}) triggered by Gate G1 (p=1 -> 8% collapse!)
    ("e1b_pass_jitter", [
        PY, os.path.join(ROOT, "scripts", "train", "run_pjit_now.py"),
    ], ROOT),

    # 5) Zero-training architecture diagnostics: E0, E2, E8
    ("e0_minicpm5_1b", [
        PY, os.path.join(ROOT, "src", "llm_lab", "pretrain", "loop_arch", "run_e0_depth_recycle.py"),
        "--model", os.path.join(ROOT, "models", "base", "openbmb", "MiniCPM-5", "MiniCPM5-1B"),
        "--tag", "minicpm5-1b", "--repeats", "1,2,3", "--gsm-limit", "50",
        "--out", os.path.join(RES, "e0_minicpm5_1b.json"),
    ], ROOT),
    ("e0_minicpm4_05b", [
        PY, os.path.join(ROOT, "src", "llm_lab", "pretrain", "loop_arch", "run_e0_depth_recycle.py"),
        "--model", os.path.join(ROOT, "models", "base", "openbmb", "MiniCPM-4", "MiniCPM4-0.5B"),
        "--tag", "minicpm4-0.5b", "--repeats", "1,2,3", "--gsm-limit", "50",
        "--trust-remote-code",
        "--out", os.path.join(RES, "e0_minicpm4_05b.json"),
    ], ROOT),
    ("e2_collapse_diag", [
        PY, os.path.join(ROOT, "src", "llm_lab", "pretrain", "loop_arch", "run_e2_collapse_diag.py"),
        "--out", os.path.join(RES, "e2_collapse_diag.json"),
    ], ROOT),
    ("e8_looptitan_math", [
        PY, os.path.join(ROOT, "src", "llm_lab", "pretrain", "loop_arch", "run_e8_looptitan_math.py"),
        "--gsm-limit", "100", "--math-limit", "50",
        "--out", os.path.join(RES, "e8_looptitan_math.json"),
    ], ROOT),

    # 6) E3 + E4: MiniCPM5-1B Middle-Loop conversion kit (seed 42; dense / unrolled / loop / loop_film / loop_film_rand)
    ("e3_dense_s42", [
        PY, os.path.join(ROOT, "src", "llm_lab", "pretrain", "loop_arch", "run_e3_e4_middle_loop.py"),
        "--mode", "dense", "--steps", "80", "--seed", "42", "--gsm-limit", "50",
        "--out", os.path.join(RES, "e3_dense_s42.json"),
    ], ROOT),
    ("e3_unrolled_s42", [
        PY, os.path.join(ROOT, "src", "llm_lab", "pretrain", "loop_arch", "run_e3_e4_middle_loop.py"),
        "--mode", "unrolled", "--steps", "80", "--seed", "42", "--gsm-limit", "50",
        "--out", os.path.join(RES, "e3_unrolled_s42.json"),
    ], ROOT),
    ("e3_loop_s42", [
        PY, os.path.join(ROOT, "src", "llm_lab", "pretrain", "loop_arch", "run_e3_e4_middle_loop.py"),
        "--mode", "loop", "--steps", "80", "--seed", "42", "--gsm-limit", "50",
        "--out", os.path.join(RES, "e3_loop_s42.json"),
    ], ROOT),
    ("e4_loop_film_s42", [
        PY, os.path.join(ROOT, "src", "llm_lab", "pretrain", "loop_arch", "run_e3_e4_middle_loop.py"),
        "--mode", "loop_film", "--steps", "80", "--seed", "42", "--gsm-limit", "50",
        "--out", os.path.join(RES, "e4_loop_film_s42.json"),
    ], ROOT),
    ("e4_loop_film_rand_s42", [
        PY, os.path.join(ROOT, "src", "llm_lab", "pretrain", "loop_arch", "run_e3_e4_middle_loop.py"),
        "--mode", "loop_film_rand", "--steps", "80", "--seed", "42", "--gsm-limit", "50",
        "--out", os.path.join(RES, "e4_loop_film_rand_s42.json"),
    ], ROOT),

    # 7) Strict held-out 600-item GSM8K (400-999) + Stage-3+4 formatmix + Broad MC 4x600
    ("holdout_400_599", [
        PY, os.path.join(ROOT, "scripts", "queues", "holdout_queue.py"),
    ], ROOT),
    ("stage34_formatmix", [
        PY, os.path.join(ROOT, "scripts", "queues", "stage34_queue.py"),
    ], ROOT),
    ("confirm600_600_999", [
        PY, os.path.join(ROOT, "scripts", "queues", "confirm600_queue.py"),
    ], ROOT),
    ("broad_mc_base", [
        PY, os.path.join(ROOT, "src", "llm_lab", "eval", "analysis", "broad_eval.py"),
        "--model", os.path.join(ROOT, "models", "base", "Recurloop", "Recurloop-766M"),
        "--limit", "600", "--depth", "8", "--passes", "2",
        "--out", os.path.join(RES, "broad_base.json"),
    ], ROOT),
    ("broad_mc_soup2", [
        PY, os.path.join(ROOT, "src", "llm_lab", "eval", "analysis", "broad_eval.py"),
        "--model", os.path.join(ROOT, "models", "Recurloop-766M-soup2-0.25-0.25"),
        "--limit", "600", "--depth", "8", "--passes", "2",
        "--out", os.path.join(RES, "broad_soup2.json"),
    ], ROOT),

    # 8) Tier-2 core model pipelines (0.5-1.7B)
    ("pipeline_tier2", [
        PY, os.path.join(ROOT, "scripts", "queues", "pipeline_queue.py"),
        "--tier", "tier2", "--no-wait", "--eval-limit", "50",
    ], ROOT),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="comma-separated step names to run")
    ap.add_argument("--skip-wait", action="store_true")
    a = ap.parse_args()

    wanted = set(a.only.split(",")) if a.only else None
    st = load_status()
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": "1"}

    for name, cmd, cwd in STEPS:
        if wanted is not None and name not in wanted:
            continue
        prev = st["steps"].get(name, {})
        if prev.get("exit") == 0:
            log(f"SKIP {name} (already exit=0)")
            continue
        if not a.skip_wait:
            wait_gpu_idle()
        step_log = os.path.join(LOGS, f"step_{name}.log")
        log(f"START {name} -> {step_log}")
        t0 = time.time()
        st["steps"][name] = {"status": "running", "start": time.strftime("%Y-%m-%d %H:%M:%S"), "log": step_log}
        save_status(st)
        with open(step_log, "w", encoding="utf-8") as lf:
            rc = subprocess.call(cmd, cwd=cwd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        dt = round(time.time() - t0, 1)
        st["steps"][name] = {"status": "ok" if rc == 0 else "failed", "exit": rc,
                             "seconds": dt, "end": time.strftime("%Y-%m-%d %H:%M:%S"), "log": step_log}
        save_status(st)
        log(f"END {name} exit={rc} ({dt}s)")
        time.sleep(5)

    log("MASTER GPU CHAIN COMPLETE")


if __name__ == "__main__":
    main()
