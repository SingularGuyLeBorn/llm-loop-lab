# Launchers

Only thin CLI wrappers live here. All logic is in `src/llm_lab/`.

```bash
python scripts/train.py soup --help
python scripts/eval.py stage2 --help
python scripts/download.py minicpm --help
python scripts/run_stage4_rl.py --help   # Stage-4 GRPO/GSPO 薄封装
```

The old Windows/PowerShell launchers, supervisors and network helpers are
preserved (not deleted) under `tools/legacy_launchers/` and `tools/net/`.

Equivalent installed entry points:

```bash
python -m pip install -e .
llm-train soup --help
llm-eval stage2 --help
llm-download minicpm --help
```
