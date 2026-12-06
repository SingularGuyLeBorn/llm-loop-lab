# Scheme A 重构验收报告

- 日期：2026-12-06
- 工作目录：`E:\llm-research`
- 解释器：`E:\llm-research\envs\recurloop\Scripts\python.exe`
- 红线遵守：**未删除任何模型权重、数据集或评测 JSON**（仅移动 / 整理 / 复制快照）

---

## 1. 模型计数

| 项目 | 任务基线 | 当前实际 | 说明 |
|---|---|---|---|
| `models/base` | 39 | **40** | 用户追加下载 `liquidai/LFM3/LFM3-1.7B-Base` |
| `models/derived` | 16 | **16** | `Recurloop-766M/*` |
| 合计 | 55 | **56** | 零丢失 |

`models/` 顶层目录：**只有 `base` 与 `derived`**。

按厂商 / 系列核对（全部通过）：

| vendor / series | 数量 |
|---|---|
| ByteDance/Ouro | 4 |
| NaturalScale/LoopTitan | 4 |
| openbmb/MiniCPM-1 | 2 |
| openbmb/MiniCPM-2 | 3 |
| openbmb/MiniCPM-3 | 1 |
| openbmb/MiniCPM-4 | 3 |
| openbmb/MiniCPM-5 | 4 |
| openbmb/MiniCPM-V | 8 |
| openbmb/MiniCPM-o | 1 |
| openbmb/MiniCPM-OCR | 2 |
| Qwen/Qwen2.5 | 1 |
| Recurloop | 3 |
| sapientinc/HRM | 1 |
| tomg-group-umd/Huginn | 1 |
| vaultpls/LFM3 | 1 |
| liquidai/LFM3 | 1（新增） |
| **base 合计** | **40** |
| derived/Recurloop-766M | 16 |

`configs/registry.yaml` 与文件系统逐条比对：40 / 16 双向零差异。

---

## 2. 目录结构（最终 Scheme A）

```text
E:\llm-research\
├─ README.md  CONTEXT.md  GOALS.md  RESULTS.md  RESEARCH_NOTES.md
├─ src\                       源码，按大模型生命周期分层
│  ├─ config.py               LLM_RESEARCH_ROOT / ROOT / MODELS_BASE / MODELS_DERIVED
│  │                          / DATA_DIR / RUNS_DIR / resolve_model() / list_*()
│  ├─ data\                   generate_*, verify_*, leak_check, make_*_mix, make_paraphrase_probe
│  ├─ pretrain\               loop_arch\ (E0–E8), looptitan\, training_free_loop\
│  ├─ midtrain\               train_randk.py, README_loop_objective.md, README_loop_pjit.md
│  ├─ posttrain\              sft\, rl\, rlhf\, opd\, pipeline\
│  ├─ inference\              spec_decode\bench_tps.py
│  └─ eval\                   analysis\, verifiers\
├─ configs\registry.yaml      相对根路径的全量注册表
├─ notebooks\colab_quickstart.ipynb   nbformat 4.5，12 cells
├─ data\                      纯数据（0 个 .py，无 adapter_*，无 __pycache__，无 data/synth）
│  ├─ benches\                7 个官方评测资产
│  ├─ raw_datasets\
│  └─ synthesis\{templates,generated,leak_probe,reports}
├─ models\
│  ├─ base\<vendor>\<series>\<model>\     40
│  └─ derived\Recurloop-766M\<model>\     16
├─ runs\
│  ├─ eval_results\           51 个 JSON + 对比表
│  ├─ stage2\                 20 文件
│  ├─ pipelines\              42 文件
│  ├─ logs\                   117 文件（含 archive\）
│  └─ legacy_2026-12-05\      137 文件 / 17.50 GB
├─ scripts\                   eval\ train\ queues\ download\ net\
├─ docs\  repos\  envs\  cache\  tools\
└─ experiments\               ⚠ 仅剩后台任务正在写入的 stage3 输出（见 §5）
```

---

## 3. 脚本修改数量

- `src/` + `scripts/` 共 **80 个 `.py`** + **35 个 `.ps1`**。
- 审计基线：**66 个文件 / 251 处** 旧路径引用（`experiments/*`、扁平 `models/<name>`、`data/synthesis/*.py`）。
- 现状态：**0 处旧路径残留**（自动扫描 115 个源码文件）。
- 重点文件均已更新：`scripts/download/download_minicpm.py`（新增 `series_for()`）、`scripts/download/repair_minicpm_small.py`（改为扫描 `base/openbmb/<series>/<model>`）、`scripts/eval/stage1_check.py`、`scripts/eval/run_stage2_eval.py`、`scripts/queues/master_gpu_chain.py`、`src/llm_lab/pretrain/loop_arch/*.py`、`src/llm_lab/posttrain/pipeline/*.py`、`scripts/train/run_pipeline.ps1`、`scripts/train/run_generic_pipeline.ps1`、`scripts/queues/supervise_all.ps1`、`scripts/eval/alpha_sweep.ps1`。
- 已修复的隐式破坏：`alpha_sweep.ps1` 的 `"$base-soup-sftonly-$a"` 在分层后会把派生模型写进 `base/Recurloop/`，已改为显式 `models/derived/Recurloop-766M/...`。

---

## 4. 语法校验

| 检查 | 结果 |
|---|---|
| `py_compile`（`src/` + `scripts/` 全部 `.py`） | **80 files, 0 errors** |
| PowerShell AST 解析（`scripts/` 全部 `.ps1`） | **35 files, 0 parse errors** |
| `src.config` 实测导入 + `resolve_model()` | 40 + 16 全部解析成功 |
| `configs/registry.yaml` YAML 解析 + 与磁盘比对 | 通过 |
| `notebooks/colab_quickstart.ipynb` JSON / nbformat 4.5 | 通过（12 cells） |
| 旧路径残留扫描 | 0（`src.config` 文档示例除外） |
| `data/` 纯净度：`.py` / `adapter_*` / `synth` / `__pycache__` | 0 / 0 / 0 / 0 |

---

## 5. 状态：已完成（原唯一阻塞项已解除）

**本次重构遗留的 `experiments/stage3/` 已归档，空目录已删除。**

- 后台 GPU 任务 `llm_lab.posttrain.sft.soup_driver` 于 2026-12-06 17:44 正常结束，日志末尾为 `=== STAGE 3 COMPLETE -> E:\llm-research\experiments\stage3_sft_soup.json ===`。
- 已归档、未删除任何产物：
  - `experiments/stage3/`（95 文件 / 14.5 GB）→ `runs/stage3/`
  - `experiments/stage3_sft_soup.json` → `runs/stage3_sft_soup.json`
  - `experiments/logs/stage3_sft_soup.log`（完整 61,732 字节）→ `runs/logs/stage3_sft_soup.log`
- 确认无残留 python 进程占用后执行 `Remove-Item experiments -Recurse`，`Test-Path experiments` 现为 `False`。
- 之后另一会话完成了 Stage-4 RL（19:40）与 Stage-5 Loop（20:11），创建过 `experiments/stage4_rl/` 与 `experiments/stage5_loop/`；两项任务均已正常结束，产物已归档到 `runs/stage4_rl/`（42 文件）、`runs/stage5_loop/`（4 文件）、`runs/stage4_rl.json`、`runs/stage5_loop.json` 与 `runs/logs/`，`experiments/` 再次删除。两个新脚本也已收编为薄封装。

---

## 6. 新增 / 变更资产

- `models/base/liquidai/LFM3/LFM3-1.7B-Base/`：用户要求补下的 LFM3 官方源模型（上游于 `vaultpls/LFM3-1.7B-Looped`）。2026-12-06 17:52 下载完成并校验：`model.safetensors` 3,457,635,448 字节，SHA256 `61a3f541d65b03a2180d08964bf0d55e349463a2706032814d455ae046bc8b59`（Xet I/O 报错后回退纯 HTTP 续传成功）。
- `configs/registry.yaml`：新增 `liquidai/LFM3` 条目与 `model_provenance` 说明（`<vendor>` = HF 仓库发布者，`vaultpls` 为社区 training-free depth-loop 衍生版，架构归 LiquidAI）。
- `src/llm_lab/config.py`、`notebooks/colab_quickstart.ipynb`：新建。
- `README.md` / `CONTEXT.md` / `RESULTS.md` / `RESEARCH_NOTES.md`：路径与进度同步到方案 A。


---

# 附录：升级为顶会开源惯例（2026-12-06 17:35 之后）

按用户选择「完全顶会标准」，在 Scheme A 基础上再做一次工程化升级。**所有旧文件均移动保留，未删除任何模型权重 / 数据集 / 评测 JSON。**

## A1. 包化

- `src/*` → `src/llm_lab/*`，19 个子包补齐 `__init__.py`。
- 新增 `src/llm_lab/cli.py`，提供 `train_main` / `eval_main` / `download_main`。
- `src/config.py` → `src/llm_lab/config.py`，新增 `PACKAGE_DIR`。
- `pyproject.toml`：`package-dir = {"" = "src"}`, `include = ["llm_lab*"]`，3 个 `[project.scripts]` 入口。setuptools 解析验证通过。
- `requirements.txt`、`Makefile`、`LICENSE`、`THIRD_PARTY_NOTICES.md`、`.gitignore` 新建。

## A2. 逻辑出 `scripts/`

| 原位置 | 现位置 |
|---|---|
| `scripts/eval/run_stage2_eval.py` (459 行) | `src/llm_lab/eval/baselines/stage2.py` |
| `scripts/eval/stage1_check.py` (251 行) | `src/llm_lab/eval/baselines/stage1.py` |
| `scripts/run_stage3_sft_soup.py` (200 行) | `src/llm_lab/posttrain/sft/soup_driver.py` |
| `scripts/train/run_stage5_sft.py` | `src/llm_lab/posttrain/sft/stage5_driver.py` |
| `scripts/queues/*.py` (11 个 / 1030 行) | `src/llm_lab/orchestration/` |
| `scripts/download/*.py` (8 个) | `src/llm_lab/data/download/` |
| `scripts/net/speed_probe.py` | `tools/net/` |
| 其余 35 个 `.ps1` + `nodes.txt` | `tools/legacy_launchers/`、`tools/net/`（**全部保留**） |

`scripts/` 现在只有 `train.py` / `eval.py` / `download.py` / `run_stage4_rl.py`（均为 ≤20 行薄封装）+ `README.md`；Stage-4 训练逻辑位于 `src/llm_lab/posttrain/rl/stage4_driver.py`，并由 `llm-train stage4` 暴露。

## A3. 配置实验化

`configs/experiments/` 新增 `base.yaml` + 13 个 Hydra 风格实验配置（E0、E1b、E2、E3/E4、E8、Stage1、Stage2、SFT、soup、Stage5、OPD/MOPD、Pipeline、严格 held-out）。`registry.yaml` 的 `paths.src` 与 `src:` 段已改到新包路径。

## A4. 测试与自检

| 检查 | 结果 |
|---|---|
| `python -m unittest discover -s tests` | **15 tests, OK** |
| `py_compile`（`src/` + `scripts/` + `tests/` + `tools/`） | **110 files, 0 errors** |
| PowerShell AST 解析 | **35 files, 0 parse errors** |
| `python -m llm_lab.config` | 正常，40 + 16 = 56 |
| `python scripts/{train,eval,download}.py --help` | 三个都正常 |
| setuptools `build_meta.get_requires_for_build_wheel()` | 成功，3 个 entry points |
| `configs/registry.yaml` ↔ 磁盘 | 40 / 16 双向零差异 |

## A5. 模型计数不变

`models/` 仍是 40 base + 16 derived = 56，顶层只有 `base` 与 `derived`。
`data/` 仍为零脚本、零 adapter、零 `__pycache__`。

## A6. 并行会话产物

另一会话在本次重构后继续推进 Stage-4 RL / Stage-5 Loop，并把包名改为 `llm_lab`、新增 11 个 notebook 与 `tests/test_config_integrity.py`。这些产物均已保留并纳入同一套验收：

- `unittest discover -s tests`：**20 tests, OK**
- `py_compile`：**116 文件, 0 错误**
- PowerShell 解析：35 文件, 0 错误
- `experiments/` 不存在；Stage-3/4/5 产物全部在 `runs/`。
