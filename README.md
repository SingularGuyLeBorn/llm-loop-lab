# LLM Research Workspace (`E:\llm-research`)

> **本地硬件**：RTX 5070 Ti 16GB（严格串行占用 GPU）· **云端扩展**：VS Code 官方 `Google Colab` 插件直连云端 GPU/TPU
> **架构原则（方案 A / 顶会开源惯例）**：可安装包 (`src/llm_lab/`)、薄启动器 (`scripts/`)、结构化配置 (`configs/`)、纯数据 (`data/`)、只读底座 (`models/base/`)、派生权重 (`models/derived/`)、纯实验产物 (`runs/`)、开发运维 (`tools/`) 与 Colab 入口 (`notebooks/`) 彻底解耦；依赖、许可证、测试在根目录一眼可见。

---

## 1. 目录架构设计

```text
E:\llm-research\
├─ pyproject.toml               # 可安装包 recurloop-lab（import 名 llm_lab）；[project.scripts] 三个 CLI 入口
├─ requirements.txt  Makefile   # 依赖与常用命令
├─ LICENSE  THIRD_PARTY_NOTICES.md
├─ .gitignore                   # runs/ models/ data/generated/ cache/ envs/ experiments/
├─ README.md  CONTEXT.md  GOALS.md  RESULTS.md  RESEARCH_NOTES.md
├─ tests/                       # unittest 冒烟测试（config / registry / 结构 / notebook）
│
├─ src\llm_lab\           # 【可 import 的研究代码】单一包，按生命周期分层
│  ├─ __init__.py  cli.py  config.py    # 三个 CLI dispatcher + LLM_RESEARCH_ROOT 路径解析
│  ├─ data\                     # 合成数据生成、格式混合、防泄漏检查
│  │  └─ download\              # 带 SHA256 校验的下载器（原 scripts/download/*.py）
│  ├─ pretrain\                 # loop_arch/ (E0–E8), looptitan/, training_free_loop/
│  ├─ midtrain\                 # train_randk.py, passes-jitter, 两份 loop README
│  ├─ posttrain\                # sft\ (含 soup_driver.py, stage5_driver.py), rl\, opd\, pipeline\, rlhf\
│  ├─ inference\                # spec_decode/bench_tps.py
│  ├─ eval\                     # baselines\ (stage1.py, stage2.py), analysis\, verifiers\
│  └─ orchestration\            # GPU 队列与调度（原 scripts/queues/*.py）
│
├─ configs\
│  ├─ registry.yaml             # 模型 / bench / 合成数据 / runs / src 路径注册 + provenance
│  └─ experiments\              # Hydra 风格实验配置（base + 13 个实验）
│
├─ scripts\                     # 【只留薄封装，每个 ≤ 20 行】
│  ├─ train.py  eval.py  download.py  README.md  run_stage4_rl.py（薄封装，逻辑在包内）
│
├─ tools\                       # 【开发运维，非研究对象】
│  ├─ legacy_launchers\         # 原 Windows .ps1 启动器/监督脚本，全部保留未删除
│  ├─ net\                      # clash / speedtest / nodes.txt
│  └─ llama-b12973\  speedtest\  _archives\
│
├─ notebooks\colab_quickstart.ipynb   # 12 cells，本地 / Colab 通用
│
├─ data\                        # 【纯数据】零脚本、零 adapter、零 __pycache__
│  ├─ benches\  raw_datasets\  synthesis\{templates,generated,leak_probe,reports}
│
├─ models\                      # 【权重分层：56 个模型，顶层只有 base/ 与 derived/】
│  ├─ base\                     # 40 个，<厂商>/<系列>/<模型>
│  │  ├─ openbmb\               # MiniCPM-1…5, -V, -o, -OCR
│  │  ├─ ByteDance/Ouro\        # 4
│  │  ├─ NaturalScale/LoopTitan\# 4
│  │  ├─ Recurloop\  Qwen/Qwen2.5\  liquidai/LFM3\  vaultpls/LFM3\
│  │  └─ sapientinc/HRM\  tomg-group-umd/Huginn\
│  └─ derived\Recurloop-766M\   # 16 个可清理派生模型
│
├─ runs\                        # 【纯实验产物】零源码
│  ├─ eval_results\  stage2\  pipelines\  logs\
│  └─ legacy_2026-12-05\        # 历史 checkpoint / adapter / 归档脚本
│
├─ papers\                      # 本地论文库：PDF + 阅读笔记 + BibTeX（Looped Actor / FPRM）
├─ repos\                       # 第三方官方代码库 (Recurloop/, LoopTitan/)
├─ envs\                        # 主 Python 环境 (recurloop/)
└─ cache\                       # HuggingFace / uv 缓存
```

> 注：Stage-3 / Stage-4 RL / Stage-5 Loop 三个后台任务均已完成，产物分别归档到 `runs/stage3/`、`runs/stage4_rl/`、`runs/stage5_loop/`（含各自 summary JSON 与日志），`experiments/` 已删除；`scripts/run_stage4_rl.py`、`scripts/run_stage5_loop.py` 均为薄封装，实现在 `src/llm_lab/`。

---

---

## 2. 研究计划与当前进度总览（2026-12-06）

> 详细原始数据见 [RESULTS.md](RESULTS.md)，完整实验方案见 [docs/LOOP_RESEARCH_PLAN.md](docs/LOOP_RESEARCH_PLAN.md)，可执行队列见 [CONTEXT.md](CONTEXT.md)。

### 主线一：能力线（零泄漏合成数据 + 后训练真实涨点）
- **零泄漏合成数据**：Stage-1/2（14,160 行）、Stage-3（6,412 行，30 家族）、Stage-4（9,670 行，37 家族）、Stage-5（10,400 行，26 竞赛数学家族）全部通过 `leak_check.py`（0 泄漏）与独立复算（0 错）。
- **GSM8K（Recurloop-766M）**：Base `52%` → `sftonly` soup α=0.25 `61%` → 双 adapter `soup2` `62%` → Stage-3 `formatmix` soup **`64%`**（+12pp）。200 题混合子集 `48.0% → 56.5%`（p≈0.09）。**待做**：严格 held-out（items 400–999）扩至 600 题/臂压到 `p < 0.05`，以及 `broad_eval`（ARC / OBQA / HellaSwag / Winogrande × 600 题）。
- **MATH500（Recurloop-766M）**：Base `36%`，4 组模板 CoT SFT+soup 均在 `29–31%`；`diag_math500` 已排除格式伪影，证实简单模板 CoT 导致竞赛数学推理轻微退化。
- **通用后训练流水线**：`MiniCPM5-1B` 已跑通 14/14 阶段（GSM8K-100：`34% → SFT 42%`）；`MiniCPM4-0.5B` 完成 4/14（`grpo` `use_cache=False` 已修，待续跑）；`src/llm_lab/posttrain/sft/soup_driver.py` 正在后台跑 Stage-3 SFT+soup 对比。

### 主线二：架构线（E0–E10 跨模型 Loop 研究）
| 实验 | 内容 | 状态 | 核心发现 / 下一步 |
|---|---|---|---|
| **Stage 1 & 2** | 基础环境与 4 模型统一基线 | ✅ 完成 | `MiniCPM5-1B` chat_nothink GSM8K `68%`；4 模型 WikiText-2 BPB 建档 |
| **E0** | 零训练深度复用阴性对照 | 🟡 部分完成 | `MiniCPM4-0.5B` R=1/2/3 PPL 单调恶化 (`28.64→49.04`)；`MiniCPM5-1B` 待修报错 |
| **E1 / E1b** | 时间轴 `passes` 扫描与抖动训练 | ✅ **强阳性** | 固定 `p=2` 模型在 `p=1` 全崩至 `8%`；`U{1,2,3}` 等算力训练将 `p=1` 翻 3 倍至 **`24%`** (`p=0.002`)，且 `p=2/3` 全面占优 |
| **E2** | 跨家族 Loop 坍缩诊断 | 🟡 部分完成 | Recurloop 层轴 `d4` 已收敛 (`flip=0%`)、时间轴 `p1→p2` 脉冲精化 (`JS=0.0977, flip=20%`)；LoopTitan 无早坍缩。待补 Ouro/LFM3/HRM |
| **E8** | LoopTitan 数学任务复测 | 🟡 中断待续 | 官方 test split BPB 已复现 (`0.9707 vs 0.9710`)；GSM8K/MATH500 待重跑完成 |
| **E3 / E4** | MiniCPM5-1B middle-loop + FiLM 调制 | ⬜ 待启动 | `src/llm_lab/pretrain/loop_arch/run_e3_e4_middle_loop.py` 已就绪，核心架构对照实验 |
| **E5–E7, E9–E10** | FBT 反馈 / 选择性第二遍 / RLTT / KV 共享 / MoE | ⬜ 规划中 | 见 [docs/LOOP_RESEARCH_PLAN.md](docs/LOOP_RESEARCH_PLAN.md) |

---

## 3. 快速上手（本地 5070 Ti & VS Code Colab）

### 论文与参考代码
- `papers/looped_actor_2026/` — Looped Actor (arXiv:2609.37432, 2026-09-29)，PDF + [笔记](papers/looped_actor_2026/notes.md) + BibTeX。
- `papers/fprm_2026/` — FPRM 核心论文 (arXiv:2606.18206, 2026-06-16)。
- `repos/LoopedActor/` — 论文官方 JAX/Flax 代码（上游 `camail-official/LoopedActor`）。
- 索引：`papers/README.md`；机器可读元数据见 `configs/registry.yaml:papers`。

### 安装与自检
```bash
envs\recurloop\Scripts\python.exe -m pip install -e .     # 若环境有 pip
envs\recurloop\Scripts\python.exe -m unittest discover -s tests -v
```

### 三条薄启动器 / 三个 CLI 入口
```bash
python scripts/train.py soup --help          # 或 llm-train soup --help
python scripts/eval.py stage2 --help         # 或 llm-eval stage2 --help
python scripts/download.py minicpm --help    # 或 llm-download minicpm --help
```

### 统一路径解析（不再硬编码路径）
```python
from llm_lab.config import resolve_model, list_base_models, RUNS_DIR, DATA_DIR

model_path = resolve_model("MiniCPM5-1B")      # -> models/base/openbmb/MiniCPM-5/MiniCPM5-1B
soup_path  = resolve_model("Recurloop-766M-soup2-0.25-0.25")
```

### 实验配置
所有实验参数集中在 `configs/experiments/*.yaml`（Hydra `defaults: base`），例如
`configs/experiments/e3_e4_middle_loop.yaml`、`stage2_baseline.yaml`、`soup_alpha.yaml`。
新增实验只加一份 yaml + 一个包内模块，`scripts/` 不需要新增文件。

### VS Code Google Colab 工作流
1. 在 VS Code 打开 [`notebooks/colab_quickstart.ipynb`](notebooks/colab_quickstart.ipynb)，右上角 **Select Kernel → Google Colab → Auto Connect**；
2. Notebook 会把项目根与 `src/` 加入 `sys.path`，并设置 `LLM_RESEARCH_ROOT`（本地默认 `E:\llm-research`，Colab 设为挂载目录），直接 import `llm_lab` 复用全部代码。

---

## 4. 一键全流程（已实测）

```bash
python -m llm_lab.orchestration.full_pipeline \
    --model Recurloop-766M --steps 30 --rows 300 --eval-n 20 --reuse-base-eval
```

串行执行：零泄漏数据校验 → 合成数据切片 → LoRA SFT → adapter 合并 → 模型 soup →
官方 GSM8K harness 评测（base vs soup）→ `runs/full_pipeline_<model>/report.{json,md}`。
**派生权重写入 `runs/`，不污染 `models/derived/`**（后者只放注册过的精选模型）。

2026-12-06 实测（RTX 5070 Ti，Stage-4 任务并行占卡）：LoRA 30 步 / 300 行，
GSM8K 前 20 题 `passes=2, depth=8`，base `11/20 = 55%` → soup(α=0.25) `12/20 = 60%`。
样本仅 20 题，**只证明流程闭环，不构成显著性结论**；扩样本见
`configs/experiments/gsm8k_strict_holdout.yaml`。
