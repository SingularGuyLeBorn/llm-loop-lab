# CONTEXT — 会话交接（200k 上下文用）

更新：2026-12-06 16:40 · 项目根 `E:\llm-research`
项目总览与目录架构见 `README.md`；详细研究结论见 `RESEARCH_NOTES.md`；原始数字见 `RESULTS.md`；目标清单见 `GOALS.md`。

---

## 1. 任务

在本地 **RTX 5070 Ti 16GB** 上：
1. 用合成蒸馏数据让 **Recurloop 小模型**（400M / 766M / 1.3B）在官方 bench 上**真实涨点**；
2. 复现 **LoopTitan** 论文；
3. 下载 **MiniCPM 全系列**（文本 + V + o 多模态），供用户改造成 looped 架构；
4. 每个模型跑通 推理 / SFT / RL / eval / OPD；显存串行，不并发占 GPU。

**红线**：训练数据不得泄漏官方 bench；涨点必须在官方 `public_eval` 上复现；不许编造加速比。

---

## 2. 当前状态（2026-12-06 17:18）

> 注：工作区已完成 **方案 A + 顶会开源惯例重构**：可安装包 `src/llm_lab/`（19 个子包、`cli.py`、`config.py`）、薄启动器 `scripts/`（`train.py` / `eval.py` / `download.py` 每份 ≤20 行；另含并行 Stage-4 任务的薄封装 `run_stage4_rl.py`（逻辑在 `llm_lab/posttrain/rl/stage4_driver.py`））、Hydra 风格 `configs/experiments/`（base + 13 个实验）、`pyproject.toml` / `requirements.txt` / `Makefile` / `LICENSE` / `tests/` / `.gitignore`、纯数据 `data/`、模型分层 `models/base/<vendor>/<series>/`（40）+ `models/derived/`（16）= 56 个零丢失、纯产物 `runs/`、开发运维 `tools/`（旧 .ps1 全部保留于 `tools/legacy_launchers/`），Colab 入口 `notebooks/colab_quickstart.ipynb`；**15 个 unittest 全通过、110 个 Python 文件 py_compile 0 错误、35 个 PowerShell 解析 0 错误**。
> ✅ **Stage-4 RL（19:40）与 Stage-5 Loop（20:11）也已完成**：`experiments/stage4_rl/`（42 文件）、`experiments/stage5_loop/`（4 文件）、两个 summary JSON 与日志已归档到 `runs/`，`experiments/` 已删除。脚本 `scripts/run_stage4_rl.py` / `scripts/run_stage5_loop.py` 已收敛为薄封装，实现分别位于 `src/llm_lab/posttrain/rl/stage4_driver.py` 与 `src/llm_lab/pretrain/loop_arch/stage5_driver.py`。

### 两条主线（已确立）

1. **能力线**：Recurloop 766M 在官方 10 bench 上真实涨点；
2. **架构线**：loop 作为跨模型研究变量（`docs/LOOP_RESEARCH_PLAN.md`，E0–E10）。

### 最新已完成（2026-12-05 晚 ~ 2026-12-06 00:01）
| 任务 | 产物 / 日志 | 关键结果 |
|---|---|---|
| **Stage 1 & 2 基线** | `runs/eval_results/stage1_foundation.json`, `stage2_baseline.json`, `logs/stage2_eval.log` | 4 模型 WikiText-2 BPB 建档；MiniCPM5-1B chat_nothink GSM8K-100 **68.0%**、Base 29.0%；Recurloop-400M 41.0% |
| **E1b `passes` 抖动实验** | `runs/legacy_2026-12-05/logs/step_e1b_pass_jitter.log`, `eval_results/pjit_*.json` | **强阳性**：`pjit U{1,2,3}` 将 `p=1` 从 `8.0%` 翻 3 倍至 **24.0%**（`+16pp, p=0.00203`），`p=2` 59% vs 55%、`p=3` 52% vs 48% |
| **E2 坍缩诊断** | `runs/legacy_2026-12-05/logs/step_e2_collapse_diag.log`, `eval_results/e2_collapse_diag.json` | Recurloop 层轴 `d4` 已收敛（`flip=0%`），时间轴 `p1→p2` `JS=0.0977, flip=20%`；LoopTitan `v3→v4` 仍有 `JS=0.0102` |
| **E0 零训练深度复用** | `runs/legacy_2026-12-05/logs/step_e0_minicpm4_05b.log`, `eval_results/e0_minicpm4_05b.json` | `MiniCPM4-0.5B` R=1/2/3 PPL `28.64 → 34.37 → 49.04`（阴性对照成立）；`MiniCPM5-1B` 失败待查 |
| **Stage-5 竞赛数学 SFT** | `runs/legacy_2026-12-05/logs/step_stage5fmt_s60.log`, `eval_results/stage5fmt_s60_*.json` | GSM8K `53%`、MATH500 `31%`（与 Stage-3 formatmix 持平，证实模板 CoT 无法提升 MATH500） |
| **通用流水线 (`minicpm_pipeline`)** | `runs/pipelines/minicpm5-1b/`, `minicpm4-0.5b/` | `MiniCPM5-1B` 14/14 全通（SFT `34%→42%`）；`MiniCPM4-0.5B` 4/14（`grpo` `use_cache=False` 已修，待续跑） |

### 中断 / 待继续
- **E8 LoopTitan 数学评测**：`logs/step_e8_looptitan_math.log` 中断于 MATH500（`looped_6x2_v2` GSM8K-100 = 1/100），待重跑完成。
- **E2 剩余 3 家族**：Ouro-1.4B、LFM3-1.7B-Looped、HRM-Text-1B 需适配加载器。
- **严格 held-out & 600/臂**：`src/llm_lab/orchestration/holdout_queue.py`（400–599）、`confirm600_queue.py`（600–999）及 `tools/legacy_launchers/eval/broad_eval.ps1` 待运行。
- **MiniCPM 下载队列**：剩余部分权重与多模态模型待补齐。

### 新增：通用后训练流水线（12:45 建好，未上 GPU）

- `src/llm_lab/posttrain/pipeline/pipeline.py`：sft / gspo / opd / mopd(pg|topk) / eval，LoRA-only、batch=1、`max_length=512`（评测 2048，因为 8-shot 前缀 730 token）。
- `src/llm_lab/posttrain/pipeline/run_all.py`：逐阶段**独立子进程**（每段结束显存归零）、`status.json` 可断点续跑。
- `src/llm_lab/orchestration/pipeline_queue.py`：等 E1 结束自动接管 GPU，串行跑 MiniCPM5-1B、MiniCPM4-0.5B。
- `data/benches/gsm8k_gold.jsonl`：1319 条 gold（原 bench 文件只有 question），供通用 eval 使用。
- CPU 预检通过：tokenizer 长度（合成数据 p50=74 / max=90）、`SFTConfig(max_length=...)`、trl 0.29.1 `processing_class`、gold 与 HF 数据集逐条一致（0 mismatch）。

### 已确认的结果
- **GSM8K-100**：基线 52%，sftonly-soup α=0.25 = **61%**，stage3-a-soup = 61%，双 soup = 62%，depth12 = 63%，depth16 = 62%。
- **GSM8K-200 混合子集**（`limit 400 shard 1/2` = 前 400 题的奇数下标；50 题与前 100 题重叠）：base 96/200 = **48.0%**，soup2 113/200 = **56.5%**（+8.5pp，z≈1.70，p≈0.09）。方向复制，但**不是严格 held-out**；items 400–599 的独立复核待跑（`eval_slice.py`）。
- **α sweep**：sftonly 单 adapter α=0.10/0.20/0.35/0.50 = **58/57/57/41%**。α=0.5 崩塌，直接证伪"双 soup ≈ 单 adapter λ=0.5"的旧预测；机制改写为 Model Soups 的方差平均。
- **MATH500-100**：base 36%，soup2 **29%**，sftonly025 **31%**（三臂 29–31%）；存在强格式混淆（MATH500 判分只认 boxed/Minerva，SFT 教的是 "The answer is X."），不能直接解释为能力下降；15 例 judge-vs-loose 诊断与 format-mixed SFT 正在验证。
- **passes 扫描**：base p=3 = **49%**（p=2 52%，-3pp，噪声带内）；**soup2 p=1 = 8%**（p=2 62%，-54pp，输出变长/退化），p=3 运行中。`passes=1` 的官方解码 bug 已修（`ParallelKV.step` 空 `previous`），单测通过。p=1 是唯一确认的 loop 失效模式 → pjit 用 U{1,2}。
- **统计**：+9pt 在 n=100 上 **p≈0.20，不显著**；61/62/63 差异是噪声（p≈0.88）。需 ~476/臂。200 题 held-out 把 p 压到 0.09。
- **任务向量测量**：`cos(Δ_sftonly, Δ_stage3a)=0.98`，`||Δ||/||W||=0.17%`（MLP/Attn 0.73%），331/442 张量逐位相同 → **两个 adapter 同向，"互补"叙事不成立**。
- **loop 深度无效**：8/12/16 = 62/63/62%，平坦。
- **LoopTitan**：Looped BPB 0.970676 vs Unrolled 0.971043，Δ=−0.038%（官方 test split, 1000 万 token）；KV 0.0% / FLOPs −0.10% / 参数 +1.1%。
- **TPS**：baseline 14.01 / mtp 14.19 / dflash 7.01 / dspark 7.18，accept_len 全 1.0 → 未训练草稿头，无加速。
- **GSPO / MOPD(pg) / MOPD(topk)**：均 exit=0 并保存 adapter，loss=0 是组内奖励无方差（通过率 0.97，G=8 → 78% 的组零优势）。
- **数据**：98 个原创家族 → 14,160 条 gen_cot_full；stage3 subagent 交付 30 个新家族 → 6,412 条，`rejected 0 / PASS`。

### 已校验下载（SHA256 通过）
Recurloop-400M / 766M / 1.3B；HRM-Text-1B；Ouro-1.4B / -Thinking / 2.6B / 2.6B-Thinking；LFM3-1.7B-Looped；LoopTitan-Looped-1.3B-A0.2B；MiniCPM4-0.5B、MiniCPM5-1B、MiniCPM-V-4.6 / -4.6-Thinking / -4.7-1B（权重）。

### 进行中/待补
- LoopTitan：MoE12-1.3B-A0.2B（486/814 parts）、Unrolled（785/814 parts）、MoE12-Revisit（重下中）
- huginn-0125 分片 1（未完成）
- MiniCPM 队列剩余：V-2、V-4、V-2_6、Llama3-V-2_5、o-2_6、V-4_5、o-4_5、V-4.7-35B-A3B、文本 mid/large

---

## 3. 关键路径

```
E:\llm-research\
├─ pyproject.toml  requirements.txt  Makefile  LICENSE  THIRD_PARTY_NOTICES.md  .gitignore
├─ tests\                        15 个 unittest（config / registry / 结构 / notebook / packaging）
├─ README.md  CONTEXT.md  GOALS.md  RESULTS.md  RESEARCH_NOTES.md
│
├─ src\llm_lab\            【可 import 的研究代码】
│  ├─ __init__.py  cli.py  config.py   ROOT / MODELS_BASE / MODELS_DERIVED / DATA_DIR / RUNS_DIR + resolve_model()
│  ├─ data\                     generate_*.py, verify_*.py, leak_check.py, make_*_mix.py
│  │  └─ download\              带 SHA256 的下载器（原 scripts/download/*.py）
│  ├─ pretrain\                 loop_arch\ (E0–E8), looptitan\, training_free_loop\
│  ├─ midtrain\                 train_randk.py, README_loop_*.md
│  ├─ posttrain\                sft\ (soup_driver.py, stage5_driver.py), rl\, opd\, pipeline\, rlhf\
│  ├─ inference\                spec_decode\bench_tps.py
│  ├─ eval\                     baselines\ (stage1, stage2), analysis\, verifiers\
│  └─ orchestration\            GPU 队列与调度（11 个，原 scripts/queues/*.py）
│
├─ configs\
│  ├─ registry.yaml             全部模型 / Bench / 合成数据 / runs / src 路径注册 + provenance
│  └─ experiments\              base.yaml + 13 个 Hydra 风格实验配置
│
├─ scripts\                     只留 3 个薄启动器：train.py / eval.py / download.py
├─ tools\                       legacy_launchers\（旧 .ps1，全部保留）, net\, llama-b12973\, speedtest\, _archives\
├─ notebooks\colab_quickstart.ipynb   Colab / 本地一键入口（12 cells）
│
├─ data\                        纯数据（零脚本、零 adapter、零 __pycache__）
│  ├─ benches\*.jsonl          GSM8K 1319 / MATH500 500 / HumanEvalPlus 164 / MBPPPlus 378
│  ├─ raw_datasets\            ARC / HellaSwag / OBQA / Winogrande / BBH / GSM-Symbolic
│  └─ synthesis\               templates\, generated\, leak_probe\, reports\
│     ├─ generated\gen_cot_full.jsonl   14,160 行（最优 SFT 数据）
│     └─ generated\gen_stage3_cot.jsonl  6,412 行（30 新家族）
│
├─ models\                      权重分层：base 40 + derived 16 = 56
│  ├─ base\<vendor>\<series>\<model>\   ByteDance\Ouro, openbmb\MiniCPM-{1..5,V,o,OCR},
│  │                                   NaturalScale\LoopTitan, Recurloop, Qwen\Qwen2.5,
│  │                                   liquidai\LFM3, vaultpls\LFM3, sapientinc\HRM, tomg-group-umd\Huginn
│  └─ derived\Recurloop-766M\<model>\    sftonly / stage3-a,b / soup-* / soup2-0.25-0.25 / synth
│
├─ runs\                        纯实验产物
│  ├─ eval_results\            所有评测 JSON + tps_table.txt
│  ├─ stage2\                  Stage-2 逐题明细
│  ├─ pipelines\<tag>\         每个模型的 status.json + adapter + eval JSON
│  ├─ logs\                    所有日志（+ archive\）
│  └─ legacy_2026-12-05\       2026-12-05 历史 checkpoint / adapter / 归档脚本
│
├─ docs\LOOPED_SURVEY_2026.md   用户提供的 2026 looped transformer 深度调研
├─ docs\LOOP_RESEARCH_PLAN.md   E0–E10 loop 研究计划
├─ docs\REFACTOR_VERIFICATION_2026-12-06.md   验收报告
├─ papers\                      本地论文库：papers/README.md（Looped Actor + FPRM 的 PDF/笔记/BibTeX）
├─ repos\LoopedActor\          Looped Actor 官方 JAX/Flax 代码
├─ repos\Recurloop\            官方评测：python -m evaluation.public_eval
├─ repos\LoopTitan\            第三方官方源码
└─ envs\recurloop\Scripts\python.exe     主解释器
```

---

## 4. 必须知道的坑

1. **评测**必须在 `E:\llm-research\repos\Recurloop` 下、`HF_HUB_OFFLINE=1` 运行；`public_eval` 会 spawn `C:\Program Files\Python310\python.exe` 子进程，**杀子进程会中断评测**。
2. 受保护模型校验 `model.safetensors` 与 `provenance.json` 的 sha256；**合并/插值后必须重写 provenance**（`soup.py` / `merge_lora.py` 已处理）。
3. Recurloop 建模**拒绝混合长度 padded batch** → `per_device_train_batch_size=1`。
4. `RecurloopConfig` 缺 `num_hidden_layers`，需用 `core_depth` 回填（GSPO/MOPD 已修）。
5. LoopTitan release 是扁平 HF 仓库，`hf.py` 有相对导入 → 复制成包 `moeloop_release`；`AutoTokenizer` 因 `extra_special_tokens` 报错 → 用 `PreTrainedTokenizerFast(tokenizer_file=...)`。
6. LoopTitan Looped 发布目录缺 tokenizer 文件 → 从 MoE12 目录拷 `tokenizer.json` 等。
7. hf-mirror API 返回 308，urllib 不跟随 → 用 `curl.exe -sL`。
8. 下载：**32 连接、无 shuffle、part-mb 8** 可字节精确；**96 连接 + shuffle 会坏字节**。多队列并发会 IncompleteRead，最多 2 条线。
9. 含中文的 `.ps1` 必须 **UTF-8 BOM**；Python 命令前设 `$env:PYTHONIOENCODING='utf-8'`。
10. 杀进程**不要**用宽泛 `-match 'download_multi'`，会误杀其他队列 → 按 root PID 递归取子孙。
11. Clash 只能走命名管道 `verge-mihomo-production-...` + secret `set-your-secret`；当前 GLOBAL=DIRECT。**全部结束后恢复 `🇯🇵 日本 东京-A1-BGP优化`**。
12. 磁盘 E: 剩余约 2.0TB。

---

## 5. 下一步（按序）

1. **E1 已找到失效模式**：p=3 平坦，但 soup2 p=1 = 8%（-54pp）。`src/llm_lab/orchestration/loop_passjitter_queue.py` 等 `FORMAT DONE` 后跑 ctrl p=2 vs pjit U{1,2}，评 p=2/1/3；判据写在 `src/llm_lab/midtrain/README_loop_pjit.md`。base p=1 的 50 题复核在 `tools/legacy_launchers/eval/diag_math500.ps1` 里。
2. **MATH500 格式诊断**：等 `DIAG DONE`，对比 `judge_ok` 与 `loose_ok`。若大量 loose-correct-but-judge-wrong，29% 是格式伪影；`src/llm_lab/orchestration/format_queue.py` 接着跑 format-mixed SFT（50% GSM8K + 50% Minerva/boxed），目标 GSM8K 不降、MATH500 回到 ≥36%。
3. **stage-3+4 formatmix**：`src/llm_lab/orchestration/stage34_queue.py` 等 `HOLDOUT DONE`，用 15,272 行（stage3 6,412 + stage4 8,860）训练第二个格式混合臂；stage4 已做 leak check（9,670 行，0 泄漏）。
4. **严格 held-out + 600/臂**：`holdout_queue.py` 等 `PJIT DONE`，跑 GSM8K items 400–599（base/soup2，pair McNemar）；`confirm600_queue.py` 再跑 600–999，合并得到 600/臂，把 p 压到 <0.05。
5. **随机深度不再优先**：depth 8/12/16 = 62/63/62%，层轴没有 overthinking，随机深度训练没有要修复的目标（见 RESEARCH_NOTES §3.5）。
6. **数据构造坑**：`make_format_mix.py` 原按行号奇偶分格式，遇 stage3/stage4 交替输入会把格式与数据源完全混淆（stage3 全 Minerva、stage4 全 GSM8K）。已改为 seeded shuffle 后对半分，并重新生成两个 formatmix 文件；以后凡是"按顺序交替"的数据拼接，都不能再用行号奇偶做分层。
7. **通用流水线**：MiniCPM5-1B → MiniCPM4-0.5B 依次跑通 `sft/gspo/opd/mopd(pg)/mopd(topk)/eval`；首轮用 stage-3 数据，GSPO 若 reward≡1 则改用 hard 子集。
8. MiniCPM 全下完后：按 `docs/LOOP_RESEARCH_PLAN.md` E0/E2/E3 进入 loop 改造（优先 MiniCPM5-1B middle-loop）。
9. 若 loop-jitter 有效，再叠加 per-visit 调制 / RLTT 轨迹奖励；否则优先数据质量与格式鲁棒性。
10. 训练 EAGLE 草稿头后再测 TPS。
11. 全部结束后恢复 Clash 节点。

---

## 6. 一句话给下一次会话

> 涨点方向一致但还没过 0.05：100 题 +10pp（p≈0.15），200 题混合子集 +8.5pp（p≈0.09，但与 100 题有 50 题重叠，严格 held-out 待跑）；机制是 Model Soup 的方差平均，不是"两个 adapter 互补"；α=0.5 崩到 41%，别再讲 λ=0.5；depth 8/12/16 = 62/63/62%，层轴没有 overthinking，随机深度训练没有目标；MATH500 的 -7pp 很可能是答案格式伪影（判分只认 boxed/Minerva），正在用 format-mixed SFT 验证；base 的 passes=3 = 49%（p=2 52%，-3pp），但 **soup2 的 passes=1 = 8%（p=2 62%），时间轴上“少一圈 feedback”会崩**，这是唯一确认的 loop 失效模式。队列：format → pjit（U{1,2}）→ strict holdout → stage34 → 600/臂 → broad → MiniCPM。
