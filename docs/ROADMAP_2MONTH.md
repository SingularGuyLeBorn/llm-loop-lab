# Looped Transformer 研究与工程路线图（2026-12-08 同步版）

> **原则**：模块化推进（不卡死周数），所有实验严格零泄漏、配对统计检验（McNemar `p < 0.05`）、记录真实墙钟 TPS；本地 **RTX 5070 Ti 16GB** 严格单任务串行，训练指标统一接入 **SwanLab**（`--swanlab --swanlab_project llm-loop-lab`）。
>
> - 开源仓库：https://github.com/SingularGuyLeBorn/llm-loop-lab
> - Recurloop 架构讨论笔记：[RECURLOOP_DISCUSSION_NOTES_20261208.md](RECURLOOP_DISCUSSION_NOTES_20261208.md)

---

## 一、截至 2026-12-08 已钉死的基线与核心发现

1. **三档规模双轴反向分化（`400M / 766M / 1.3B`）**
   - 竖轴 `d1→d2` 隐状态相对变化量随规模缩小 **4.4×**（`0.326 → 0.205 → 0.074`，`1.3B` 余弦达 `0.997`）；横轴 `p1→p2` 在 `1.3B` 反增至 `0.877`（余弦 `0.544`）。
   - 预训练放弃 `K=1` 监督导致三尺寸 `passes=1` 全线崩盘（GSM8K：`16% / 8% / 14%`），已获 Recurloop 一作冯文俊亲口确认（团队未做后训练，且预计发布 `Recurloop v2`）。
2. **竖轴砍半（`d=8 → 4`）全 10 项基准验证**
   - `Recurloop-766M` 10-Bench 宏平均：`base (d=8) = 45.37%`，`soup2 (d=8) = 43.54%`，`soup2 (d=4) = 42.61%`（全 10 项仅差 `0.93pp`，HumanEval+/MBPP+ 零掉分，提速 `1.6–1.77×`）。
   - `Recurloop-1.3B` 严格留出 `n=400`：`d=6 (74.25%, 1.26×)` 名义高于 `d=8 (72.25%)`（`p = 0.256`）。
3. **单遍救活（`pjit`）严格留出 `n=400` 实锤**
   - `pjit180 soup_040` 在 GSM8K 400 题留出集上：`p=1` **`35.25%`**（相对原版 `8%` 提升 **4.4×**），`p=2` **`57.50%`**（高于原版 `54.75%` 且墙钟快 21%）。
4. **模板过拟合排雷与零泄漏多领域语料就绪**
   - 10-Bench 验货抓出旧模板数学 `soup2` 在 `GSM-Symbolic` 暴跌 `-15.5pp`。
   - 已建成 [multidomain_midtrain_v2.jsonl](../data/synthesis/generated/multidomain_midtrain_v2.jsonl)（`30,000` 训练 + `600` 验证：数学 `9,200` + 通用 `fineweb-edu 7,400` + 代码 `7,000` + 推理 `6,400`），通过 10-bench `26,853` 题 / `680,413` 个 13-gram 严格零泄漏审计（`post_filter_leak = 0`）。

---

## 二、短期计划（接下来 1–2 周，主力打穿 `Recurloop-766M`）

### Step 1 · 多领域零泄漏 Mid-train 受控对照（正在运行）
- **Arm 1（固定 `K=2` 对照）**：`Recurloop-766M` + `multidomain_midtrain_v2.jsonl`（400 步 BF16 LoRA + Soup）— 已训完。
- **Arm 2（随机 `K ∈ {1,2,3}` `pjit` 核心臂）**：100% 同数据/同步数/同种子 — 正在训练。
- **4 项晴雨表验收**：`GSM-Symbolic (200)`、`MATH500 (100)`、`BBH (272)`、`GSM8K 留出 400 (p=1, p=2)` → 输出 `BAROMETER_REPORT_20261208.md`。
- **可选加测**：同数据补一臂 **BF16 + 8-bit AdamW 低 LR 全参 Mid-train**，硬碰硬对比「全参 vs LoRA」。

### Step 2 · 非 Loop 稠密双胞胎对照（隔离数据红利）
- **Arm 3**：`MiniCPM5-1B-Base` 吃**完全同一份 `multidomain_midtrain_v2.jsonl`** + 同预算 Mid-train & Soup，对比**同数据增量 $\Delta$** 与 **同墙钟 TPS 下的帕累托前沿**。

### Step 3 · GRPO（RLVR）激发 Thinking，检验一作反假设
- 在 Step 1 强底座上用零泄漏数学/代码客观规则奖励跑 **GRPO**（可配合 `Recurloop-1.3B` 做 OPD 保分布蒸馏）。
- **核心检验**：对比 **Base** vs **Thinking-RL** 在竖轴 `T ∈ {2, 4, 6, 8, 12}` 上的准确率曲线和隐状态余弦——直接验证一作冯文俊的假设「Thinking 充分激发后，竖轴 `T` 能否重新拉开差距」，同时对比「单调 `T`」vs「单调 `K`」vs「双轴 `T × K` 联合控 effort」帕累托前沿。

### Step 4 · 完整 10-Bench 终审 + 评测提速
- 胜出模型拉齐全部 10 个官方 benchmark（目标宏平均稳超原版 `45.37%` 且大部单项上涨）。
- 工程提速：Windows 端给 `reference` 评测补纯 PyTorch Batching（并发 16–32 题），或在 WSL2 / Colab Linux 启用 `FastRecurloopEngine`（Triton + FlashAttention-2 + CUDA Graph）。

---

## 三、长期计划（三条并行主线，按空闲时间推进）

1. **研究与论文/技术报告主线**
   - 把 **「预训练固定 `K ≥ 2` 冲上限 + 轻量 Mid-train/RL 随机 `K` 补弹性 + 双轴 `T × K` 动态路由」** 做成带多随机种子、大样本 McNemar 检验与跨架构对照的完整技术报告。
   - 跟进 **`Recurloop v2`** 发布，并将已验证的配方择机迁移到 `1.3B`（及更大尺寸）；探索 `不对称双流 mHC + 竖轴 Block AttnRes` 架构消融。
2. **硬核技术专栏（严格遵循 `writing-spec.md`）**
   - 第一篇：从 `Saunshi 2025` 参数减半 PPL 变差但数学反超悖论切入，贯通 DEQ 隐式梯度、Neumann 级数、快权重优化器与手算推导。
   - 后续篇：Recurloop 纵横双轴与不对称双流 HC 差分放大机理、跨家族循环坍缩与双轴弹性实测、以及 `SWE-PreTrain (22.8M)` 等小模型前沿拆解。
3. **开源作品集维护（`llm-loop-lab`）**
   - 保持代码、零泄漏数据管线、SwanLab 实验记录与评测报告持续公开可复现。
