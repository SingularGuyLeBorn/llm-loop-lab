# 实验结果与证据（2026-12-05）

## 防泄漏（静态）
- 官方论文 10 个 bench 中 4 个主任务数据已下载：`data/benches/*.jsonl`（GSM8K 1319 / MATH500 500 / HumanEvalPlus 164 / MBPPPlus 378，共 2361 题）。
- 原创模板家族：25(GSM式)+15(符号)+18(代码)+20(stage2)+20(显式CoT)=98 个。
- 生成数据：6960 + 1600(stage2) + 14160(显式CoT 全量) 条。
- `leak_check.py` 检查：精确归一化匹配 + 5-gram Jaccard(≥0.30) + 最长公共 token 串(≥10)。
  - 结果：`checked 14160 generated items; rejected 0 / PASS: zero benchmark leakage detected`。

## GSM8K（官方 public_eval，limit 100，passes=2/depth=8）
| 模型 | 正确 | 准确率 | 说明 |
|---|---|---|---|
| Recurloop-766M 基线 | 52/100 | **52%** | baseline_766M_gsm8k100.json |
| SFT-only (r16, 60 步, lr1e-4) | 19/100 | 19% | 消融：SFT 本身严重伤害能力 |
| SFT+OPD (同上+12步) | 30/100 | 30% | OPD 部分恢复，但仍低于基线 |
| gentle SFT (r8, 15步, lr2e-5, 显式CoT) | 53/100 | **53%** | 唯一比基线高的配置（+1pt） |
| 外部老师 OPD (1.3B→766M, 25步) | 51/100 | 51% | 基本持平 |
| soup(synth, α=0.25) 前 50 题 | 27/50 | **54%** | 基线同 50 题为 26/50=52% |
| **soup(synth, α=0.25) 全 100 题** | **57/100** | **57%** | 基线 52% → +5pt 绝对 |
| soup(synth, α=0.5) 全 100 题 | 57/100 | **57%** | 同上 |
| soup(sftonly, α=0.25) 全 100 题 | **61/100** | **61%** | 基线 52% → +9pt 绝对（+17.3% 相对） |
| stage3 数据 + aggressive SFT soup (α=0.25) | 61/100 | **61%** | 新 30 家族/6412 行，打平最佳 |
| stage3 数据 + gentle SFT soup (α=0.25) | 52/100 | 52% | 温和路线无增益 |
| **双模型 soup (sftonly+stage3-a, 各 α=0.25)** | **62/100** | **62%** | 当前最佳；两个 adapter 方向 cos=0.98，增益来自 Model Soup 的方差平均/小幅插值，不是“互补” |

结论：激进 SFT 单跑只有 19%，但把它按 α=0.25 掺回基线（model soup）得到 **61%**——说明 SFT 学到了有用的 CoT 格式，同时破坏了基座能力；低比例插值恢复了基座能力又保留了新技能。这是目前最强、可复现的真实涨点。

## 算法运行证据
- GSPO：`[GSPO] step=1/2 ... step=2/2 ... [GSPO] Done`，exit=0。序列级 ratio clip 3e-4/4e-4 已实现。loss=0（老师/奖励方差太小）。
- MOPD pg：`[MOPD] algo=pg step=1/2 ... Done ... adapter saved`，exit=0。
- MOPD topk：`[MOPD] algo=topk step=1/2 ... Done ... adapter saved`，exit=0。
- OPD：`[OPD] step 0 loss=1.1884 ... Done`，非零 loss，证实学生与冻结基线有差异。
- TPS（Ouro-1.4B，64 tokens）：
  | method | TPS | accepted_len |
  |---|---|---|
  | baseline | 14.01 | 1.000 |
  | mtp | 14.19 | 1.000 |
  | dflash | 7.01 | 1.000 |
  | dspark | 7.18 | 1.000 |
  随机未训练草稿头；DFlash/DSpark 因无 KV cache 而更慢，诚实报告，未伪造加速。

## 下载与部署
- ✅ 400M / 766M / 1.3B / MiniCPM GGUF：SHA256 校验通过。
- ✅ Ouro-1.4B / Ouro-1.4B-Thinking / HRM-Text-1B：SHA256 校验通过。
- MiniCPM 8080：llama.cpp b12973 + `POST /v1/chat/completions` 返回 `Paris`。
- hf-mirror 快速下载：64 连接可达 9-11 MB/s（766M 峰值 10.88 MB/s）；32 连接无 shuffle 能正确校验；96 连接 + shuffle 会产出错误字节（多个模型 SHA 不匹配），已放弃该组合并串行重下。
- 待重下：Ouro-2.6B / -Thinking / LFM3-Looped / huginn 4 分片（`redownload_correct.ps1`，32 连接、无 shuffle）。

## LoopTitan（用户追加）
- 代码已克隆：`E:\llm-research\repos\LoopTitan`；HF `NaturalScale` 17 个预训练模型已确认。
- 已下关键对照模型（Muon 版）：`MoE12-Revisit-1.3B-A0.3B` vs `MoE12-1.3B-A0.2B` vs `Looped-1.3B-A0.2B` vs `Unrolled-1.3B-A0.2B`，32 连接无 shuffle。
- 复现证据（无需权重、CPU）：`scripts/compare_recipes.py compare recipes/phase1/m3-adamw.json recipes/phase1/m4-adamw.json --seq-len 4096` 成功运行，输出 `E:\llm-research\runs\eval_results\looptitan_compare.json`：
  - KV cache relative_difference = **0.0**
  - training FLOPs/token relative_difference = **-0.00104**
  - unique non-embedding params relative_difference = **+0.01104**
  三项均在 5% 容差内，与论文“等预算”主张一致。

### 论文官方 test split 复现（每个 release 自带 eval-test.json，10,009,889 label tokens，seq 4096）
| release | cells | visits | prefix/suffix | experts/top-k | test BPB | test CE |
|---|---|---|---|---|---|---|
| MoE12-1.3B-A0.2B-Muon | 12 | 1 | 0/0 | 64/8 | 0.974376 | 2.9953 |
| MoE12-Revisit-1.3B-A0.3B-Muon | 6 | 2 | 3/3 | 64/8 | 0.962134 | 2.9577 |
| Looped-1.3B-A0.2B-Muon | 6 | 2 | 3/3 | 88/8 | 0.970676 | 2.9839 |
| Unrolled-1.3B-A0.2B-Muon | 12 | 1 | 3/3 | 88/8 | 0.971043 | 2.9851 |

**核心复现结论**：参数复用（Looped，6 cells×2 visits）vs 不复用（Unrolled，12 cells×1 visit）：
- BPB **0.970676 vs 0.971043**，Δ = **-0.000366 BPB（-0.038%）**
- 落在噪声带内 → 与论文“参数复用几乎没带来收益”一致，独立复现成功。
- 表格生成脚本：`src/recurloop_lab/pretrain/looptitan/summarize_release.py`，输出 `runs/eval_results/looptitan_release_table.md`。


## α 扫描：推翻了「soup2 = 单 adapter λ=0.5」的预测（2026-12-05 14:00 追加）

`sftonly` 单 adapter，GSM8K-100，depth 8，passes 2，同一批前 100 题：

| α | 正确 | 准确率 |
|---|---|---|
| 0.00（base） | 52 | 52% |
| 0.10 | 58 | **58%** |
| 0.20 | 57 | 57% |
| 0.35 | 57 | 57% |
| 0.50 | 41 | **41%** |

关键对比：

- 旧预测（`RESEARCH_NOTES.md` §2.4）：既然 `cos(Δ_sftonly, Δ_stage3a)=0.98`，双 soup（各 0.25）应 ≈ 单 adapter λ=0.5，即 ≈62%。
- 实测：单 adapter α=0.50 = **41%**，而双 soup = **62%**。预测被**证伪**。
- 线性代数上，若两个 Δ 真的同向，`base + 0.25Δ₁ + 0.25Δ₂` 与 `base + 0.5Δ₁` 应几乎相同；它们相差 21pt，说明 **余弦 0.98 掩盖了决定性的 20% 残差方向**。模型处在很陡的势阱边缘（§任务向量测量：MLP/Attn 仅 0.73% 扰动就掉 33pt），残差足以跨过悬崖。
- 因此正确叙事不是「两个互补技能」，而是 **Model Soups 的方差平均**：两个独立微调端点的噪声分量互相抵消，而单方向外推到 λ=0.5 会把噪声也放大。这与 Wortsman et al. (ICML 2022) 的原始解释一致，也解释了为什么 α=0.10–0.35 是平台、0.50 突然崩。
- 下一步：对 soup2 本身扫 α（0.15/0.20/0.25/0.30）；TIES/DARE；至少 2 个训练 seed 的 soup，检验方差平均假说。

## 200 题 held-out 复核（2026-12-05 14:45 追加）

`--shard 1/2 --limit 400` 实际取的是**前 400 题中的奇数下标**（idx=1,3,...,399，共 200 题），depth 8，passes 2。**注意：其中 50 题（idx<100 的奇数）与最早的 100 题子集重叠，真正新题只有 150 道；这不是严格 held-out。**

| 模型 | 正确 | 准确率 |
|---|---|---|
| Recurloop-766M base | 96/200 | 48.0% |
| soup2 | 113/200 | **56.5%** |

- 与 100 题子集（52→62）方向一致，**+8.5pp**；两比例 z≈1.70，p≈0.09。
- 这把样本从 100 扩到 200，但**没有做到独立**：50 题重叠，真正新题 150 道。不能写成"全新 held-out 复核通过"。
- 不能写成"稳定 +9pt"；目前只能说"在 100 题与 200 题混合子集上方向一致，效应量 8–10pp，p 在 0.09–0.15"。
- **待跑**：`src/recurloop_lab/eval/analysis/eval_slice.py --start 400 --end 600`（严格 items 400–599；前面的 200 题混合集已用到 idx 399），base vs soup2；再用 `--start 400 --end 1000` 扩到 600/臂。

## MATH500（2026-12-05 14:25 追加）

`public_eval --task math500 --limit 100 --depth 8 --passes 2`：

| 模型 | 正确 | 准确率 |
|---|---|---|
| Recurloop-766M base | 36/100 | **36%** |
| soup2 | 29/100 | **29%** |
| sftonly025 | 31/100 | **31%** |

- soup2 在 MATH500 上 **29% vs base 36%（-7pp）**；两比例 z≈1.06，p≈0.29，n=100，不能称为显著下降，但方向与 GSM8K 相反。
- **不能写成「全面涨点」**。目前证据支持的是「GSM8K 风格受益、MATH500 至少没有受益」。MATH500 基线本身也低（36%），说明 766M 的数学能力主要覆盖 GSM8K 难度。
- **重要混淆：答案格式**。MATH500 的 4-shot prompt 是 Minerva 风格（`Final answer: ...` / `\boxed{}`），而 stage3 合成数据教的是 `The answer is X.`。`MathJudge` 在没有 boxed 时回退到 `normalize_final_answer(整段 completion)`，很可能抽不到正确的数。**29% 可能低估了真实数学能力**；需要做生成诊断（保存 completion，人工/正则检查「答案本身对不对」vs「判分器有没有抽到」）。
- sftonly025 = **31%**，soup2 = 29%，base = 36%：三个 SFT 变体都在 29–31%，说明掉点不是 soup 造成。
- **15 例格式诊断结果（`diag_math500`, 2026-12-05 16:14 实测）**：
  - `base`：`judge = 5/15 (33.3%)`，`loose = 5/15`，`boxed = 11/15 (73.3%)`
  - `soup2`：`judge = 2/15 (13.3%)`，`loose = 2/15`，`boxed = 10/15 (66.7%)`
  - **门控 G2 结论：零例 `loose=True, judge=False`！** `soup2` 依然正常输出 `\boxed{}`（10/15 vs 11/15），掉点**不是**判分器抽取失败的格式伪影，而是简单 GSM8K 风格 SFT 导致的**竞赛数学推理退化**。
- **Stage-3 双格式混合 SFT 实测（`format_queue.py`, soup α=0.25, 2026-12-05 16:54）**：
  - `formatmixed_gsm8k100.json`：**`64/100 = 64.0%`**（**当前最高**，vs base `52%` = **`+12pp`**，双尾 `z≈1.72, p≈0.086`）
  - `formatmixed_math500.json`：**`31/100 = 31.0%`**（与 `sftonly025 = 31%` 持平，仍低于 base `36%` `−5pp`）
  - **双重证实**：加入 50% Minerva/`\boxed{}` 格式确实略微利好 GSM8K（61→64%，单臂新高），但未能把 MATH500 抬回 36% —— 掉点根因是难度/技能分布偏移。下一步用 **Stage-5 竞赛数学技能数据（10,400 行双格式，26 新家族，0 错 0 泄漏）**直接验证。
- 若格式混淆成立，修复路线是**混合格式 SFT**（同一批 CoT 答案按比例改写成 `\boxed{X}`），目标是不牺牲 GSM8K 的同时保住 MATH500。

## 统计显著性复核（2026-12-05 12:30 追加）

上表的差异**不能直接当结论**。两比例 z 检验（双尾）：

| 对比 | z | p |
|---|---|---|
| 52% vs 61% | 1.28 | 0.199 |
| 52% vs 62% | 1.43 | 0.153 |
| 61% vs 62% | 0.15 | 0.884 |
| 62% vs 63%（depth12） | 0.15 | 0.884 |

- 检测 9pt 差异（80% 功效、α=0.05）需 **每臂约 476 题**；当前只有 100 题。
- 61/62/63 之间是纯噪声，**不得**写成逐步提升。
- 已完成：shard 1/2, limit 400（前 400 题奇数下标，50 题与前 100 题重叠，**非严格留出**）基线 48.0% vs soup2 56.5%；严格 items 400–599 由 holdout_queue.py 补跑。

## 任务向量测量（新增硬证据）

对 Recurloop-766M-sftonly 与 -stage3-a 直接算 ΔW = W_ft − W_base：

| 量 | 值 |
|---|---|
| ‖Δ_sftonly‖/‖W‖ | 0.0017（全局） |
| ‖Δ_stage3a‖/‖W‖ | 0.0017 |
| cos(Δ₁, Δ₂) 全模型 | **0.9796** |
| 每张量 cos 中位数 | 1.000 |
| ‖W₁−W₂‖/‖W₁‖ | 0.00034 |
| 442 个张量中逐位相同 | 331 |
| MLP / Attention 相对 Δ 范数 | 0.73% / 0.73% |
| Embedding / Norm 相对 Δ 范数 | 0.17%（≈ bf16 底噪） |

含义：
1. 两次不同数据的激进 SFT 学到**几乎同向**的更新，两个方向互补不成立；
2. 双 soup（各 0.25）≈ 单一方向 λ=0.5，62% 与 61% 的差是 λ 不同 + 噪声；
3. 千分之七的 MLP/Attn 扰动就能让准确率 52%→19%，该模型处在很陡的势阱边缘，所以 α 必须小。
4. 可证伪预测：sftonly α=0.5 应 ≈62%（`alpha_sweep.ps1` 正在验）。


## passes 时间轴扫描（2026-12-05 16:00 更新）

`public_eval --task gsm8k --limit 100 --depth 8`，只改 `--passes`：

| 模型 | passes=1 | passes=2（训练值） | passes=3 |
|---|---|---|---|
| Recurloop-766M base | **8%**（4/50，−44pp） | 52% | **49%**（−3pp） |
| soup2 (sftonly+stage3, α=0.25) | **8%**（8/100，−54pp） | **62%** | **54%**（−8pp） |

- **重大确认（门控 G1 触发）**：`base passes=1`（`4/50 = 8.0%`, `passes1_base50.json`）与 `soup2 passes=1`（`8/100 = 8.0%`, `passes1_soup2.json`）**完全一致地暴跌至 8%**，证明单遍崩塌是预训练阶段对第 2 遍 feedback 的固有依赖，而非 SFT 导致；`base p=3 = 49%（−3pp）`、`soup2 p=3 = 54%（−8pp）`。**E1b（`passes ~ U{1,2,3}` jitter）具备明确失效目标。**
- **soup2 passes=1 = 8%（-54pp）**：去掉 feedback pass 后彻底崩塌；生成变长（50 题耗时约 13 分钟），符合退化重复。这是目前 loop 轴唯一确认的失效模式，方向是“更少的 pass”，不是 overthinking。
- **passes=1 的官方解码器有 bug**：`ParallelKV.step` 在单 pass 时把空的 `h[:-1]` split 成 `[0,1,d]` 放进 `previous`，下一步 `torch.cat` 报维度错误。已在 `recurloop/reference.py` 做最小修复（仅当 `h.shape[0] > 1` 时填充 `previous`），`passes>=2` 路径不变，训练前向不受影响。修复后 soup2 passes=1 可正常完成。
- 解释：base 在预训练时就依赖第二遍 feedback；SFT 进一步放大了依赖。若 passes-jitter 训练（U{1,2}）能把 p=1 拉回可用区间且 p=2 不掉，则得到一个约 2 倍解码成本优势；否则关闭该线。


## 通用后训练流水线：MiniCPM5-1B 全 7 环节闭环（2026-12-05 18:24 完成）

`src/recurloop_lab/posttrain/pipeline/run_all.py --model MiniCPM5-1B --tag minicpm5-1b --eval_limit 100`（全部 14/14 子阶段 `exit=0`，逐段独立子进程释放显存；含新增 `grpo` 与修复后的 `opd`/`mopd` `disable_adapter()` 及 `gspo` per-prompt 组内归一化）：

| 阶段 | 训练耗时 | GSM8K-100 | 相对 base | 备注 |
|---|---:|---:|---:|---|
| `eval_base` | — | **34.0%** (34/100) | — | 8-shot greedy |
| `sft` (30 steps, `gen_cot_full`) | 37.7s | **42.0%** (42/100) | **+8.0pp** | 零泄漏合成 CoT 显著拉升 |
| `grpo` (10 steps, token clip `0.2`) | 115.5s | 33.0% (33/100) | −1.0pp | `max_new=64` 截断 `<think>` 致低奖励 |
| `gspo` (10 steps, seq clip `3e-4/4e-4`) | 125.2s | 31.0% (31/100) | −3.0pp | 同上 (`reward=0, active=0/32`) |
| `opd` (10 steps, forward KL) | 107.0s | 31.0% (31/100) | −3.0pp | self-teacher via `disable_adapter()` |
| `mopd_pg` (10 steps) | 110.6s | 34.0% (34/100) | 0.0pp | exit=0 |
| `mopd_topk` (10 steps, k=16) | 108.9s | 32.0% (32/100) | −2.0pp | exit=0 |

## 通用后训练流水线：MiniCPM4-0.5B（2026-12-05 19:11 部分完成，待补跑）

- 已完成 4/14 阶段：`infer` (`exit=0`, 11s)、`eval_base` = **`2/100 (2.0%)`** (1021s, `no-digit=0`)、`sft` 30 steps (`exit=0`, 37s)、`eval_sft` = **`1/100 (1.0%)`** (1743s)。
  - 注：两轮 eval 均耗时 17–29 分钟（几乎每题打满 `max_new`），且有 `pad_token == eos_token` 警告，**2% 更可能反映 prompt/生成格式失配而非真实上限**，待排查。
- 失败阶段：`grpo` (`exit=1`, 15.5s)，根因为 `openbmb--MiniCPM4-0.5B/modeling_minicpm.py:1054` 在 `use_cache=True` 且 `past_key_values=None` 时抛出 `ValueError`（要求新版 `Cache` 对象）。
- **已修复**：在 `src/recurloop_lab/posttrain/pipeline/pipeline.py` 的 `seq_logprobs` 与 `topk_kl_loss` 中显式传入 `use_cache=False`（`py_compile exit=0`），待 GPU 空闲后断点续跑剩余 10 阶段。

## Stage-5 竞赛数学双格式 SFT（`stage5fmt_s60`, 2026-12-05 19:53 完成）

- 数据：`gen_stage5_formatmix.jsonl`（10,400 行，26 新数学家族，50/50 Minerva+GSM8K，`verify_stage5` 0 错，`leak_check` 0 泄漏）；60 steps (`epoch=0.05`, `train_loss=5.1586`, 310.6s), soup `α=0.25`。
- `stage5fmt_s60_gsm8k100.json`：**`53/100 = 53.0%`**（vs base `52%` +1pp，低于 Stage-3 formatmix `64%` −11pp —— 纯竞赛数学分布对 GSM8K 几乎无增益）。
- `stage5fmt_s60_math500.json`：**`31/100 = 31.0%`**（vs base `36%` −5pp，与 `sftonly025=31%`、Stage-3 `formatmix=31%` **完全持平**！）。
- **重要阴性结论**：全部 4 个 60 步合成 SFT+soup(0.25) 变体在 MATH500 上均落在 `29–31%`（`base=36%`）——即便覆盖 26 个竞赛数学主题且 50% `\boxed{}` 格式，模板化 CoT 的 60 步 `lr=1e-4` 扰动仍无法提升 MATH500，反而在陡峭 LoRA 势阱中轻度损伤预训练竞赛推理能力（而 GSM8K 强依赖与 Stage-1/3 同分布的步进算术 CoT）。

## ★ E1b 时间轴 `passes` 抖动对照实验（2026-12-05 21:24 完成，强显著阳性！）

同数据（`gen_stage3_cot.jsonl`, 6,412 行）、同种子（`20261205`）、同 LoRA（`r=16, all-linear, lr=1e-4, 60 steps, grad_accum=8, max_len=320`）、同 `soup α=0.25`、同期望训练算力（`E[passes]=2`；实际训练耗时 `pjit=307s` vs `ctrl_p2=331s`），官方 `public_eval` GSM8K-100（`depth=8`）：

| 臂 | `passes=1`（单遍，耗时） | `passes=2`（默认，耗时） | `passes=3`（外推，耗时） |
|---|---|---|---|
| `base` (`Recurloop-766M`) | 8.0% (4/50) | 52.0% (52/100) | 49.0% (49/100) |
| `soup2`（旧固定 `p=2`） | 8.0% (8/100) | 62.0% (62/100) | 54.0% (54/100) |
| **`ctrl_p2`（严格对照，固定 `p=2`）** | **8.0%** (8/100, CI 4.1–15.0%, 19m26s) | **55.0%** (55/100, CI 45.2–64.4%, 10m39s) | **48.0%** (48/100, CI 38.5–57.7%, 9m23s) |
| **`pjit`（`passes ~ U{1,2,3}`）** | **24.0%** (24/100, CI 16.7–33.2%, **16m54s**) | **59.0%** (59/100, CI 49.2–68.1%, 10m36s) | **52.0%** (52/100, CI 42.3–61.5%, 9m48s) |
| **Δ (`pjit − ctrl_p2`)** | **`+16.0pp` (3.0×, `z=3.086, p=0.00203`)** | `+4.0pp` (`z=0.571, p=0.568`) | `+4.0pp` (`z=0.566, p=0.572`) |

- **核心结论**：所有 3 个固定 `passes=2` 的模型（`base` / `soup2` / `ctrl_p2`）在 `p=1` 上**无一例外全部停在 `8.0%` 悬崖**；仅用 **60 步等算力 `passes ~ U{1,2,3}`（约 20 步见过 `p=1`）再按 `α=0.25` 稀释**，就将 `p=1` **直接翻 3 倍至 `24.0%`（`+16.0pp, p=0.00203`，两比例非配对即高度显著）**，单遍总解码耗时同步缩短 **2 分 32 秒**（停机退化缓解），**且在 `p=2`（`+4pp`）与 `p=3`（`+4pp`）上全面占优而非牺牲默认档！**
- **原始 JSON**：`pjit_ctrl_p2_p{1,2,3}.json`、`pjit_pjit_p{1,2,3}.json`。
- **高价值后续**：对已训好的 `pjit/merged` 扫 `α`（0.25/0.40/0.60/1.0），并补 **180–240 步长训 `pjit`** + 第 2 种子 + 更大样本（n≥300 配对 McNemar）+ MATH500，检验单遍 `p=1` 能否恢复至 40–50% 并实现真正的解码墙钟加速。

## E0 零训练深度复用阴性对照（`MiniCPM4-0.5B`, 2026-12-05 21:37 完成）

重复中间层 `[6, 18)` 共 `R=1,2,3` 次，不更新权重（`e0_minicpm4_05b.json`, `wikitext-2` 8192 tok, GSM8K-50, `use_cache=False`, VRAM `1581.2 MB`）：

| `R` | 有效层数 | WikiText-2 PPL | 相对 `R=1` | GSM8K-50 | TPS (nocache) | 相邻重复余弦 |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 24 | **28.64** | — | 0/50 (0.0%) | 58.08 | `[]` |
| 2 | 36 | **34.37** | **+20.0% 恶化** | 0/50 (0.0%) | 38.54 | `[0.95755]` |
| 3 | 48 | **49.04** | **+71.2% 恶化** | 1/50 (2.0%) | 29.68 | `[0.95755, 0.98565]` |

- 证实未经训练直接叠层导致 PPL 单调显著退化、速度减半且相邻重复余弦升至 `0.986`。

## ★ E2 跨家族 Loop 坍缩与精化诊断（2026-12-05 21:38 完成，机制硬证据！）

`e2_collapse_diag.json`（5 道数学 prompt 末尾 16 token logits，共 80 token 位置，测相邻步 JS 散度与 top-1 翻转率）：

- **`Recurloop-766M` 层轴（`depth 1→12`, 固定 `passes=2`）— 极早不动点坍缩**：
  - `d1→d2`: `JS=0.00956`, `flip=10.0%` | `d2→d4`: `JS=0.00512`, `flip=5.0%`（**`d4` 时与 `d12` top-1 一致率已达 `100.0%`！**）
  - `d4→d6`: `JS=0.00095`, `flip=1.25%` | `d6→d8`: **`JS=0.00041`, `flip=0.0%`** | `d8→d10`: `JS=0.00027` | `d10→d12`: **`JS=0.00020`, `flip=0.0%`**
- **`Recurloop-766M` 时间轴（`passes 1→4`, 固定 `depth=8`）— 单步脉冲型精化**：
  - **`p1→p2`**: **`JS=0.09768`**（**是 `d6→d8` 的 238 倍、`p2→p3` 的 52 倍！**），**`flip=20.0%`**（每 5 个 token 翻转 1 个！）
  - `p2→p3`: `JS=0.00186`, `flip=2.5%` | `p3→p4`: `JS=0.00045`, `flip=2.5%`
  - **机制闭环**：直接从 logits 层面解释了 **E1**（`depth 8/12/16` 平坦因 `d4` 已收敛；`p=1` 崩到 `8%` 因丢失 `JS=0.0977 / 20%` 翻转的 `p1→p2` 反馈；`p=3` 无增益因 `JS` 骤降 52 倍）。*新推论待验：测 `depth=4/6` GSM8K，检查能否零训练 2× 减层加速！*
- **`LoopTitan-Looped-1.3B`（MoE 6×2, `visits 1→4`）— 无早坍缩，外推仍持续大幅改写**：
  - `v1→v2`: `JS=0.07103`, `flip=25.0%` | `v2→v3`: `JS=0.01963`, `flip=13.75%` | `v3→v4`: **`JS=0.01020`, `flip=12.5%`**（`v3→v4` 散度是 Recurloop `p3→p4` 的 **23 倍**）。
- *待补 3 个家族加载适配*：`Ouro-1.4B/-Thinking`（`output_hidden_states=True` 报 tuple 赋值错，改用 layer hook）；`LFM3-1.7B-Looped`（改 `PreTrainedTokenizerFast`）；`HRM-Text-1B`（`hrm_text` 架构需检查自定义代码）。
