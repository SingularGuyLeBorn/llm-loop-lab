# 研究笔记：Recurloop 小模型真实涨点 & LoopTitan 复现

最后更新：2026-12-05 12:30
项目根：`E:\llm-research`
配套文件：`RESULTS.md`（原始结果表）、`CONTEXT.md`（给下一次会话的交接）、`GOALS.md`（目标清单）

---

## 0. 一页结论

| # | 结论 | 证据强度 | 是否原创 |
|---|---|---|---|
| 1 | **LoRA 微调后与基座做权重插值（α=0.25）是唯一可复现的涨点路径**：GSM8K-100 52% → 61–62% | 中（n=100，p≈0.15–0.20，未达显著） | 否，是 Model Soup / WiSE-FT / Task Arithmetic 在小模型上的复现 |
| 2 | 激进 SFT 单跑会崩（52%→19%），插值把它救回并超过基座 | 强（19% 与 61% 差 42pt） | 否，对应 catastrophic forgetting + task-vector scaling |
| 3 | **两次不同数据的激进 SFT 任务向量余弦 0.98，但 20% 的残差方向决定成败**：双 soup=62%，单 adapter λ=0.5 只有 41% | 强（直接测量 + α 扫描） | 是；机制从"互补技能"修正为"Model Soups 方差平均" |
| 4 | **推理期 loop 深度 8/12/16 对准确率没有影响**：62/63/62% | 中（差异全在噪声内，p≈0.88） | 是；与 LoopTitan 的 BPB 零收益互相印证 |
| 5 | LoopTitan 发布权重上 Looped vs Unrolled 的 test BPB 差 **−0.038%**（噪声级） | 强（官方 test split，1000 万 token） | 复现，与 2026 年"稠密 looped 不长点"的结论一致 |
| 6 | 未训练草稿头的 MTP/DFlash/DSpark **没有加速**（accept_len=1.0） | 强 | 负结果，符合投机解码理论 |
| 7 | GSPO/MOPD 的 loss=0 不是算法失败，是 group 内奖励无方差 | 中（需查 group size 与通过率） | 否，GRPO 优势归一化的直接后果 |

**一句话**：目前唯一"真"的涨点是插值，而插值的机制在文献里早有定论；我们真正的贡献是**把它在 looped 766M 上量化了**，并测出两个反直觉事实（任务向量同向 0.98、loop 深度无效）。

---

## 1. 结果与统计显著性（必须先看这一节）

### 1.1 GSM8K 官方 public_eval，limit=100，depth=8，passes=2

| 配置 | 正确 | 准确率 | Wilson 95% CI |
|---|---|---|---|
| Recurloop-766M 基线 | 52/100 | 52% | [42.3%, 61.5%] |
| SFT-only（r16, 60 步, lr1e-4） | 19/100 | 19% | — |
| gentle SFT（r8, 15 步, lr2e-5） | 53/100 | 53% | — |
| 外部老师 OPD（1.3B→766M） | 51/100 | 51% | — |
| soup(synth, α=0.25) | 57/100 | 57% | [47.2%, 66.3%] |
| soup(synth, α=0.5) | 57/100 | 57% | — |
| soup(sftonly, α=0.25) | 61/100 | 61% | [51.2%, 70.0%] |
| soup(stage3-a, α=0.25) | 61/100 | 61% | [51.2%, 70.0%] |
| soup(stage3-b, α=0.25) | 52/100 | 52% | — |
| soup2（sftonly + stage3-a，各 α=0.25） | 62/100 | 62% | [52.2%, 70.9%] |
| soup2, depth=12 | 63/100 | 63% | [53.2%, 71.8%] |
| soup2, depth=16 | 62/100 | 62% | [52.2%, 70.9%] |

### 1.2 显著性检验（两比例 z 检验，双尾）

| 对比 | z | p |
|---|---|---|
| 52% vs 61% | 1.28 | **0.199** |
| 52% vs 62% | 1.43 | **0.153** |
| 61% vs 62% | 0.15 | 0.884 |
| 62% vs 63%（depth 12） | 0.15 | 0.884 |

**结论：+9pt 在 n=100 上不显著。** 61/62/63 之间的差别完全是噪声，任何"两个方向互补 +1pt"的说法都不成立。

### 1.3 需要多大样本

按 80% 功效、α=0.05 双尾、基线 56.5% 附近，检测 9pt 差异需要 **每臂 ≈ 476 题**。

GSM8K test 有 1319 题，`public_eval --limit/--shard` 足够取到 600/臂。
→ **正在跑**：`shard 1/2, limit 400`（第 200–399 题，全新留出）+ 后续扩到 600/臂。

---

## 2. 结论 A：插值为什么有效（有理论，不是玄学）

### 2.1 我们实际在做什么

LoRA 合并后得到 `ΔW_i = (α_lora/r) B_i A_i`，然后

```
θ(λ) = θ₀ + λ · Σ_i ΔW_i        （我们对 sftonly 用 λ=0.25）
```

这正是 **Task Arithmetic 的缩放系数 λ**（Ilharco et al., ICLR 2023），也是 **WiSE-FT 的 α 插值**（Wortsman et al., CVPR 2022）：

```
θ(α) = (1-α)·θ_pretrained + α·θ_finetuned = θ₀ + α·ΔW
```

我们的 soup2 是它的两项版本（各 0.25 = 合计 0.5），等价于 Model Soup（Wortsman et al., ICML 2022）里"多个微调模型的权重平均"。

### 2.2 文献链条

| 文献 | 结论 | 对我们的意义 |
|---|---|---|
| Wortsman et al., **Model Soups**, ICML 2022 | 平均多个不同超参微调的权重，常比最好的单个微调更准、更鲁棒，推理成本不变 | 直接支持"多 adapter 平均" |
| Wortsman et al., **Robust Fine-Tuning (WiSE-FT)**, CVPR 2022 | 基座与微调权重按 α 插值，ID 与 OOD 可同时提升（表 2：+0.6~+3.3pt） | α 是连续可调的取舍旋钮 |
| Ilharco et al., **Task Arithmetic**, ICLR 2023 | 任务向量 τ=θ_ft−θ₀ 可加、可减、可按 λ 缩放 | 我们的 α=0.25 就是 λ 缩放 |
| Frankle et al., **Linear Mode Connectivity**, ICML 2020；Neyshabur et al., NeurIPS 2020 | 同一预训练初始化出发的微调位于同一线性连通盆地，插值不跨 loss barrier | 解释为什么插值不会"插坏" |
| Ramé et al., **Model Ratatouille**, ICML 2023 | 复用多个微调模型做平均可提升 OOD | 多 soup 的理论先例 |
| Yadav et al., **TIES-Merging**, NeurIPS 2023 | 合并的主要干扰来自符号冲突，需 trim + elect sign | 预测：naive 平均不如 TIES/DARE |
| Yu et al., **DARE**, ICML 2024 | 大部分 delta 冗余，可剪枝后放大 | 预测：DARE 能进一步提纯 |
| Biderman et al., **LoRA Learns Less and Forgets Less**, TMLR 2024 | LoRA 比全参微调更少遗忘，且低秩本身即正则 | 解释为何我们 r=8/16 仍能靠插值恢复 |
| Prabhakar et al., **LoRA Soups**, COLING 2025 | 加权平均/拼接 LoRA 可组合技能，优于数据混合 | 我们是它的 λ 缩放特例 |

### 2.3 一个必须承认的事实：我们的 SFT 是"破坏性"的

`||ΔW||/||W||` 实测只有 **0.17%**（全局），但准确率从 52% 掉到 19%。分层看：

| 分组 | 相对 delta 范数 |
|---|---|
| MLP（180 个张量） | 0.73% |
| Attention（72 个张量） | 0.73% |
| Embedding / Norm | 0.17%（≈ bf16 舍入底噪） |
| 全模型 | 0.17% |

也就是说：**千分之七的 MLP/Attn 扰动就能让这个 766M 模型掉 33 个点**。它处在一个很陡的势阱边缘。这解释了：
- 为什么温和 SFT（r=8, 15 步）几乎不动（53%，+1pt）；
- 为什么 α 必须小（0.25）；
- 为什么 α=0.5 在 synth 上不再涨（57% 平台）。

### 2.4 关键测量：两个"不同"的任务向量其实是同一个

这是本次最有信息量的新结果。对 sftonly 与 stage3-a 两个合并模型直接算任务向量：

```
cos(Δ_sftonly, Δ_stage3a) = 0.9796        （全模型拼接）
每个张量的中位 cos        = 1.000
||Δ₁||/||W|| = 0.0017,  ||Δ₂||/||W|| = 0.0017
||W₁−W₂||/||W₁|| = 0.00034
442 个张量中 331 个逐位完全相同
```

**解读：**
1. 两次用**完全不同的合成数据**（14,160 条 vs 6,412 条）、不同 rank 的激进 SFT，学到的是**几乎同向的更新**。LoRA 在低 lr/少步数下主要抓住的是"显式 CoT 输出格式"这一共同方向，而不是两套互补的数学技能。
2. 当时的推断是：soup2（各 0.25）≈ 单一方向上的 **λ=0.5**，62% 只是 λ 不同，不是互补。
3. **该预测已被实测证伪（2026-12-05 14:00）**：sftonly 单 adapter α=0.10/0.20/0.35/0.50 = **58/57/57/41%**，而双 soup = 62%。若 Δ₂≈Δ₁，两者应几乎相同；实际差 21pt。说明余弦 0.98 掩盖了决定性的 20% 残差方向。模型处在很陡的势阱边缘（MLP/Attn 仅 0.73% 扰动就掉 33pt），残差足以跨过悬崖。
4. **修正后的机制**：不是「两个互补技能」，而是 **Model Soups 的方差平均**——两个独立微调端点的噪声分量互相抵消；单方向外推到 λ=0.5 会把噪声放大并越过悬崖。这与 Wortsman et al. (ICML 2022) 的原始解释一致，也解释了 α=0.10–0.35 的平台与 0.50 的突然崩塌。
5. **下一步**：soup2 自身扫 α；TIES/DARE；至少 2 个训练 seed 的 soup，直接检验方差平均假说。

这条测量把"讲故事"换成了"可证伪的数值"，也直接给出下一步：**要互补，必须让两个 adapter 的训练目标不同（例如一个学算术、一个学代码/格式），而不是换数据分布**。

---

## 3. 结论 B：loop 有三条轴，我们只测了其中一条

> 本节在 2026-12-05 12:40 按 `docs/LOOPED_SURVEY_2026.md` 重写。旧版本只引了 2018–2024 的工作，漏掉了 2025–2026 的时间轴 loop、动态深度、轨迹奖励等主线，结论方向对但归因不完整。

### 3.1 Recurloop 到底是什么结构

`models/Recurloop-766M/config.json`：

```json
{ "stage_depth": 6, "hidden_size": 1792, "core_iterations": 8, "passes": 2 }
```

评测入口 `public_eval --depth 8 --passes 2`，且 `decode_feedback = (passes > 1)`。所以它是：

- **layer loop**：6 层核心块重复 `core_iterations` 次（有效深度 ≈ 6×8）；
- **time loop**：整个前向做 `passes` 遍，第二遍起把顶层隐状态反馈回底部（与 Huginn / FBT 同类机制）；
- 合起来属于**组合型 loop**，不是单纯的"层共享"。

我们之前的 `--depth 12/16` 只动了 **layer 轴**，**time 轴（passes）一次都没扫过**。

### 3.2 已测：layer 轴的外推没有收益

| depth（core iterations） | 8（训练值） | 12 | 16 |
|---|---|---|---|
| soup2 GSM8K-100 | 62% | 63% | 62% |

差异全在噪声内。这不是"loop 无用"，而是**训练分布外推**：

- **Parcae**（2026）：收益随圈数饱和，且**训练时采样深度**才可外推；
- **FBT / Full-bandwidth Transformer**（2026）：只训练两遍的模型，在更深 pass 上会发散；
- **Saunshi et al.**（ICLR 2025）：12⊗2 在数学上赢 24⊗1，但 **PPL 更差**——loop 的收益是任务相关的；
- **Think-at-Hard**（ICML 2026）：AlwaysThink（所有 token 都两遍）从 47.5 掉到 39.9，存在 **latent overthinking**；
- 更早的固定点视角（Fan et al., ICLR 2024；Universal Transformer, ICLR 2019）只解释了"为什么会收敛/漂移"，不足以单独下结论。

### 3.3 未测：time 轴、KV 轴、训练目标轴

| 轴 | 我们的状态 | 文献 |
|---|---|---|
| time loop（passes 1/2/3） | 🟡 base p=3 = 49%（p=2 52%，-3pp）；soup2 p=1/3 在跑 | Coconut 2024、FBT 2026 |
| layer loop（core_iterations） | ✅ 8/12/16 | Saunshi 2025、MoR 2025 |
| 跨圈 KV 共享 | ❌ 未做 | YOCO 2024、CLA 2024、BeNice! 2026 |
| 动态/选择性深度 | ❌ 未做 | MoR 2025、TaH 2026 |
| 随机深度训练 | ❌ 未做 | Parcae 2026、Geiping 2025 |
| 逐圈轨迹奖励 | ❌ 未做（只有 terminal GSPO） | RLTT, ICML 2026 |

### 3.4 修正后的结论

**推理时加深 loop 不会自动涨点；要让 loop 变成有效计算，必须改训练侧（随机深度 / 逐圈监督 / 选择性第二遍）。** 下一步先做零成本的 time 轴 passes 扫描，再做随机深度 SFT。

这也解释了 LoopTitan 的零收益（见 §4）。

### 3.5 随机深度/随机位置验证：先检查失效模式是否存在（2026-12-05）

Zhou et al. (arXiv:2610.19768) 的核心不是"涨点"，而是**保留**：final-only 监督在训练圈数之外会崩，随机位置监督 / 随机圈数能保住已经算出的答案。迁移到 Recurloop 之前，必须先确认我们的模型真的存在这个失效模式。

**层轴（depth）没有失效模式。** soup2 在 depth 8/12/16 上分别是 **62/63/62%**（GSM8K-100，passes=2）。训练只见过 depth 8，外推到 16 不掉点。也就是说，"随机深度训练改善深层外推"在这个模型、这个区间没有可修复的目标；直接跑 5-arm 深度矩阵大概率是 null。

**时间轴（passes）已测，结果见 §3.6。** 训练固定 passes=2；p=3 平坦，p=1 对 SFT soup 崩溃。

**已就绪的实现**：`src/recurloop_lab/midtrain/train_randk.py` 支持 `pos_mode=all/final/random`、`kmin/kmax`、`passes_min/passes_max`；`src/recurloop_lab/midtrain/README_loop_objective.md` 记录了 5-arm 矩阵与预先写死的预测。等 passes 结果出来再定最终矩阵，避免先烧 5 小时跑一个没有失效模式的轴。

**统计告诫**：n=100、60 步 SFT，只能排除 ≥8–10pt 的效应；如果所有 arm 都落在噪声带内，正确结论是"该机制在 766M/60 步规模上不可检测"，不是"随机深度无效"。

### 3.6 passes 时间轴扫描：p=1 崩溃，p=3 平坦（2026-12-05 15:45）

官方 `public_eval`（GSM8K-100，depth 8，只改 `--passes`）：

| 模型 | p=1 | p=2（训练值） | p=3 |
|---|---|---|---|
| Recurloop-766M base | 待补（50 题复核） | 52% | 49% |
| soup2 (sftonly+stage3, α=0.25) | **8%** | **62%** | 运行中 |

- **p=3 只 -3pp**：增加 pass 没有 overthinking 失效模式（与 depth 8/12/16 的平坦一致）。
- **p=1 对 soup2 是 -54pp**：去掉 feedback pass 后模型退化（输出明显变长、重复；50 题耗时约 13 分钟，而 p=2 的 100 题约 11 分钟）。base 的 p=1 复核（50 题）在 `diag_math500.ps1` 中跑，用来判断这是 SFT 放大出来的依赖，还是预训练就存在。
- **可修的失效模式在“更少 pass”方向，不在“更多 pass”方向。** 若做 jitter，应是 `passes ~ U{1,2}`，而不是 U{1,2,3}：p=3 已经平坦，把 1/3 训练预算花在它上面只会稀释 p=2 的保留。评估仍同时报 p=1/2/3。
- 这给动态/提前退出提供了正面动机：如果单 pass 能通过 jitter 训练恢复，decode 成本约减半；这属于效率收益，不是 bench 准确率收益，写结论时必须分开。

---

## 4. 结论 C：LoopTitan 复现（官方 test split）

| release | 结构 | test BPB | test CE |
|---|---|---|---|
| Looped-1.3B-A0.2B-Muon | 6 cells × 2 visits（复用） | **0.970676** | — |
| Unrolled-1.3B-A0.2B-Muon | 12 cells × 1 visit（不复用） | **0.971043** | — |

Δ = **−0.000366 BPB（−0.038%）**，1000 万 token 上属于噪声。等预算校验也通过：KV cache 差异 0.0%、FLOPs/token −0.10%、unique 参数 +1.1%（容差 5%）。

**能说与不能说：**
- 能说：在这两个**已发布权重**上，参数复用没有带来 BPB 收益；配方在预算上是等价的。
- 不能说："loop 架构无效"。我们没有从头训练，也没有做 isoFLOP sweep。

**更准确的归因**：这两个 release 都是 MoE（88 专家 / top-8），所以不能用"稠密 looped 不长点"来解释。更贴合的证据是 Bernard 等与 **Saunshi et al.（ICLR 2025）**：looped 12⊗2 相对 24⊗1 在**数学任务**上更好、在**语言建模 PPL** 上更差。LoopTitan 的指标恰好是 **BPB（≈PPL）**，所以零收益是**被预测到的**，而不是意外。这也提醒我们：用 BPB 去评价 loop 架构，等于在它最不占优的轴上下结论。

这条结论与 §3 的自测结果一致：**固定深度、不做训练侧适配时，loop 是省显存的手段，不是涨点的手段**。

---

## 5. 结论 D：投机解码没有加速（负结果，诚实报告）

| 方法 | TPS | accepted_len |
|---|---|---|
| baseline | 14.01 | 1.000 |
| MTP | 14.19 | 1.000 |
| DFlash | 7.01 | 1.000 |
| DSpark | 7.18 | 1.000 |

理论（Leviathan et al., ICML 2023；Chen et al., 2023）：投机解码的期望每步接受 token 数

```
E[tokens/step] = (1 - a^(γ+1)) / (1 - a)      a = 单 token 接受率
speedup ≈ E[tokens/step] / (1 + c)            c = 草稿开销比
```

我们的草稿头是**随机初始化未训练**，a≈0（accept_len 恒为 1），于是 E=1、speedup<1；DFlash/DSpark 还没接 KV cache，额外拖慢一倍。

**要做的事**：按 EAGLE（Li et al., ICML 2024）/ Medusa（Cai et al., ICML 2024）训练草稿头到 a≥0.6，再测。在那之前任何"加速比"都不能写。

---

## 6. 结论 E：GSPO / MOPD 的 loss=0 该怎么读

GRPO（Shao et al., 2024, DeepSeekMath）与 GSPO（Zheng et al., 2025）都用组内标准化优势：

```
Â_i = (r_i − mean(r)) / std(r)
```

若同一 prompt 的 G 条 rollout **全部正确**（或全错），std=0 → Â=0 → loss=0、梯度=0。

我们的 rollout 通过率约 0.97，G=8 时 `0.97^8 ≈ 78%` 的组贡献零优势，平均 loss 自然接近 0。这不是算法没跑通（三个算法都 exit=0 且保存了 adapter），而是**题目太简单**。

**修复**：换成通过率 0.2–0.8 的 prompt（MATH500 前几档 / 自造难族），或把 G 提到 16。MOPD 的 teacher−student logprob gap 同理，需要非饱和样本。

---

## 6.5 泄漏边界：为什么"换名字/换顺序"不算原创（已实测）

用户提出的"不改变题意、只换变量名/换顺序"的改写方案，**在任何一个审稿人眼里都是泄漏**，而且用我们自己的检查器就能抓出来。

实测（`data/synthesis/leak_probe/`）：
把 8 道 GSM8K 真题做**保义改写**（人名/动物/地点/动词替换 + 把问句提到句首，数字一个不改，答案完全相同），跑 `leak_check.py`：

```
[leak] checked 8 generated items; rejected 7
[leak] REJECT ('...', 'ngram_jaccard=0.38 (gsm8k.jsonl:1)', ...)
[leak] REJECT ('...', 'ngram_jaccard=0.71 (gsm8k.jsonl:2)', ...)
[leak] REJECT ('...', 'ngram_jaccard=0.58 (gsm8k.jsonl:3)', ...)
[leak] REJECT ('...', 'ngram_jaccard=0.72 (gsm8k.jsonl:4)', ...)
[leak] REJECT ('...', 'ngram_jaccard=0.78 (gsm8k.jsonl:5)', ...)
[leak] REJECT ('...', 'ngram_jaccard=0.64 (gsm8k.jsonl:6)', ...)
[leak] REJECT ('...', 'exact', ...)          # 第 7 条连词序都没变干净
exit=2
```

对照：我们的 30 个原创家族 6,412 行 → `checked 6412; rejected 0 / PASS`。

**结论**：改写只会把"泄漏"从字符串级变成语义级，检测指标不降反升（Jaccard 0.38–0.78），而且它同时违反两条红线：
1. 训练集与测试集同题同解，涨点无法归因于能力；
2. 属于针对单一 bench 的定向刷榜，与"全面能力升级"相反。

**合规的替代路线（我们正在走）**：只把 bench 的**题型/技能清单**当目录，用原创模板重新实例化（新实体、新结构、新数字、代码独立验证），再用 held-out 官方题做动态对比。stage-3（30 家族/6412 行）与 stage-4（MATH500 技能 + 代码家族）都是这个路线。

---

## 7. 尚未证明 / 风险清单（重要）

1. **涨点目前只在 GSM8K 上成立**：前 100 题 52→62%；200 题混合子集（前 400 题的奇数下标；其中 50 题与前 100 题重叠）48.0→56.5%（+8.5pp，p≈0.09）。**严格 held-out（items 400–599，因为 200 题混合集已用到 idx 399）尚未跑**。仍是单 seed、未做多随机种子。MATH500 上 base=36%，soup2=**29%（-7pp，p≈0.29）**——方向相反；但存在很强的答案格式混淆（Minerva/boxed vs "The answer is"），不能把 29% 直接解释为数学能力下降。**在格式诊断之前，不能写"全面涨点"，也不能写"MATH500 显著受损"。**
2. **可能存在答案格式混淆**：public_eval 的 GSM8K 打分抽取最后一个数字。SFT 教的显式 CoT 可能只是让答案更"可抽取"，而非推理更强。**待做诊断**：统计基线与 soup 输出的可解析率；若基线已 100% 可解析，则混淆较小。
3. **配置选择偏差**：α、rank、步数是在同一批 100 题上挑的。必须用第 200–399 题（`shard 1/2`）复核。
4. **61/62/63 全是噪声**，不要写成"逐步提升"。
5. LoopTitan 只验证了发布权重，没有训练。
6. TPS 表是未训练草稿头，不能作为方法优劣证据。

---

## 8. 下一步（按优先级）

| 优先级 | 实验 | 目的 | 预算 |
|---|---|---|---|
| P0 | `shard 1/2, limit 400` 基线 vs soup2 | 在全新 200 题上复核 +9pt | **已完成：48.0% → 56.5%（+8.5pp，p≈0.09）** |
| P0 | α sweep 0.10/0.20/0.35/0.50（sftonly） | 验证"单一方向 + λ 缩放"假说 | **已完成：α=0.5 崩到 41%，预测被证伪** |
| P0 | **passes 1/2/3 扫描**（base + soup2） | 时间轴 loop 是否有效（零训练成本） | **运行中**（multibench 后自动开始） |
| P1 | 扩到 600/臂（GSM8K 1319 题可用） | 达到 80% 功效 | ~3 h |
| P1 | MATH500 / HumanEvalPlus / MBPPPlus 各 100 | 证明不是 GSM8K 单点 | **base MATH500=36%；soup2 待定（50 题时 24%，疑降）** |
| P1 | 预取其余 6 个 bench 数据集 | 覆盖官方 10 项 | ~20 min |
| P1 | 答案可解析率诊断 | 排除格式混淆 | ~20 min |
| P2 | TIES / DARE 合并 vs naive 平均 | 检验符号冲突假说 | ~1 h |
| P2 | **随机深度 SFT（core_iterations ~ U{4..12}）** | 让 depth 12/16 真正可用 | **前置检查：depth 16 已不掉点（62%）；等 passes 结果决定改测随机圈数** |
| P2 | 选择性第二遍（TaH 式 decider） | 难 token 多算，避免过思考 | ~3 h |
| P3 | **RLTT 式逐圈信用** 替换 terminal GSPO | 轨迹奖励 +5.8%/+10.9%（ICML 2026） | ~2 h |
| P3 | 训练 EAGLE 草稿头后重测 TPS | 兑现加速比 | ~2 h |
| P3 | 换难 prompt 重跑 GSPO/MOPD | 拿到非零梯度 | ~1 h |

---

## 9. 参考文献

**模型合并 / 插值**
1. Wortsman et al. *Model Soups: Averaging weights of multiple fine-tuned models improves accuracy without increasing inference time.* ICML 2022. PMLR 162.
2. Wortsman et al. *Robust Fine-Tuning of Zero-Shot Models.* CVPR 2022.
3. Ilharco et al. *Editing Models with Task Arithmetic.* ICLR 2023.
4. Yadav et al. *TIES-Merging: Resolving Interference When Merging Models.* NeurIPS 2023.
5. Yu et al. *Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch (DARE).* ICML 2024.
6. Ramé et al. *Model Ratatouille: Recycling Diverse Models for Out-of-Distribution Generalization.* ICML 2023.
7. Frankle et al. *Linear Mode Connectivity and the Lottery Ticket Hypothesis.* ICML 2020.
8. Neyshabur et al. *What is being transferred in transfer learning?* NeurIPS 2020.

**参数高效微调 / 遗忘**
9. Biderman et al. *LoRA Learns Less and Forgets Less.* TMLR 2024.
10. Prabhakar et al. *LoRA Soups: Merging LoRAs for Practical Skill Composition Tasks.* COLING 2025 (Industry).
11. Kirkpatrick et al. *Overcoming catastrophic forgetting in neural networks.* PNAS 2017.

**循环深度 / Looped LM（2024–2026 主线）**
12. Dehghani et al. *Universal Transformers.* ICLR 2019.（思想源头）
13. Giannou et al. *Looped Transformers as Programmable Computers.* ICML 2023.
14. Fan et al. *Looped Transformers are Better at Learning Learning Algorithms.* ICLR 2024.
15. Hao et al. *Training Large Language Models to Reason in a Continuous Latent Space (Coconut).* arXiv:2412.06769, 2024.
16. Sun et al. *You Only Cache Once (YOCO).* NeurIPS 2024.
17. Brandon et al. *Reducing Transformer Key-Value Cache Size with Cross-Layer Attention (CLA).* arXiv:2405.12981, 2024.
18. Saunshi et al. *Reasoning with Latent Thoughts: On the Power of Looped Transformers.* ICLR 2025.（12⊗2 vs 24⊗1：数学赢、PPL 输）
19. Geiping et al. *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach (Huginn).* arXiv:2502.05171, 2025.
20. Bae et al. *Mixture-of-Recursions (MoR).* NeurIPS 2025.
21. Zhu et al. *Scaling Latent Reasoning via Looped Language Models (Ouro).* arXiv:2510.25741, 2025.
22. Jeddi et al. *LoopFormer: Elastic-Depth Looped Transformers.* ICLR 2026.
23. Fu et al. *Think-at-Hard: Dynamic Looped Transformers for Improved Reasoning (TaH).* ICML 2026.
24. Prairie et al. *Parcae: Scaling Laws For Stable Looped Language Models.* arXiv:2604.12946, 2026.
25. Prairie et al. *BeNice! Closing Looping's Inference-Memory Gap via KV-Sharing.* arXiv:2610.31633, 2026.
26. Lee et al. *Sparse Layers are Critical to Scaling Looped Language Models.* arXiv:2605.09165, 2026.
27. Wang et al. *Full-bandwidth Transformer (FBT).* arXiv:2608.08888, 2026.
28. Williams & Tureci. *Prioritize the Process, Not Just the Outcome (RLTT).* ICML 2026.
29. Marchenko et al. *Closing the Loop: Practical Training Recipes for Looped Language Models.* arXiv:2610.00673, 2026.
30. Ni et al. *The Flexibility Trap.* arXiv:2601.15165, 2026.（仅间接警示，非 loop 反例）

**投机解码 / RL**
17. Leviathan et al. *Fast Inference from Transformers via Speculative Decoding.* ICML 2023.
18. Chen et al. *Accelerating Large Language Model Decoding with Speculative Sampling.* arXiv:2302.01318, 2023.
19. Li et al. *EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty.* ICML 2024.
20. Cai et al. *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads.* ICML 2024.
21. Shao et al. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (GRPO).* arXiv:2402.03300, 2024.
22. Zheng et al. *Group Sequence Policy Optimization (GSPO).* arXiv:2507.18071, 2025.
23. DeepSeek-AI. *DeepSeek-V3 Technical Report (MTP).* arXiv:2412.19437, 2024.

---

## 10. 复现命令索引

```powershell
# 基线与 soup 评测（必须在 repos\Recurloop 下）
$env:HF_HUB_OFFLINE='1'; $env:PYTHONIOENCODING='utf-8'
cd E:\llm-research\repos\Recurloop
& E:\llm-research\envs\recurloop\Scripts\python.exe -m evaluation.public_eval `
  --model E:\llm-research\models\Recurloop-766M-soup-sftonly-0.25 `
  --task gsm8k --limit 100 --depth 8 --output E:\llm-research\runs\eval_results\x.json

# 权重插值
& ...\python.exe E:\llm-research\src\recurloop_lab\posttrain\sft\soup.py `
  --base E:\llm-research\models\Recurloop-766M `
  --tuned E:\llm-research\models\Recurloop-766M-sftonly `
  --alpha 0.25 --out E:\llm-research\models\Recurloop-766M-soup-sftonly-0.25

# 防泄漏
& ...\python.exe E:\llm-research\src\recurloop_lab\data\leak_check.py --input <jsonl>
```


## 11. 2026-12-05 15:10 增量：MATH500 三臂与 passes=1 解码 bug

- **MATH500-100 三臂**：base 36%，soup2 29%，sftonly025 **31%**。三个 SFT 变体都落在 29–31%，说明掉点不是 soup 插值造成的；要么是答案格式判分伪影，要么是 stage3 SFT 本身让 MATH500 推理退化。15 例 judge-vs-loose 诊断（diag_math500）是分辨这两者的关键。
- **passes=1 解码崩溃**：官方 `recurloop/reference.py`::ParallelKV.step 在 passes=1 时把空的 h[:-1] split 成一个 [0,1,d] 张量放进 self.previous，下一步 torch.cat(rounds) 报 got [1,1,1792] and [0,1,1792]。已做最小修复：h.shape[0] > 1 时才填充 previous。passes>=2 路径不变；该 bug 只影响 passes=1 的自回归解码，不影响训练前向（modeling_recurloop.forward 的 passes=1 本来就合法）。
- **队列影响**：passes_sweep 的 base/passes=1 在修复前已失败（exit=1）；base/passes=3 正在跑；soup2/passes=1 会启动新进程并自动用上修复。base/passes=1 需在 sweep 后单独补跑。
- **数据安全**：stage4 9,670 行 leak check 0 命中；stage3 formatmix 6,412 行、stage34 formatmix 15,272 行也各 0 命中。
- **数据构造修正**：make_format_mix.py 原按行号奇偶分配 Minerva/GSM8K，stage3/stage4 交替拼接时会把格式与数据源完全混淆；已改为 seeded shuffle 后对半分，并重新生成两个 formatmix 文件。


### 11.1 当前决策树（2026-12-05 15:25）

1. **diag：`loose_ok` 明显高于 `judge_ok` 且 `boxed` 率低** → MATH500 低分主要是格式伪影；
   format-mixed SFT 是对症干预。反之若 `loose ≈ judge`，说明 SFT 确实伤了 MATH500 推理，
   优先 stage4 数学数据，而不是继续调格式。
2. **formatmix 在 MATH500 ≥36% 且 GSM8K ≥56%** → 格式修复成立，作为新的双 bench 配方；
   再用 MATH500 items 100–199 做一次独立复核，并跑 broad MC。
3. **formatmix 的 MATH500 仍 ≤32% 但 diag 显示 boxed 率已高** → 格式学会了、推理没跟上；
   进入 stage34（格式 + 28 族数学技能）。若 stage34 仍不行，考虑下载 MATH train split
   （非 MATH500 test，合法）做 Minerva 格式 SFT。
4. **formatmix 的 MATH500 仍 ≤32% 且 boxed 率没升** → α=0.25 把格式信号稀释了；
   先试 α=0.5 的 soup，再决定是否提高训练步数/数据量。
5. **passes 扫描**：base p=3 = 49%（-3pp，噪声内）。若 soup2 p=1/3 也在 ±5pp 内，
   关掉 loop-count jitter 线（没有失效模式）；若 p=1 或 p=3 掉 ≥8pp，才在 stage34 之后
   跑 `loop_passjitter_queue.py`，并把依赖改成 STAGE34 DONE，避免与 confirm600 抢卡。
6. **任何新配方先过官方 `public_eval`，再写进 RESULTS**；n=100 只排除大效应，
   要声称涨点必须用 400–999 的 600 题配对检验。
