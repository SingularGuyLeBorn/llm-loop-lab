# 两份 DeepSeek 分享的评估与验证方案

日期：2026-12-05
来源：
- 分享 1 `xvkdj5hj6iy32l1f4y`：looped transformer 研究方向的综述型回答
- 分享 2 `jjv1h9gvqm7k9w5zlm`：论文清单 + loop 后训练（RLTT / 随机位置监督 / LoopOPD）

## 0. 结论先行

| 分享中的主张 | 原始来源核实 | 对我们的价值 | 处置 |
|---|---|---|---|
| 训练无关循环（damped Euler 子步）可在冻结模型上涨点 | arXiv:2605.23872，已读全文方法节 | 零训练成本，但论文增益集中在 4B+；<1B 仅 +0.2~0.6pp | **已实现并排队**：Qwen2.5-1.5B base 机制验证 |
| naive 循环必崩，阻尼/锚定可救 | 同上，论文明确警告 | 可用我们的 harness 直接证伪 | 同上（负对照 `n4_naive2`） |
| 只在最后一个 loop 监督 → 深度外推时"会算但记不住" | arXiv:2610.19768 摘要：loop32 全对，loop64 只剩 22% | **直接命中我们的 depth 12/16 问题** | 下一个能力线实验（随机 k 监督） |
| 随机选一个 loop 位置监督 → 保留率 99.8% | 同上（原文数字） | 实现极便宜：每次前向只跑 k 层 core | **E3a，优先做** |
| 随机训练 loop 数也有帮助；截断梯度没用 | 同上 | 与随机 k 同族，可做消融 | E3a 的第二臂 |
| RLTT：把奖励分摊到每个 loop 的 next-token 分布 | arXiv:2602.10520v3 第 3.2 节公式 (4)(6) | 需要 per-loop logits，显存约为 GRPO 的 2 倍 | 排在随机 k 之后 |
| RLTT 在 Ouro-1.4B 上比 GRPO +5.8%（数学均值），非数学也涨 | 同上 Table 2 | 与我们的 GSPO 代码可复用 | 需先解决 reward 方差为 0 |
| time-loop 与 layer-loop 正交 | 分享 2 的解释；Recurloop 确有 `passes` 轴 | 我们只扫过 layer 轴 | **E1 已排队**（零训练） |
| PEFT 恒等初始化 / 1/L 残差缩放 | 分享 2 提及，未给单一出处 | 对 LoRA 改造 loop 有用 | 架构线备用 |

**一句话**：分享 1 里唯一今天能落地的是训练无关循环；分享 2 里对我们最有价值的是「随机 loop 位置监督」，它比 RLTT 便宜一个数量级，而且正好针对我们 depth 12/16 平坦、跨 bench 不确定的现状。RLTT 是它的贵版本，等随机 k 出结果再决定。

## 1. 分享 1 的评估

### 1.1 它说对了什么

- **组合型 loop 的分类**（layer 轴 / time 轴 / 顶层反馈）与 Recurloop 的实际结构一致：`core_iterations=8` 是 layer 轴，`passes=2` 是 time 轴。我们此前只扫了 layer 轴（depth 8/12/16 = 62/63/62%），time 轴确实没扫——这是分享 1 给我们的最直接提醒。
- **训练无关循环**（Chen et al., arXiv:2605.23872）不是空想：方法明确、代码级可实现、且给出了失败模式（naive 步长 1 会崩，n≥6 窗口有悬崖）。我们已在 `experiments/training_free_loop/` 复现其 wrapper，并做了逐位等价检查（`K=1, β=1` 时 max|Δlogit| = 0.0）。
- **"表示诊断"比"再训一个 loop 模型"便宜**：这与我们已有的任务向量分析（cos=0.98）互相印证——小模型上 loop 的表征变化很小，靠训练硬堆 loop 的边际收益低。

### 1.2 它说得不够/有偏差的地方

- 分享 1 把"训练无关循环"说得像通用涨点手段。原文摘要和实验节都写明：增益集中在知识型选择题，且 **<1B 模型只有 +0.2~0.6pp**，失败案例集中在 sub-3B 蒸馏模型。用 1B 模型做验证，预期就是"测不到显著增益"。
- 分享 1 没有区分 **retention（记得住）** 和 **reuse（用得上）**。arXiv:2610.19768 的实验表明二者可以分离：即使 loop64 保留了 99.8% 的答案，把 loop k 的隐状态固定住仍会让后续准确率掉到 4–6%。这意味着"多循环几圈"本身不等于"能力提升"。
- 分享 1 提到的 GPT-6 Astra、compute-matched looped MoE 等属于传闻/超大模型路线，和 16GB 本地无关，不应作为决策依据。

### 1.3 我们实际做的验证（已实现，排队中）

- 模型换成 **Qwen2.5-1.5B base**（不是 MiniCPM5-1B）。原因：MiniCPM5-1B 是 hybrid-reasoning 后训练模型，裸文本续写打分只有随机水平（实测 OpenBookQA 2/10），无法测量 loop 带来的小增益；Qwen2.5-1.5B base 是标准 base LM，public_eval 式续写打分才有意义。
- 8 个配置：`base`、`n4_K1_b100`（逐位等价对照）、`n4_naive2`（论文的崩溃负对照）、`n4_K2_b50`、`n4_K3_b50`、`n4_K4_b50`、`n6_K3_b50`（悬崖区）、`n4_K3_b50_e`（窗口前移）。
- bench：ARC-Challenge / OpenBookQA / HellaSwag 各 300 题，官方 prompt 与 `acc_norm` 规则，本地 parquet 离线加载。
- **判据（事先写死）**：
  1. `n4_K1_b100` 与 base 逐位一致；
  2. `n4_naive2` < base（机制复现）；
  3. 阻尼组若能在 ≥2/3 bench 上不低于 base 且无单 bench 掉 >2pp，则"阻尼可防崩"成立；
  4. n=300 只能排除 >3pp 的效应，**不能**证明 +0.3pp；若全平，结论是"1.5B 上训练无关循环不可测，转训练侧"。

## 2. 分享 2 的评估

### 2.1 最有价值的一条：随机 loop 位置监督

原文（arXiv:2610.19768，2026-10）：

> Models trained to answer at loop 32 are fully correct there but keep only 22% of these answers at loop 64. Retention depends on what training asks for: supervising one randomly chosen position per example, instead of always the last, keeps 99.8%, and randomizing the number of training loops also helps; truncating gradients ... does not.

对我们的含义：
- 我们现在的 SFT 只在最终输出（depth 8）上算 loss。模型在 depth 12/16 上"还能算"（62/63%），但这是 GSM8K 单 bench 的饱和结果，不代表 retention。
- 改成每个样本随机取 `k ∈ {1..8}`，只跑前 k 层 core、在 exit k 上算 LM loss。成本比现在**更低**（平均只跑 4.5 层），不需要额外显存。
- 这是纯 SFT 改动，和 LoRA、现有数据、现有评测完全兼容。可作为 E3a 的第一臂；第二臂是"随机 k + 随机训练 loop 数"。

### 2.2 RLTT：原理清楚，但显存代价真实

原文公式 (4)(6)：对每个 token 的每个 loop t 计算 `log P^(t)(y|x,y_<j)`，用权重 `ω_t`（exit-PDF / progressive / uniform，Σω=1）加权后乘 advantage。作者自己报告：为了放下 per-loop log-probs，`ppo_max_token_len_per_gpu` 被迫减半（8192 vs GRPO 的 16384）。

对 Recurloop-766M + LoRA + 16GB：
- Recurloop 的 core 是 layer 轴循环，`lm_head` 只在最后一次应用；要实现 RLTT 需要在每个 core iteration 后接 final norm + lm_head，得到 8 组 logits。
- 只保留 sampled token 的 log-prob（不保留完整 logits）可以把显存压到可接受，但 backward 仍要穿过 8 次 core，激活约为现在的 2 倍。
- 我们的 GSPO 目前已经因"组内奖励无方差"而 loss=0；在 reward 恒为 1 的数据上，RLTT 同样学不到东西。**先解决 reward 方差，再谈 RLTT**。

### 2.3 其余条目

- **LoopOPD / LoopRPT / Towards Looped Models Done Right**：分享 2 只给了名字和一句话，没有给可复现的实验设置。LoopOPD 的"跨循环蒸馏"与我们已跑通的 OPD 管线最接近，但需要先确认它蒸馏的是"哪个 loop 的分布"；在没读到原文前不作为下一步。
- **Ouro exit gate**：Ouro 是 token 轴 loop + 学习到的 exit head；Recurloop 是 layer 轴固定 8 次。两者的 exit 机制不可直接移植，除非我们先给 Recurloop 加一个 per-depth 的 exit 头（这会改变架构，属于架构线）。
- **PEFT 恒等初始化 / 1/L 残差缩放**：对"把已有模型改造成 loop"有用（架构线），对"给 Recurloop 涨点"（能力线）不是当前瓶颈。

## 3. 对我们的实验排序（更新）

1. **现在**：confirm（base-200 / soup2-200）→ 训练无关循环机制验证（Qwen2.5-1.5B）→ α sweep → MATH500。
2. **紧接着**：**broad-eval**——base vs soup2 在 ARC-C / HellaSwag / OpenBookQA / Winogrande 上的官方协议对比（各 ~1000 题）。这是判断 +6~9pp 是"数学格式红利"还是"全面能力"的关键，优先级高于再训一个 adapter。
3. **E3a**：随机 k 监督 SFT（stage-4 数据），对照现有 depth-8 SFT；评测 depth 8/12/16 + 两个新 bench。
4. **E1**：passes 1/3（time 轴），零训练，已在队列。
5. **RLTT**：等 E3a 与 reward 方差问题解决后再实现；先做 uniform 权重的最小版本。
6. **架构线**（MiniCPM loop 改造）：等能力线 broad-eval 有结论、MiniCPM 全流水线跑通后再动。

## 4. 不做什么（负面清单）

- 不用 MiniCPM5-1B 做裸文本 MC 的 loop 增益测量（已证伪：随机水平）。
- 不在 reward 恒为 1 的数据上跑 RLTT/GRPO 并宣称"训练成功"。
- 不把训练无关循环的 +0.2pp 当作能力线涨点；它只用于机制验证。
- 不引用分享里没有出处的"GPT-6 / Astra"类传闻作为实验依据。
