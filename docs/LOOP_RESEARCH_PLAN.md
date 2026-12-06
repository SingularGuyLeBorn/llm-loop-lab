# 小模型 Loop 研究计划（Recurloop 之外）

最后更新：2026-12-05 13:00
硬件：单卡 RTX 5070 Ti 16GB，串行；已有模型见 §1。
文献基线：`docs/LOOPED_SURVEY_2026.md`（三类 loop、五本账、负结果清单）

---

## 0. 一句话

> 把"loop"从**单个模型的架构细节**变成**可跨模型复用的研究变量**：在 0.5B–1.7B 的现成稠密模型上做受控的 loop 改造，用同参数/同有效深度/同 FLOP 的双胞胎基线，回答"哪种 loop、在什么规模、对什么任务值得做"。

现在手上的证据只说明了一件事：**固定深度、不做训练侧适配，推理时加深 loop 不涨点**（Recurloop depth 8/12/16 = 62/63/62；LoopTitan BPB −0.038%）。这恰好是研究起点，不是终点。

---

## 1. 可用模型与改造难度

| 模型 | 规模 | 结构 | 改造难度 | 适合做什么 |
|---|---|---|---|---|
| **MiniCPM5-1B** | 1B | 标准 llama，24 层 / 1536 / GQA 16:2 | ★ 最低（原生 transformers） | middle-loop 转换、随机深度、per-visit 调制 |
| **MiniCPM4-0.5B** | 0.5B | 24 层 / 1024 / GQA 16:2，自定义 `modeling_minicpm.py` | ★★（改一处 forward） | 便宜的大网格搜索、选择性第二遍 |
| Recurloop-400M/766M/1.3B | 0.4–1.3B | 组合 loop：core_iter=8 + passes=2 + 顶层反馈 | ★（已跑通） | time 轴、RLTT、KV 共享 |
| Ouro-1.4B / -Thinking | 1.4B | 24 层稠密 looped（LoopLM） | ★ | RLTT 复现、loop 坍缩诊断 |
| LFM3-1.7B-Looped | 1.7B | 28 层，7 层 full attention | ★★ | 跨架构诊断 |
| LoopTitan Looped/Unrolled | 1.3B | MoE 88 专家 top-8，6×2 vs 12×1 | ★ | iso-depth / iso-FLOP 对照 |
| Huginn-0125 | 3.5B | prelude–recurrent–coda | ★★★（16GB 只能推理） | 边界参照，不做训练 |
| HRM-Text-1B | 1B | 16 层分层循环 | ★★ | 另一种递归范式 |
| MiniCPM-V-4.6/4.7 | 1B 文本主干 | 24 层 hybrid linear attention | ★★★（多模态） | 后续：hybrid attention 与 loop 的交互 |

**可行性**：0.5B/1B 用 LoRA + 梯度检查点可在 16GB 内训练（seq 512, bs 1）；1.7B 需要 seq≤512 + r≤8；2.6B 仅推理或 QLoRA 冒烟。

---

## 2. 研究问题（按可发表性排序）

| # | 问题 | 为什么重要 | 对应实验 |
|---|---|---|---|
| Q1 | 小模型（<1B）上，loop 的收益在**同参数**还是**同有效深度**口径下成立？ | 现有论文多在 ≥1B、且口径不统一；小模型是空白 | E3, E4 |
| Q2 | **时间轴 loop**（跨 token/顶层反馈）与**层轴 loop**（共享层重复），哪个每 FLOP 更值？ | 两类 loop 常被混为一谈；没有同模型对照 | E1, E5 |
| Q3 | 能否用**每圈轻量调制**（FiLM/adapter）替代 Looped-MoE 恢复表达力？ | MoE 在单卡上太贵；若有便宜替代，价值大 | E4, E10 |
| Q4 | loop 的增益是"更多计算"还是"结构归纳偏置"？ | 决定它是 test-time 旋钮还是架构选择 | E3 vs E0 |
| Q5 | 逐圈轨迹奖励（RLTT）在小模型/小数据上是否仍优于 terminal GRPO？ | 唯一有 +5.8%/+10.9% 直接证据的后训练方法 | E7, E8 |
| Q6 | 已发布 looped 模型的"loop 坍缩"有多严重？ | 5 个家族、同一套指标，可做成测量型论文 | E2 |

---

## 3. 实验清单（按优先级与成本）

### E0 · 稠密模型推理期深度回收（零训练，1–2 h）

- **对象**：MiniCPM5-1B、MiniCPM4-0.5B、LFM3-1.7B
- **做法**：不改权重，推理时把中间 k 层（如 6–17）重复 R=1,2,3 次；prelude/coda 保留。
- **指标**：wikitext PPL、GSM8K-50、tokens/s、每层输出与原始层的余弦。
- **预期**：R=2 就明显掉点（分布外），给出"loop 必须训练"的阴性对照。
- **产出**：一张"R vs PPL/准确率"的图，作为 E3 的动机。

### E1 · Recurloop 时间轴 passes 扫描（零训练，~40 min）

- **做法**：`--passes 1/2/3`，depth 固定 8；base 与 soup2 各一组。
- **指标**：GSM8K-100、输出长度、TPS。
- **预期**：passes=1 掉点、passes=2 最优、passes=3 持平或下降 → 时间轴也有"训练深度上限"。
- **状态**：已排队（`scripts/passes_sweep.ps1` 待建）。

### E2 · Loop 坍缩诊断（跨 5 个家族，半天）

- **对象**：Recurloop-766M、Ouro-1.4B、LFM3-1.7B-Looped、LoopTitan-Looped、Huginn（推理）
- **做法**：注册 forward hook，记录每圈 hidden state；计算
  `‖h(r+1)−h(r)‖ / ‖h(r)‖`、相邻圈余弦、logits JS 散度、答案翻转率（早圈对→晚圈错 / 反之）。
- **指标**：坍缩曲线 + 翻转矩阵。
- **价值**：直接检验"loop 是在精化还是在做恒等映射"；文献里只有零散报告，没有跨家族统一测量。
- **成本**：纯推理，CPU/GPU 均可，最长 3.5B 也能跑。

### E3 · MiniCPM5-1B 的 middle-loop 转换（核心实验，~4–6 h）

- **改造**：保留 0–5 与 18–23 层；6–17 层作为共享 core，执行 R=2（有效深度 36）。
- **训练**：LoRA r=8（core + coda），数据用原创合成 CoT；**随机深度** `R ~ U{1,2,3}`；对每圈输出加辅助 LM loss（逐圈监督）。
- **对照**：
  1. 原始 dense（24 层，同参数）
  2. 参数复制版 unrolled（6–17 复制一份，36 层，同有效深度，需同 token 训练）
  3. 严格共享 vs 每圈 FiLM（E4）
- **指标**：GSM8K-200、MATH500-100、ARC-Challenge、HellaSwag、PPL、tokens/s、峰值显存。
- **判据**：若 iso-param 下 loop 不赢 dense，且 iso-depth 下也不赢 unrolled，则停止加圈（文献同款 kill criterion）。
- **预期**（Saunshi 2025）：数学可能小赢，PPL 可能输；若两者都输，说明 1B 规模不适配。

### E4 · Per-visit 调制 vs 严格共享（便宜、可能出彩，~2 h）

- **做法**：共享 core 不变，为每次 visit 加一组 FiLM 向量（γ,β）或 rank-4 LoRA；参数量 <1%。
- **对照**：严格共享、全量 unrolled、以及"随机 FiLM"（控制变量）。
- **假设**：per-visit 调制能恢复一部分 unrolled 的表达力，成本远低于 MoE。
- **指标**：同 E3 + 每圈表示的成对余弦（是否真的分化）。

### E5 · 时间轴 loop：FBT 式顶层反馈（~3 h）

- **对象**：MiniCPM4-0.5B（便宜）
- **做法**：把上一 token 的顶层 hidden 经一个小融合矩阵加到当前 token embedding；只训练融合矩阵 + LoRA；训练时 scheduled multi-pass（1→2 遍）。
- **对照**：无反馈、标准 CoT、E3 的 layer loop。
- **指标**：PPL、GSM8K、每 token 延迟、跨步状态范数。
- **价值**：这是与 layer loop **正交**的轴，单卡上几乎没人做过小模型对照。

### E6 · 选择性第二遍（TaH 式，~3 h）

- **对象**：MiniCPM4-0.5B 或 E3 的 loop 模型
- **做法**：训练一个 2 层 MLP decider（输入 hidden/entropy/margin），只让难 token 进第二遍。
- **对照**：单遍、全部两遍、随机门（同平均深度）、熵阈值门。
- **指标**：准确率、平均深度、跳过率、早对晚错率、batch=1 与 batch=8 的实测延迟。
- **判据**：学习门必须赢"同深度随机门"，否则删掉 router。

### E7 · RLTT：逐圈信用（~3–4 h）

- **对象**：Recurloop-766M（已跑通 GSPO/MOPD）；后续 Ouro-1.4B-Thinking。
- **做法**：per-loop logprob 加权（uniform / progressive / exit-prob），与 terminal GSPO 同 prompt、同 rollout 数、同生成长度。
- **前提**：换通过率 0.2–0.8 的 hard prompt，否则 advantage 仍为 0。
- **指标**：GSM8K/MATH500、各圈准确率、输出长度、每次更新墙钟。
- **预期**（ICML 2026）：+5.8%/+10.9%（1.4B/2.6B），看 766M 是否同向。

### E8 · LoopTitan 的数学任务复测（~1 h）

- **做法**：用 Looped vs Unrolled 权重跑 GSM8K-100 / MATH500-50（不只是 BPB）。
- **假设**（Saunshi 2025）：BPB 平手，但数学上 looped 可能小赢。
- **价值**：把"零收益"从"架构无效"修正为"指标选错"。

### E9 · 跨圈 KV 共享（系统向，~3 h）

- **对象**：Recurloop-766M（passes=2）
- **做法**：第二遍复用第一遍 KV（BeNice! 式末圈广播 + 首圈残差校正的简化版）。
- **指标**：KV MB/token、p90 TTFT、吞吐、质量；同时报告每圈表示增量（防止用坍缩换共享）。
- **判据**：只在长上下文/并发受 cache 限制时优先。

### E10 · Looped-MoE @0.5B（高风险，~6 h）

- **做法**：MiniCPM4-0.5B 的 MLP 换成 8 专家 top-2（小 FFN），core loop ×2。
- **对照**：E4 的 per-visit 调制（更便宜的"非严格共享"）。
- **判据**：若 E4 已能补上差距，就不做 MoE。

---

## 4. 统一评测协议（所有实验共用）

1. **四组基线**：dense-shallow（同参数）、dense-deep（同有效深度）、middle-loop×2、middle-loop×4。
2. **固定数据**：原创合成 CoT（stage-3/4），不碰 bench 原题；训练 token 数一致。
3. **固定评测**：GSM8K-200、MATH500-100、ARC-C、HellaSwag、PPL(wikitext-2)、tokens/s、峰值显存。
4. **每圈诊断**：`‖Δh‖/‖h‖`、相邻圈余弦、logits JS、答案翻转矩阵。
5. **统计**：≥200 题/臂；报告 Wilson CI；单一 100 题结果不写成结论。
6. **两种子**：至少对 E3/E4 各跑 2 个 seed。

---

## 5. 预期产出（可写成论文/技术报告的五条）

1. **Conversion kit**：把任意 llama 系 0.5–1B 稠密模型变成 middle-loop，附带随机深度 + 逐圈监督的稳定训练配方。
2. **Two axes at small scale**：时间轴 vs 层轴的同模型对照（目前文献没有）。
3. **Cheap expressivity**：per-visit FiLM/LoRA 作为 Looped-MoE 的低成本替代。
4. **Loop collapse measurement**：5 个已发布家族的统一定量诊断。
5. **Trajectory credit at 766M**：RLTT 的小规模复现或反例。

---

## 6. 不要做的事（来自 2026 综述的负结果）

- 不训练就直接叠 loop，然后宣称"loop 无效"；
- 用 BPB/PPL 单独评价 loop（Saunshi 2025 明确：数学赢、PPL 输）；
- 用"生成 token 变少"代替"延迟下降"；
- 用最佳圈回溯选择冒充在线早停；
- 在短序列、非 cache-bound 的场景做复杂 KV 共享；
- 一开始就上 >4 圈或 Looped-MoE；
- 把不同训练量/后训练的公开榜单当作架构因果证据。

---

## 7. 下一步（本周）

1. E1 passes 扫描（零成本，先把时间轴测清楚）。
2. E0 深度回收（MiniCPM5-1B，验证"不训练就叠层会崩"）。
3. E2 坍缩诊断（5 个家族，产出第一批跨模型图）。
4. E3 MiniCPM5-1B middle-loop 转换（核心）。
5. E7 RLTT（与 Recurloop 的 GSPO 失败直接衔接）。
