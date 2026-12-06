# 面向单卡 5070 Ti 小模型实验的 Looped Transformer 深度调研报告

**日期：2026-12-05｜范围：通用自回归语言模型，兼顾数学、代码与长上下文服务**

> 证据标记：**【原文】**指论文在其设置下直接报告的结果；**【综合】**指跨论文对照后的判断；**【推断】**指面向单卡实验的建议，尚需验证。资源约束采用“单卡 5070 Ti 上能训练、能消融、能实测”的可操作标准，不再把 ≤3B 当作硬门槛：文献分析保留小模型主线，同时纳入 Huginn-3.5B、TaH-4B 等边界证据；实验优先约 0.6B–1.7B，2.6B/3.5B 作为资源允许时的扩展。模型间公开榜单比较若数据、训练量或后训练不同，不视为架构因果证明。

## 一、执行摘要：小模型怎样用 loop 才不亏

**总判断：loop 最可靠的收益是“权重去重后仍能增加有效深度”，不是免费推理，也不是无条件替代堆层或 CoT。** 对单卡可复现的小模型，优先级如下。

1. **权重显存受限、任务偏推理：优先做“中层共享＋少量循环”。** 保留独立的首尾层，只循环中间 block；先扫 `R∈{1,2,4}`，不要一开始堆几十圈。Saunshi 等的 12 层共享块循环两次，在相同 24 层有效深度和相同训练 token 下，数学均分高于 24 层独立模型，但验证困惑度更差；这说明它更像“推理导向的归纳偏置”，不是全面优于 dense（Saunshi 等，2025）。MoR 的消融也支持 Middle-Cycle 比简单顺序共享更稳（Bae 等，2025）。**【综合】**
2. **延迟敏感：不要 always-on 深循环，做困难 token 的选择性第二遍。** TaH 在 Qwen3-0.6B/1.7B 上显示，约 93% token 可跳过第二次迭代；但实测它仍比标准单遍慢，只是远快于全部 token 循环。因此动态深度的首要价值是避免无效计算和 latent overthinking，其次才是省成本（Fu 等，2026）。**【原文＋综合】**
3. **长上下文、KV cache 受限：先做 YOCO/CLA/GQA/MLA 一类正交缓存优化，再谈推理 loop。** YOCO 和 CLA 减少的是缓存副本，不自动增加有效推理深度。若 loop 每圈另存 KV，缓存会随圈数增长，可能抵消权重节省；跨圈共享必须训练，不能部署时直接复用（Sun 等，2024；Brandon 等，2024；Prairie 等，2026b）。**【综合】**
4. **latent 迭代不是离散 CoT 的平替。** Coconut 的 GPT-2 级实验依赖课程训练；去掉课程后并不优于 No-CoT。连续 thought 少生成文本 token，却仍要串行前向。对小模型更稳妥的是“保留可读 CoT＋在少数难 token 内做 latent 循环”，而非完全隐式化（Hao 等，2024）。**【综合＋推断】**
5. **训练目标比“是否共享”更决定 loop 是否成为有效计算。** 固定深度、只监督最后一圈容易停滞或漂移；随机深度、逐圈监督、输入重注入、稳定化参数化和 shortcut consistency 分别解决不同失效。LoopFormer 明显改善朴素 looped 基线，但仍未全面追平同推理 FLOP 的 dense，不能把训练修复包装成免费胜利（Jeddi 等，2026）。**【原文＋综合】**
6. **process/trajectory reward 不是预训练默认项。** 预训练先用 next-token loss、逐圈监督与弹性深度；进入结果型 RL 后，RLTT 给各圈分配信用，在 Ouro-1.4B/2.6B-Thinking 上优于只看终端圈的 GRPO，才说明轨迹奖励有明确价值（Williams 等，2026）。**【原文＋综合】**
7. **值得投入的正交组合：**中层 loop＋选择性深度＋跨圈 KV 共享＋稳定化/逐圈监督；时间维 Full-bandwidth 反馈可作为低参数开销的独立分支。Looped-MoE 有潜力解决“每圈执行同一函数”，但专家路由、显存与 kernel 复杂度使其不应成为第一个项目（Lee 等，2026；Wang 等，2026）。**【推断】**

一句话路线图：**先建立同参数、同有效深度、同训练 FLOP、同实测延迟四组基线；再做 2 圈中层的静态架构；随后加选择性第二遍和 KV 共享；最后才做轨迹 RL、深循环或 MoE。**

## 二、操作性定义与统一成本核算

### 2.1 三种 loop 不是同义词

- **时间 loop**：跨解码位置或额外 latent 位置反馈状态。Coconut 把上一位置的 last hidden state 当作下一输入 embedding；Full-bandwidth Transformer（FBT）把前一 token 的顶层 hidden state 与当前 token embedding 融合后送回底部。二者都**不等于 layer weight sharing**。
- **Layer loop**：在一个 token 的深度方向重复执行某组层。记为 `k⊗R`：共享块有 `k` 层，执行 `R` 圈，有效深度近似 `kR`。Universal Transformer、MoR 属此类。
- **组合机制**：同一模型既迭代 latent state，又用共享层完成迭代。Huginn、Ouro、LoopFormer、Parcae、TaH 应放在这里；把它们只贴“latent reasoning”或只贴“参数共享”标签都会漏掉另一半成本。

YOCO/CLA 是**跨层 KV 复用**，不是计算递归；RLTT 是**训练目标**，不是新架构；Ouro Thinking 是 Ouro 经 reasoning SFT 的模型版本，不是独立架构论文。

### 2.2 五本账必须分开

设独立 prelude/coda 参数与计算为 `P0/C0`，共享块为 `Pc/Cc`，循环 `R` 次，则近似有：

- **去重参数**：`Punique=P0+Pc`，而非 `P0+R·Pc`；
- **有效深度与主要前向计算**：`Deff≈D0+R·k`，`Ctoken≈C0+R·Cc`；
- **串行依赖**：约 `R` 个共享块阶段，不能靠“参数少”消除；
- **训练反向成本**：全反传约保存 `R` 圈激活；截断反传只省反向图，不省全部前向；
- **KV cache**：若每圈独立缓存，核心缓存近似随 `R` 增长；若跨圈共享，可接近一份，但质量须重新训练与验证。

因此，“12 层循环 2 次”与“24 层独立层”可近似 **iso-effective-depth/iso-inference-FLOP**，却不 **iso-parameter**；“12 层循环 2 次”与“12 层单遍”是 **iso-parameter**，却不 **iso-FLOP**。同 token 训练还可能让 looped 模型花费数倍训练计算。报告中的任何“更高效”都必须注明匹配项。

| 评价口径 | 应匹配的基线 | 能回答什么 | 不能回答什么 |
|---|---|---|---|
| iso-parameter | 同去重参数的浅 dense | 权重存储是否买来到能力 | 是否同延迟、同 FLOP 更优 |
| iso-effective-depth / 推理 FLOP | `k⊗R` 对 `kR⊗1` | 共享权重是否替代独立深度 | 实际 kernel 延迟是否相同 |
| iso-training-FLOP | 调整 token 数或步数 | 架构是否提高训练计算回报 | 数据量相同条件下谁更好 |
| iso-latency / iso-memory | 同硬件、batch、上下文、精度 | 能否真正部署不亏 | 单一理论 FLOP 是否相同 |

## 三、二维分类法

横轴按**计算发生的位置**分类，纵轴按**机制**分类；组合栏中的工作不再在时间或 layer 栏重复计数。

| 机制＼loop 维度 | 时间：跨解码位置／latent 位置 | Layer：深度复用或跨层复用 | 组合：latent 迭代＋共享层 |
|---|---|---|---|
| 参数共享 | Coconut、FBT：默认无层共享 | UT：整层/块共享；MoR：中层共享 | Huginn、Ouro、LoopFormer、Parcae：共享 recurrent block；TaH：主干复用＋深度 LoRA |
| 递归深度 | Coconut：latent thought 数；FBT：训练/预填多 pass | UT：ACT；MoR：token 级路由深度 | Huginn：可变圈数；Ouro：学习退出；LoopFormer：预算条件；TaH：难 token 第二遍 |
| KV cache 共享 | 保留标准解码 KV；不等于跨层共享 | **YOCO、CLA：只优化 KV，不增加递归深度** | MoR：recursion-wise cache/首圈复用变体；BeNice!：末圈向首圈广播并校正 |
| latent 迭代 | Coconut：连续 thought；FBT：顶层状态跨 token 反馈 | 单纯权重共享不保证形成“思考” | Huginn/Ouro/LoopFormer/Parcae：同 token 多轮状态精化 |
| 动态计算 | Coconut 可用分类器停止；FBT 主要是 scheduled pass | UT：ACT ponder；MoR：router | Ouro：entropy-regularized gate；TaH：decider；LoopFormer：用户预算而非自动难度路由 |
| 训练目标／reward | Coconut：课程式 NLL；FBT：scheduled multi-pass NLL | UT/MoR：NLL＋深度或路由目标 | 随机深度、截断反传、逐圈 LM、shortcut consistency、Parcae 稳定化；RLTT：后训练轨迹信用 |

**分类上的关键防误读：**“沿层共享 KV”与“沿层重复计算”是正交轴；“少输出文本 token”与“少做前向计算”也是正交轴。前者只谈显存，后者只谈接口，均不能直接推出端到端加速。


## 四、逐工作对比表

“推理开销”均相对同有效深度 dense 或标准单遍而言；“共享”若未特别说明指权重共享。表内结论只覆盖论文设置，不外推为普遍排名。

| 工作 | 年份 | loop 维度 | 参数共享方式 | 训练目标 | 推理开销 | KV cache 策略 | 模型规模 | 主要结论 | 对单卡小模型的启示 |
|---|---:|---|---|---|---|---|---|---|---|
| Universal Transformers（Dehghani 等） | 2019 | layer＋动态深度 | 同一层反复应用，可有位置/步嵌入 | NLL或任务损失；ACT ponder | 深度可变，串行步增加 | 非论文核心 | 算法任务小模型及机器翻译配置 | 证明通用、可变深度计算的可行性，不是现代 LLM 推理收益证明 | 思想源头；不要直接拿旧任务结论支撑 1B 级选型 |
| YOCO（Sun 等） | 2024 | layer 间缓存复用，**非递归推理** | self/cross-decoder 分工，非简单层循环 | 标准 LM | 主要降低 prefill 与显存压力 | 全局 KV 只缓存一次，self-decoder 仍有局部状态 | 多档扩展，重点含 3B | 长上下文下改善显存、prefill、吞吐 | 适合与 loop 正交组合；不能当作 latent reasoning |
| CLA（Brandon 等） | 2024 | layer 间缓存复用，**非递归推理** | 不共享全部权重，跨层共享 K/V 投影或激活 | 标准 LM，从头训练对照 | 计算近 dense，缓存显著下降 | 相邻层组共享 KV，可叠加 MQA | 1B、3B | 改善准确率—KV 显存 Pareto；MQA＋CLA 可再约减半缓存 | 短上下文小 batch 未必急需；长上下文优先级高 |
| Coconut（Hao 等） | 2024 | 时间／latent 位置 | 不共享新层；复用原 LM 做连续 thought | 多阶段课程，将语言 CoT 逐步替换为 latent thought | `n` 个 thought 约需 `n+1` 次串行前向 | 可复用解码 KV | 预训练 GPT-2 级 | 部分推理任务有效；无课程版本不优于 No-CoT | 课程是核心，不是把 hidden state 接回去就会思考 |
| Reasoning with Latent Thoughts（Saunshi 等） | 2025 | layer＋latent 精化 | 全块或 middle looping | 标准 LM；可控参数/FLOP 对照 | `k⊗R` 接近 `kR` 层前向成本 | 非核心 | 约 1B | 12⊗2 对 24⊗1：数学更好但 PPL 更差；中层循环较一致 | 最直接的“loop 不等于全面替代堆层”证据 |
| Huginn（Geiping 等） | 2025 | 组合：recurrent depth | prelude–共享 recurrent block–coda | 随机循环深度、截断反传、标准 LM | 测试时可增减圈数，但收益会饱和 | 每圈状态/KV 需具体实现核算 | 3.5B | 测试时深度可扩展，展示 recurrent-depth 路线潜力 | 单卡可作边界参照，不宜把其训练规模当起步配置 |
| MoR（Bae 等） | 2025 | layer＋token 动态深度 | Cycle、Sequence、Middle-Cycle 等；优选中层 | NLL＋router 深度分配 | 难 token 多算；理论吞吐受路由和缓存实现影响 | recursion-wise selective cache；另有首圈 KV 共享变体 | 135M–1.7B 基准容量；共享后去重参数更少 | 等训练 FLOP 下多档配置改善 Pareto；Middle-Cycle 最稳 | 很值得复现，但论文吞吐含特定实现条件，必须自测端到端 |
| Ouro／Ouro Thinking（Zhu 等） | 2025 | 组合 | 共享层堆栈多轮迭代 | 多圈 LM loss＋entropy-regularized exit；Thinking 为后续 reasoning SFT | 常用多圈；退出机制不自动等于已跳过计算 | 典型实现需关注逐圈 KV | 1.4B、2.6B | 7.7T token 训练后表现强；作者归因于知识操纵而非单纯知识容量 | 开源权重适合后训练研究；不能把“匹配更大模型”当严格架构消融 |
| RLTT（Williams、Tureci） | 2026 | 训练目标，作用于组合 loop | 不改底层共享方式 | 将终端 GRPO 信用改为各圈轨迹信用 | 推理架构不变 | 不变 | Ouro-1.4B/2.6B-Thinking | 相同训练和推理条件下，数学均值较 GRPO 分别提高 5.8%、10.9% | 只有进入 RL 阶段再做；不是预训练必选项 |
| LoopFormer（Jeddi 等） | 2026 | 组合＋预算条件弹性深度 | 典型为少量独立层组成共享块并循环 | shortcut consistency＋可变轨迹监督 | 可按全局预算选深度；弹性训练更贵 | 非核心 | 约 1B | 修复 naive loop，但主要结果仍未全面追平同推理 FLOP dense | 适合研究“少圈也有用”；不要把用户预算误称自动难度路由 |
| Think-at-Hard／TaH（Fu 等） | 2026 | 组合＋困难 token 选择性 | 主干复用＋深度 LoRA/decider；TaH+ 额外参数少于 3% | 选择性最终 token 监督、decider 训练 | 平均深度可近 1；仍比单遍慢 | 复用主干缓存，实际显存随实现变 | Qwen3-0.6B/1.7B；另含 4B | 1.7B AlwaysThink 平均 47.5→39.9，而 TaH 避免退化；约 93% token 跳过第二遍 | 动态循环的直接小模型证据最强之一；先测质量，再谈加速 |
| Parcae（Prairie 等） | 2026 | 组合＋稳定动力系统 | 共享 recurrent block，约束 injection 参数化 | 输入归一化、按序列采样深度、修正截断反传 | 测试收益随圈数饱和，训练深度限制外推 | 非核心 | 140M、370M、770M、1.3B | 参数和数据匹配下部分指标提升；固定 FLOP 应同时增数据与循环 | 很适合单卡从头训练；稳定化与深度采样应作为一组消融 |
| Sparse Layers（Lee 等） | 2026 | layer loop＋MoE | 共享 attention/层结构，跨圈专家路由可变化 | LM；早停评估 | 早停可改善算术成本—质量权衡 | 非核心 | 多档 dense/MoE 标度实验 | dense loop 标度不如独立层；Looped-MoE 通过路由分歧恢复表达力 | 是深 loop 的重要解，但单卡首期会被专家显存与 kernel 复杂度拖累 |
| FBT（Wang 等） | 2026 | 时间：跨 token 顶层反馈 | 不共享新层，仅增加轻量融合矩阵 | scheduled multi-pass NLL，少量更深 pass 稳定训练 | 每 token 解码增加很小；prefill 可多 pass | 保留标准 KV cache | 1B，最多 400B tokens | 最新摘要报告接近约 1.5× token 的标准模型；只练两圈会在更深外推发散 | 很值得做低改动分支；不要与 layer sharing 或 Coconut 混为一谈 |
| BeNice!（Prairie 等） | 2026 | 组合中的跨圈 KV 共享 | 不改基本共享块 | 随机深度预训练＋末圈 KV 广播/首圈残差校正后训练 | 不减循环 FLOP，降低缓存容量 | 末圈 KV 广播给首圈；可叠加 MLA、KDA、量化 | 多种 looped 配置 | 模拟低显存长上下文服务中吞吐最高＋23.6%，p90 TTFT 最高降 83.6% | 只有当长上下文/并发受 cache 限制才优先；必须训练并实测 |
| The Flexibility Trap（Ni 等） | 2026 | **无关架构：diffusion 任意生成顺序** | 不适用 | dLLM 生成顺序／GRPO | 不适用 | 不适用 | dLLM，非 looped LM 证据 | 任意顺序可能绕开高不确定 token，使探索覆盖提前收缩 | 仅作“自由度可能诱发早停”的间接警示，不能当 loop 直接反例 |

### 表格之外的三个关键纠偏

1. **Ouro 的“匹配最高 12B”不是等价于 12B 的严格 iso-FLOP 结论。** 其开放模型训练数据、后训练和公开对照不同；受控实验支持知识操纵收益，但不能把所有榜单差距归给 loop（Zhu 等，2025）。**【原文边界】**
2. **MoR 的吞吐不是普适常数。** 论文版本和配置中存在不同统计口径；batch、是否计入 KV 插入更新、动态路由 kernel 都会改变结果。报告不复用单个“2×”数字作部署承诺（Bae 等，2025）。**【综合】**
3. **LoopFormer 的训练预算也要记账。** 弹性深度训练约增加训练 FLOP 与墙钟成本；训练 FLOP 匹配后，其表现大致回到 looped 基线水平，而非击败 dense（Jeddi 等，2026）。**【原文】**

## 五、小模型适用性：哪些优于直接堆层，哪些是伪需求

### 5.1 四类机制的判决

| 机制 | 参数效率 | 推理/系统代价 | 是否优于直接堆层 | 本报告判决 |
|---|---|---|---|---|
| 严格参数共享 | 去重权重确定下降，但 embedding、首尾层不随循环去重 | 同有效深度 FLOP 基本不省，串行延迟增加 | 数学等部分任务可赢；PPL、知识任务可能输 | **有条件值得**：中层共享、2–4 圈起步 |
| 增加递归深度 | 不增加去重参数 | 近线性增加前向、激活或 KV；超过训练分布会漂移 | 不是独立必胜轴，通常饱和甚至反转 | **不作为默认扩展方式**：先证明每圈有新增计算 |
| 跨层/跨圈 KV 共享 | 主要省运行时缓存，不省主干计算 | cache-bound 时可提高 batch 与吞吐；训练/校正有成本 | 与堆层解决不同瓶颈，不能直接比“能力” | **长上下文值得，短序列可能是伪需求** |
| 动态递归深度 | 可将计算集中在难 token，并避免过度思考 | router、分歧 batch、同步、缓存管理均收费 | 对 always-loop 常更优；对单遍 dense 未必更快 | **第二阶段值得**：先做第二遍选择性，不急于深路由 |

**参数共享的适用边界：**如果模型很小、词表 embedding 已占大头，只共享少量中间层对总显存收益有限；如果目标是延长上下文，KV cache 可能比权重更早成为瓶颈；如果目标是数学推理而权重下载/存储受限，中层 loop 才最有吸引力。**【推断】**

### 5.2 latent 迭代、离散 CoT 与训练奖励

| 方案 | 主要成本 | 主要收益 | 主要风险 | 单卡建议 |
|---|---|---|---|---|
| 离散 CoT | 多 token 解码，文本 KV 增长，延迟高 | 可读、可监督、可复用成熟 SFT/RL | 冗长、暴露无效推理、token 预算大 | 保留为强基线，不能因“latent 更先进”而删除 |
| Coconut 式连续 thought | 多个串行 latent 前向；课程训练复杂 | 不在词表上离散化，可探索非文本状态 | 无课程易失效；难解释；少 token≠少 FLOP | 作为研究分支，不作首个工程方案 |
| Depth loop | 同 token 多圈共享块计算 | 参数固定而有效深度增加，便于早停 | 停滞、漂移、过思考、KV 多份 | 主推 2 圈，再扫 4 圈 |
| FBT 顶层反馈 | 每 token 小融合开销，多 pass 训练 | 低结构改动、保留标准 LM/KV | 跨步误差积累，深度外推不稳 | 适合与 depth loop 做独立对照 |

**latent 步数没有通用最优值。** Huginn 展示可变测试深度，Parcae 则显示收益按饱和曲线衰减且训练深度限制外推；TaH 显示从 2 增至 3、4 的收益递减，AlwaysThink 甚至退化（Geiping 等，2025；Prairie 等，2026a；Fu 等，2026）。因此默认搜索 `R={1,2,4}`，只有训练时见过更深轨迹且第 4 圈仍有稳定增益才试 8；几十圈不是单卡起点。**【综合＋推断】**

**reward 的选择：**普通预训练/SFT 先用 next-token loss，并对每个 loop 的输出施加适当监督；过早引入过程奖励会增加信用分配与调参自由度。进行可验证结果 RL 时，terminal-only GRPO 与多圈计算存在结构错配，RLTT 的逐圈 log-probability 加权提供了直接小模型证据。这里的“过程”是 latent trajectory credit，不需要人工给每圈写一个可读 CoT 标签（Williams、Tureci，2026）。

### 5.3 时间与 layer loop 的计算预算分配

固定附加计算时，本报告建议按以下顺序分配：**难 token 的第二遍 > 所有 token 的更多圈 > 为了“看起来在思考”而增加 latent 占位符。** 中层共享保留输入/输出专用层，通常比全栈反复施加同一映射更稳；token 选择性则避免把预算浪费在已经确定的 token 上。**【综合＋推断】**

时间 loop 更适合跨 token 携带非语言化状态，layer loop 更适合在当前 token 内加深变换；二者可组合，但首轮实验不要同时打开所有自由度。推荐先比较：`dense`、`middle-loop×2`、`middle-loop×4`、`FBT`、`dense＋显式 CoT`，并统一可训练数据与后训练配方。


## 六、正交组合：值得投入什么，不能假设什么

### 6.1 首选组合：中层 loop＋选择性第二遍＋KV 共享＋逐圈监督

这四项分别作用于权重存储、计算分配、运行显存和优化稳定性，确实正交；但**正交不等于收益可相加**。建议按顺序启用：

1. 静态 `middle-loop×2` 先证明同有效深度下有任务收益；
2. 加 decider，只让少数 token 进入第二遍，检验是否保持收益并减少过思考；
3. 只有在长上下文或 batch 受 KV 限制时，加入跨圈 KV 共享；
4. 用逐圈 loss、随机深度或 shortcut consistency 修复因前三项产生的训练问题。

一个核心矛盾是：BeNice! 通过更 contractive 的残差动力学促进跨圈 KV 兼容，而深度 reasoning 又要求后续圈不能只是复制前一圈。如果共享训练把状态压成完全不动点，KV 好共享了，新增推理也可能消失。因此应同时报告 **KV 可共享率、每圈表示增量、最终准确率**，不能只报显存下降（Prairie 等，2026b）。**【综合＋推断】**

### 6.2 Looped-MoE：解决表达力，但放到第二阶段

共享 dense 层每圈执行同一函数，容易限制有效深度；Looped-MoE 允许不同圈选中不同专家，以路由分歧恢复部分“非共享”表达力（Lee 等，2026）。它与中层共享、动态深度可以组合，却引入专家权重常驻、路由通信/排序、负载均衡和低批量 kernel 效率问题。对单卡而言，除非已有稳定 MoE 代码，否则先用少量 **loop-specific LoRA/调制向量**做更便宜的“非严格共享”对照。**【推断】**

### 6.3 FBT＋depth loop：真正的时间×深度组合

FBT 在解码步之间反馈顶层状态，depth loop 在当前 token 内重复共享块；两者可以串联，让反馈状态获得新的深度预算。合理实验是 `FBT only`、`middle-loop only`、二者组合及同推理 FLOP dense 四组，而不是直接宣称互补。风险是跨 token 误差经多圈放大，以及训练 pass 数与推理循环数同时成为超参数（Wang 等，2026）。**【推断】**

### 6.4 RLTT 放在最后

轨迹奖励只优化已有的多圈策略，不能挽救一个静态 loop 就无收益或训练发散的底座。正确顺序是：静态架构有效→SFT 后仍有效→terminal GRPO 出现终端信用瓶颈→再比较 RLTT。否则“RLTT 优于 GRPO”也可能只是让昂贵架构略少亏一点。**【推断】**

## 七、负结果与陷阱

### 7.1 Loop 坍塌不是单一现象

- **表示停滞**：相邻圈 hidden state 余弦相似度接近 1、更新范数快速缩小；后续圈近乎恒等映射。它可能利于 KV 共享，却不利于新增推理。
- **深度外推漂移**：训练只见过 2 圈，测试 4/8 圈后误差积累。FBT 的消融表明，仅训练两圈会在更深反馈时发散，少量三圈批次可形成更稳定吸引子（Wang 等，2026）。
- **latent overthinking**：第一圈已答对，后续圈把预测改错。TaH 的 AlwaysThink 退化是直接证据，不能只监控最终平均准确率，应统计“早圈对→晚圈错”和反向修正两种翻转（Fu 等，2026）。
- **退出门坍塌**：训练初期全部退到最浅或最深，随后学不到难度分配。最新训练配方把 warmup 与 KL 正则用于缓解早期 exit gate collapse，说明门控本身就是优化问题，不是免费附加件（Marchenko 等，2026）。

建议每圈记录：验证 loss、任务准确率、`||h(r+1)-h(r)||`、相邻圈余弦、logits 的 JS 距离、答案翻转矩阵和各圈梯度范数。只看最终 loss 无法区分“稳定收敛”与“停止计算”。**【推断】**

### 7.2 早停的常见假节省

1. **全部圈都跑完，再选最佳圈**：能研究 oracle 上限，不能宣称节省推理成本。
2. **用真实标签决定哪些 token 重算**：oracle 只提供上界；可部署 decider 必须在无标签条件下复现收益。
3. **平均深度下降但墙钟上升**：batch 内不同 token/序列退出造成同步、重排和 kernel launch；必须报告固定硬件上的 batch=1 与 serving batch 两套数据。
4. **只报估算 FLOP**：MoR 类选择性注意力和缓存需要专用实现；理论稀疏不等于 GPU 稀疏收益。
5. **以生成 token 数代替延迟**：latent loop 可减少文本长度，却增加每个位置的串行计算。

### 7.3 公平比较与工程陷阱

- **训练账不全**：随机深度、弹性轨迹、多圈 loss 会增加每步成本；截断反传降低激活和反向图成本，但改变实际深度分布。Parcae 的消融表明反向深度采样方式会改变训练深度分布，不能把它当纯粹无影响的省显存开关（Prairie 等，2026a）。
- **PPL 与推理能力背离**：Saunshi 等的 12⊗2 在数学上赢、PPL 上输，LoopFormer 也未全面追平 dense。研究结论必须按任务给出，不用单一榜单替代通用能力。
- **把参数存储当峰值显存**：训练时 optimizer、梯度和激活常在；推理时权重、KV、workspace 共同决定峰值。共享权重只直接解决其中一项。
- **量化和误差累积**：共享块的同一量化误差会跨圈重复作用，不能直接把 dense 的低 bit 结论搬来。
- **忠实性误判**：理论上 loop 可模拟某些 CoT 计算，不表示训练后的 hidden state 含可读、稳定且忠实的推理链。 latent trace 与最终答案更一致，也不等于可审计性优于文本 CoT。
- **The Flexibility Trap 的定位**：它发现 dLLM 会利用任意顺序绕开高不确定 token，导致探索覆盖过早收缩（Ni 等，2026）。这与 loop gate 过早退出只有机制类比，既不是 recurrent-depth 的反例，也不是其边界条件的直接测量；本报告将其列为**间接警示**，不纳入架构效果排名。

## 八、开放问题

1. **同系统成本下到底谁赢？** 现有工作分别匹配参数、token、训练 FLOP 或推理 FLOP，仍缺同数据配方、同硬件、同峰值显存和同延迟的系统帕累托图。
2. **loop 学到的是搜索、纠错，还是重复平滑？** 需要跨圈探针、干预和答案翻转证据，而非仅凭有效深度或理论可模拟性推断“隐式推理”。
3. **稳定固定点与持续推理能否兼得？** 收缩有利于稳定与 KV 共享，过强则停滞；是否存在任务依赖的最优谱半径/更新幅度仍未知。
4. **无 oracle 的难度信号是什么？** 熵、margin、表示变化、lookahead 改善和 decider 预测可能分别对应自信、变化或真实可修正性，需统一比较。
5. **跨圈 KV 应共享什么？** 首圈、末圈、低秩摘要或跨圈 latent attention 哪种最好，以及共享后哪些任务损失最大，仍缺统一结论。
6. **测试时深度能否可靠外推？** 随机深度与稳定化能改善，但训练深度上限、数据多样性和推理任务之间的关系尚未解决。
7. **小模型何时需要 MoE 而非轻量调制？** loop-specific LoRA、专家路由和完全独立层之间，还缺同去重参数、同激活参数与同延迟的对比。


## 九、实验建议：基线、消融、指标与风险

### 9.1 统一实验协议

先用短上下文和小 batch 完成冒烟测试，再扩大模型、数据与序列；优先约 0.6B–1.7B，资源允许时扩到 2.6B/3.5B。架构性结论尽量使用相同初始化、数据顺序、tokenizer、训练 token 和后训练配方；关键小实验至少两个随机种子。混合精度、梯度检查点、8-bit optimizer 等只作为工程手段，并记录是否改变结果。QLoRA 可用于后训练冒烟，但若新 loop 结构本身没有充分训练，不应据此判定架构无效。

所有运行同时保存：**去重参数、每 token 激活参数、有效深度、训练 tokens、估算训练/推理 FLOP、峰值显存、KV MB/token、samples/s、batch=1 解码延迟、固定 serving batch 吞吐、TTFT**。质量至少覆盖验证 PPL、通用常识和数学/代码，不用单一 GSM8K 决定架构。

### 实验一（P0）：静态中层 loop 是否值得

- **配置**：以同一 dense 底座构造 `dense-shallow`（同去重参数）、`dense-deep`（同有效深度/推理 FLOP）、`middle-loop×2`；×2 有收益再加 ×4。保留独立 embedding、首尾层和输出头。
- **基线**：除上述两组外，增加同训练 FLOP dense——通过调整训练 token 数匹配——以及全块循环，区分“中层归纳偏置”与“单纯重复层”。
- **消融**：全块/中层；`R=1/2/4`；固定深度/随机深度；只末圈 loss/逐圈 loss；输入重注入；Parcae 式稳定化一次只加入一种。
- **指标**：质量—训练 FLOP 曲线、质量—实测延迟曲线、PPL 与数学/代码准确率、每圈更新范数和答案翻转、训练/推理峰值显存。
- **预期风险**：PPL 变差而数学变好，或所有指标都不赢。若 ×2 在同有效深度、同数据下无收益，且你也无权重的实际瓶颈，就停止加圈，而不是直接上 8/16 圈。

### 实验二（P1）：困难 token 选择性第二遍

- **配置**：在实验一最优 ×2 模型或 Qwen3-0.6B/1.7B 类开源底座上训练轻量 decider；先只允许第二遍，避免深路由。
- **基线**：标准单遍、全部 token 两遍、固定比例随机重算、基于熵/margin 的阈值、学习式 TaH；oracle 重算只作上界。学习门与随机门必须在**相同实测平均深度**下比较。
- **消融**：token/序列级路由；有/无深度 LoRA；最终 token 选择性监督/全 token 全深度监督；不同退出正则与 warmup。
- **指标**：准确率、平均深度、跳过率、早对晚错/早错晚对、batch=1 与 batch  serving 的延迟和吞吐、decider 开销、峰值显存。
- **预期风险**：门全塌到 1 或 2、使用标签泄漏、平均深度低但 kernel 更慢。若学习门不赢同深度随机门或简单熵门，就删除复杂 router。

### 实验三（P1/P2）：跨圈 KV 共享是否解决真实瓶颈

- **配置**：基于两圈模型比较每圈独立 KV、首圈 KV 复用、BeNice! 式末圈广播＋首圈残差校正；另设 GQA/CLA 等非循环缓存基线。短上下文不 cache-bound 时降为 P2。
- **消融**：随机深度预训练开/关；末圈广播有/无校正；共享＋KV 量化；共享＋GQA/CLA；不同上下文长度与 batch。
- **指标**：PPL、长文检索与长文推理质量、KV MB/token、最大可容 batch/上下文、cache hit rate、p90 TTFT、端到端吞吐；同步记录每圈表示增量，检查是否以 loop 坍塌换取共享。
- **预期风险**：直接共享造成质量崩坏，或校正训练把状态压成不动点。若共享后准确率下降且 GQA/量化已更便宜地解决显存问题，就不坚持跨圈共享。

### 实验四（P2）：FBT 时间反馈与 depth loop 的独立及组合收益

- **配置**：同一 0.6B–1B 级底座比较 dense、FBT、middle-loop×2、FBT＋middle-loop×2。FBT 先复现 scheduled multi-pass，再测试少量更深 pass 是否改善外推。
- **基线/消融**：同训练 token 与同训练 FLOP dense；无反馈；只训练两圈/混入三圈；有/无 gated fusion；组合组必须另给同推理 FLOP dense。
- **指标**：验证 loss、数学/代码生成、指令任务、输出 token 数、每 token 解码延迟、总任务延迟、跨步状态范数和深度外推曲线。
- **预期风险**：teacher forcing 训练与自回归推理不一致、反馈状态范数增长、组合只增加调参空间。若 FBT 单独特性未复现，不进入组合。

### 实验五（P3）：轨迹奖励是否在 RL 阶段真正有用

- **配置**：仅在实验一/二的 SFT 后模型仍有稳定多圈收益时进行；可从 Ouro-1.4B-Thinking 或自有小 loop 模型开始，2.6B 仅在吞吐可接受时扩展。
- **基线**：SFT 无 RL、terminal/final-iteration GRPO、RLTT；使用相同问题、rollout 数、最大生成长度与推理圈数。
- **消融**：RLTT 的 uniform/progressive/exit-probability 权重；训练圈数与测试圈数；数学训练后非数学迁移。
- **指标**：MATH/AIME 等数学质量、非数学迁移、输出长度、每次更新墙钟、最终任务总延迟、各圈准确率和退出分布。
- **预期风险**：单卡 RL rollout 吞吐成为主瓶颈、 reward hacking、种子方差大。若 terminal GRPO 没有表现出信用问题，或 RLTT 增益被额外延迟抵消，就不把轨迹 RL 作为主线。

## 十、小模型 loop 研究路线图

### 先做什么

1. **跑通并 profile dense**：确定你真正受权重、KV、训练显存还是延迟限制；保存四组公平基线所需配置。
2. **做实验一的两圈中层共享**：这是成本最低、可解释性最强的架构问题。先证明“第二圈有新增有效计算”，再谈复杂 loop。
3. **做实验二的选择性第二遍**：目标同时设为保持/提高质量与减少过思考；只有实测平均深度和延迟也改善，才称为效率收益。

### 后做什么

4. **按瓶颈选择实验三或四**：长上下文/并发先 KV；通用 token 效率和跨步状态先 FBT。不要同时开局。
5. **底座稳定后再做 RLTT**：它属于后训练信用分配，不是架构搜救工具。
6. **最后再考虑 Looped-MoE 或 >4 圈**：只有证据指向“共享函数表达力不足”或“第 4 圈仍稳定增益”时才升级。

### 哪些是坑

- 用公开模型不同训练量的榜单证明 loop 架构优越；
- 用最佳圈回溯选择冒充在线早停；
- 只报 FLOP、跳过率或文本 token 数，不报实测延迟；
- 只看最终准确率，不看早对晚错、跨圈更新与 PPL；
- 在未 cache-bound 的短序列上做复杂 KV 共享；
- 同时加入随机深度、截断反传、逐圈 loss、稳定化和动态路由，导致无法归因；
- 在单卡上为了复现“深 loop”牺牲数据量，最后把数据不足误当架构结论。

**最终建议：把“两圈中层 loop＋困难 token 可选第二遍”作为主线，把 KV 共享作为系统瓶颈触发模块，把 FBT 作为独立备选，把 RLTT 与 MoE 留作后续。** 若两圈静态架构在公平基线下不赢，最合理的研究动作是诊断和停止，而不是继续叠 loop。对这张 5070 Ti，真正值得追求的不是最大循环深度，而是能清楚归因、完整实测、可复现的质量—显存—延迟帕累托改进。**【推断】**

## 参考文献

1. Dehghani, Mostafa; Gouws, Stephan; Vinyals, Oriol; Uszkoreit, Jakob; Kaiser, Łukasz. **Universal Transformers**. 2019. ICLR 2019；arXiv:1807.03819. https://arxiv.org/abs/1807.03819
2. Sun, Yutao; Dong, Li; Zhu, Yi; Huang, Shaohan; Wang, Wenhui; Ma, Shuming; Zhang, Quanlu; Wang, Jianyong; Wei, Furu. **You Only Cache Once: Decoder-Decoder Architectures for Language Models**. 2024. NeurIPS 2024；arXiv:2405.05254. https://arxiv.org/abs/2405.05254
3. Brandon, William; Mishra, Mayank; Nrusimha, Aniruddha; Panda, Rameswar; Ragan-Kelley, Jonathan. **Reducing Transformer Key-Value Cache Size with Cross-Layer Attention**. 2024. arXiv:2405.12981. https://arxiv.org/abs/2405.12981
4. Hao, Shibo; Sukhbaatar, Sainbayar; Su, DiJia; Li, Xian; Hu, Zhiting; Weston, Jason; Tian, Yuandong. **Training Large Language Models to Reason in a Continuous Latent Space**. 2024. arXiv:2412.06769. https://arxiv.org/abs/2412.06769
5. Saunshi, Nikunj; Dikkala, Nishanth; Li, Zhiyuan; Kumar, Sanjiv; Reddi, Sashank J. **Reasoning with Latent Thoughts: On the Power of Looped Transformers**. 2025. ICLR 2025；arXiv:2502.17416. https://arxiv.org/abs/2502.17416
6. Geiping, Jonas; McLeish, Sean; Jain, Neel; Kirchenbauer, John; Singh, Siddharth; Bartoldson, Brian R.; Kailkhura, Bhavya; Bhatele, Abhinav; Goldstein, Tom. **Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach**. 2025. arXiv:2502.05171. https://arxiv.org/abs/2502.05171
7. Bae, Sangmin; Kim, Yujin; Bayat, Reza; Kim, Sungnyun; Ha, Jiyoun; Schuster, Tal; Fisch, Adam; Harutyunyan, Hrayr; Ji, Ziwei; Courville, Aaron; Yun, Se-Young. **Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation**. 2025. NeurIPS 2025；arXiv:2507.10524. https://arxiv.org/abs/2507.10524
8. Zhu, Rui-Jie; Wang, Zixuan; Hua, Kai; Zhang, Tianyu; Li, Ziniu; Que, Haoran; Wei, Boyi; Wen, Zixin; Yin, Fan; Xing, He; 等. **Scaling Latent Reasoning via Looped Language Models**. 2025. arXiv:2510.25741. https://arxiv.org/abs/2510.25741
9. Williams, Jonathan; Tureci, Esin. **Prioritize the Process, Not Just the Outcome: Rewarding Latent Thought Trajectories Improves Reasoning in Looped Language Models**. 2026. ICML 2026；arXiv:2602.10520. https://arxiv.org/abs/2602.10520
10. Jeddi, Ahmadreza; Ciccone, Marco; Taati, Babak. **LoopFormer: Elastic-Depth Looped Transformers for Latent Reasoning via Shortcut Modulation**. 2026. ICLR 2026；arXiv:2602.11451. https://arxiv.org/abs/2602.11451
11. Fu, Tianyu; You, Yichen; Chen, Zekai; Dai, Guohao; Yang, Huazhong; Wang, Yu. **Think-at-Hard: Dynamic Looped Transformers for Improved Reasoning**. 2026. ICML 2026；arXiv:2511.08577. https://arxiv.org/abs/2511.08577
12. Prairie, Hayden; Novack, Zachary; Berg-Kirkpatrick, Taylor; Fu, Daniel Y. **Parcae: Scaling Laws For Stable Looped Language Models**. 2026a. arXiv:2604.12946. https://arxiv.org/abs/2604.12946
13. Lee, Ryan; Biloki, Jacob; Hu, Edward J.; May, Jonathan. **Sparse Layers are Critical to Scaling Looped Language Models**. 2026. arXiv:2605.09165. https://arxiv.org/abs/2605.09165
14. Wang, Xi; Cai, Ziyang; Zhan, Zheng; Dong, Harry; Fan, Ying; de Rosa, Gustavo; Pearce, Tim; Langford, John. **Full-bandwidth Transformer**. 2026. arXiv:2608.08888. https://arxiv.org/abs/2608.08888
15. Prairie, Hayden; Ryan, Jacob M.; Berg-Kirkpatrick, Taylor; Fu, Daniel Y. **BeNice! Closing Looping's Inference-Memory Gap via KV-Sharing**. 2026b. arXiv:2610.31633. https://arxiv.org/abs/2610.31633
16. Ni, Zanlin; Wang, Shenzhi; Yue, Yang; Yu, Tianyu; Zhao, Weilin; Hua, Yeguo; Chen, Tianyi; Song, Jun; Yu, Cheng; Zheng, Bo; Huang, Gao. **The Flexibility Trap: Rethinking the Value of Arbitrary Order in Diffusion Language Models**. 2026. arXiv:2601.15165. https://arxiv.org/abs/2601.15165
17. Marchenko, Andrei; Bezrukov, Viacheslav; Kashurin, Oleg; Fedorova, Inessa; Bocharov, Dmitry; Shakhvalieva, Yuliana; Tikhonova, Maria; Ternovskii, Valerii. **Closing the Loop: Practical Training Recipes for Looped Language Models**. 2026. arXiv:2610.00673. https://arxiv.org/abs/2610.00673
