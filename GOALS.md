# 目标清单（唯一权威版）

最后更新：2026-12-05 12:45
关联文档：`RESEARCH_NOTES.md`（结论+理论+文献+统计）、`CONTEXT.md`（交接）、`docs/LOOPED_SURVEY_2026.md`（Looped Transformer 深度调研）

---

## 0. 终极目标（一句话）

> **两条主线，共用一套数据与评测：**
> 1. **能力线**：在**不泄漏官方 bench** 的前提下，把 Recurloop 小模型（尤其 766M）的**全面能力**提上去，只用 Recurloop 官方论文 Table 2 的 10 个公开 bench 评测，尽可能涨点；
> 2. **架构线**：把 loop 变成**可跨模型复用的研究变量**——在 0.5B–2B 的现成小模型（MiniCPM 全系、LFM3、Ouro、HRM 等）上做受控的 loop 改造与对照实验，产出"哪种 loop、在什么规模、对什么任务值得做"的结论与可复用工具。
>
> 两条线共用 hy4flash 合成的、可验证的蒸馏数据；详见 `docs/LOOP_RESEARCH_PLAN.md`。

---

## A. 环境与部署（已完成）

1. Python / CUDA / PyTorch / transformers / trl / peft / datasets / accelerate / huggingface_hub 全部可用。
2. Recurloop-400M / 766M / 1.3B 下载 + SHA256 校验 + 推理 / SFT / RL / eval / OPD 跑通。
3. 显存管理：RTX 5070 Ti 16GB，**严格串行**，不并发占 GPU。
4. MiniCPM5-15B Q4_K_M GGUF + llama.cpp b12973，8080 接口返回 `Paris`。

## B. 下载通道（已固化）

5. 结论：hf-mirror + **32 连接、无 shuffle、part-mb 8** 可字节精确；96 连接 + shuffle 会坏字节。
6. 多队列并发会 IncompleteRead；最多 2 条下载线，按 root PID 递归清理。
7. API 返回 308，必须 `curl.exe -sL`。

## C. 模型下载（进行中）

8. 文本：Recurloop ×3、Ouro ×4、HRM-Text-1B、LFM3-1.7B-Looped、huginn-0125、LoopTitan 4 个 release。
9. MiniCPM 文本全系：4-0.5B、5-1B、5-1B-Base、1B-sft、S-1B-sft、5-2B、2B-sft/dpo/128k、3-4B、4-8B、4.1-8B、5-15B-A2.5B、MoE-8x2B。
10. MiniCPM 多模态全系：V-4.7-1B、V-4.6、V-4.6-Thinking、OCR-1.0、OCR-Jev、V-2、V-4、V-2_6、Llama3-V-2_5、o-2_6、V-4_5、o-4_5、V-4.7-35B-A3B。
11. 每个权重文件 SHA256 字节校验；`pytorch_model.bin` 仓库需 `torch.load` 才能转 loop（未验证）。

## D. 流水线要求

12. 每个模型跑通：推理 / SFT / RL(GRPO+GSPO) / eval(官方 bench) / OPD。
13. 自动化：用户睡觉期间持续推进，不等待确认；逐项记录 GPU 显存与日志。

---

## E. 终极目标细则（最高优先级）

### E.1 数据合成 / 蒸馏

14. 用 hy4flash 当老师，为 **2B 以下小模型** 合成蒸馏数据；硬盘允许就尽量多做。
15. 目标模型：Recurloop 系列优先，其次 MiniCPM loop 化版本。
16. 数据必须**确定性可验证**：答案由代码算出并独立复算，代码断言实际执行。
17. 数据随阶段迭代：stage-1 SFT / stage-2 RL / stage-3 MOPD / stage-4 MATH+代码覆盖。
    - stage-3：30 个原创家族 / 6,412 行（已交付，rejected 0）
    - stage-4：30–38 个家族 / ≥8,000 行（subagent 进行中）

### E.2 全面能力升级，不针对性刷榜

18. 只用 Recurloop 论文 Table 2 的 10 个公开 bench：

| # | task | 数据 | 状态 |
|---|---|---|---|
| 1 | gsm8k | openai/gsm8k | ✅ 已缓存 |
| 2 | math500 | HuggingFaceH4/MATH-500 | ✅ 已缓存 |
| 3 | humanevalplus | evalplus/humanevalplus | ✅ 已缓存（需 docker 评分） |
| 4 | mbppplus | evalplus/mbppplus | ✅ 已缓存（需 docker 评分） |
| 5 | gsm_symbolic | apple/GSM-Symbolic | ⬜ 待预取 |
| 6 | arc_challenge | allenai/ai2_arc | ⬜ 待预取 |
| 7 | hellaswag | allenai/hellaswag | ⬜ 待预取 |
| 8 | winogrande | allenai/winogrande | ⬜ 待预取 |
| 9 | openbookqa | allenai/openbookqa | ⬜ 待预取 |
| 10 | bbh | lukaemon/bbh（多子集） | ⬜ 待预取 |

19. "涨点"必须同时满足：官方 `public_eval` 原始输出 + 足够样本量（≥476/臂才有 80% 功效）+ 至少 2–3 个 bench 同向 + 固定随机种子可复现。

### E.3 防泄漏（最高红线，已用实验定标）

20. 用户原始设想是"不改变题意、换变量名/换顺序"来改写 bench 题。
21. **实测结论：这属于泄漏，不能采用。** 取 8 道 GSM8K 真题做人名/动物/地点替换 + 问句前置（数字不动、答案不变），用我们的 `leak_check.py` 检查：

```
[leak] checked 8 generated items; rejected 7
[leak] REJECT (ngram_jaccard=0.38 / 0.71 / 0.58 / 0.72 / 0.78 / 0.64)
[leak] REJECT (exact)
exit=2
```

对照：30 个原创家族 6,412 行 → `rejected 0 / PASS`。

22. 因此执行**更严格**的标准：
    - 只把 bench 的**题型/技能清单**当目录；
    - 用原创模板重新实例化（新实体、新结构、新数字、独立校验）；
    - 静态检查：归一化精确匹配 = 0、5-gram Jaccard < 0.30、最长公共 token 串 < 10；
    - 动态检查：在**全新 held-out 官方题**上对比基线与微调（`shard 1/2, limit 400`）。
23. 改写原题会让涨点无法归因、且属于单 bench 定向刷榜，与 E.2 的"全面能力"直接冲突。

### E.4 迭代闭环

24. 合成数据 → SFT/OPD → 官方 bench → 对比基线 → 再优化；每轮记录涨点与显著性。
25. 允许派 subagent（`opencode/deepseek-v4.1-flash-free`，200k 上下文）写模板/算法/数据。

### E.5 算法多样性

26. 两种 MOPD：policy-gradient（teacher−student logprob gap）与 TopK reverse-KL（带偏置修正）；OPD-KL 作为第三种。
27. RL 必须包含 GSPO（序列级 ratio，clip 3e-4/4e-4），不能只有 GRPO。
28. 训练全程 LoRA。

### E.6 推理加速

29. 试 MTP / DFlash / DSpark，测 TPS；**不许造假加速比**。
30. 当前负结果：未训练草稿头 accepted_len=1.0，无加速（14.01 / 14.19 / 7.01 / 7.18 TPS）。需按 EAGLE/Medusa 训练草稿头后重测。

---

## F. Loop 研究框架（2026-12-05 新增，基于深度调研）

> 研究对象**不只 Recurloop**。完整实验清单（E0–E10、判据、成本、产出）见 `docs/LOOP_RESEARCH_PLAN.md`；文献细节见 `docs/LOOPED_SURVEY_2026.md`。

### F.0 可改造的候选模型

| 模型 | 规模 | 改造难度 | 首选实验 |
|---|---|---|---|
| MiniCPM5-1B | 1B，llama 24 层 | ★ 最低 | middle-loop 转换、随机深度、per-visit 调制 |
| MiniCPM4-0.5B | 0.5B，24 层自定义 | ★★ | 大网格、选择性第二遍、FBT |
| Recurloop-400M/766M/1.3B | 0.4–1.3B，组合 loop | ★ 已跑通 | time 轴 passes、RLTT、KV 共享 |
| Ouro-1.4B/-Thinking | 1.4B，稠密 looped | ★ | RLTT 复现、坍缩诊断 |
| LFM3-1.7B-Looped | 1.7B，hybrid attention | ★★ | 跨架构诊断 |
| LoopTitan Looped/Unrolled | 1.3B，MoE 88 专家 | ★ | iso-depth / iso-FLOP 对照 |
| Huginn-0125 | 3.5B | ★★★ 仅推理 | 边界参照 |
| HRM-Text-1B | 1B，分层循环 | ★★ | 另一种递归范式 |

### F.1 三种 loop 必须分开记账

| 维度 | 含义 | 代表工作 | 我们是否测过 |
|---|---|---|---|
| **时间 loop** | 跨解码位置/latent 位置反馈状态 | Coconut 2024、FBT 2026 | ❌（`--passes` 未扫） |
| **Layer loop** | 同一组层重复执行（k⊗R） | Universal Transformer、MoR、Saunshi 2025 | ✅ core_iterations 8/12/16 |
| **组合** | latent 迭代 + 共享层 | Huginn、Ouro、LoopFormer、Parcae、TaH | 我们的模型属于此类 |

**Recurloop 的真实配置（`config.json`）**：`core_iterations=8`、`passes=2`、`decode_feedback=(passes>1)`。
→ 它同时有 layer 轴（8 圈核心块）和 time 轴（2 遍 + 顶层反馈），是**组合型**，与 Ouro/Huginn 同类。
→ 我们之前只扫了 layer 轴；**time 轴（passes 1/2/3）完全没测**。

### F.2 已测结果与文献对照

| 我们的观察 | 对应文献结论 |
|---|---|
| depth 8/12/16 = 62/63/62%，平坦 | 训练深度外推受限：Parcae 2026、FBT 2026；looped 在 PPL 上更差：Saunshi 2025 |
| LoopTitan BPB 差 −0.038% ≈ 0 | Saunshi 2025：12⊗2 数学更好但 **PPL 更差** → BPB 指标本就偏向 dense |
| 任务向量 cos=0.98 | LoRA 低秩 + 同一格式目标 → 单一方向；LoRA Soups 2025 的互补需要**技能不同**而非数据不同 |
| 未训练草稿头无加速 | 投机解码期望接受长度公式（Leviathan 2023） |

### F.3 关键文献（2024–2026）

- Saunshi et al., *Reasoning with Latent Thoughts: On the Power of Looped Transformers*, ICLR 2025 — 12⊗2 vs 24⊗1：数学赢、PPL 输
- Geiping et al., *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach*, 2025 — 随机深度训练才可外推
- Bae et al., *Mixture-of-Recursions*, NeurIPS 2025 — token 级动态深度，Middle-Cycle 最稳
- Zhu et al., *Scaling Latent Reasoning via Looped Language Models (Ouro)*, 2025 — 1.4B/2.6B，entropy-regularized exit
- Jeddi et al., *LoopFormer*, ICLR 2026 — shortcut consistency + 弹性深度
- Fu et al., *Think-at-Hard*, ICML 2026 — 93% token 跳过第二遍，仍比单遍慢
- Prairie et al., *Parcae: Scaling Laws For Stable Looped LMs*, 2026 — 140M–1.3B，稳定化 + 深度采样
- Prairie et al., *BeNice!*, 2026 — 跨圈 KV 共享，吞吐 +23.6%
- Lee et al., *Sparse Layers are Critical to Scaling Looped LMs*, 2026 — Looped-MoE 才恢复表达力
- Wang et al., *Full-bandwidth Transformer*, 2026 — 时间轴顶层反馈，1B/400B tokens
- Williams & Tureci, *RLTT: Rewarding Latent Thought Trajectories*, ICML 2026 — 逐圈信用，比 terminal GRPO +5.8%/+10.9%
- Ni et al., *The Flexibility Trap*, 2026 — diffusion 生成顺序，仅作间接警示
- Hao et al., *Coconut*, 2024；Sun et al., *YOCO*, NeurIPS 2024；Brandon et al., *CLA*, 2024 — 时间轴/缓存轴

### F.4 路线（按性价比排序，跨模型）

1. **零训练先测三条轴**：Recurloop 的 passes 1/2/3（时间轴）；MiniCPM5-1B 的推理期深度回收（不训练叠层的阴性对照）；5 个已发布 looped 模型的坍缩诊断（每圈 Δh/余弦/答案翻转）。
2. **MiniCPM5-1B middle-loop 转换**：保留首尾层，中间 12 层共享 ×2；随机深度 + 逐圈监督 + LoRA。核心产出是可复用转换工具。
3. **Per-visit 轻量调制**（FiLM / rank-4 LoRA）：用 <1% 参数替代 Looped-MoE，检验表达力能否恢复。
4. **选择性第二遍**（TaH 式 decider）：难 token 才多算，必须在同平均深度下赢随机门。
5. **RLTT 逐圈信用**：替换 terminal GSPO/MOPD，先在 Recurloop-766M 的 hard prompt 上验证。
6. **Looped-MoE / 深 loop / 跨圈 KV 共享**：最后做，显存与 kernel 成本高，且要防止"用坍缩换共享"。

---

## G. 证据快照（2026-12-05 13:15）

| 项目 | 结果 | 强度 |
|---|---|---|
| GSM8K-100 基线 | 52% | — |
| **GSM8K 全新 200 题基线（shard 1/2）** | **48.0%（96/200）** | 强（留出题） |
| **soup2 同 200 题** | **56.5%（113/200）** | **+8.5pp，p≈0.09（双侧）** |
| 其中前 100 / 后 100 的增量 | +6pp / +11pp | 方向一致 |
| soup(sftonly, α=0.25) | 61%（前 100 题） | p=0.199，未显著 |
| 双 soup α=0.25+0.25 | 62%（前 100 题） | p=0.153，未显著 |
| depth 12 / 16 | 63% / 62% | 噪声内 |
| 任务向量 cos(Δ₁,Δ₂) | **0.98** | 强（直接测量） |
| LoopTitan Looped vs Unrolled BPB | 0.970676 vs 0.971043 | 强（官方 test） |
| TPS（未训练草稿头） | 14.01 / 14.19 / 7.01 / 7.18 | 负结果 |
| 泄漏检查（原创数据 stage3） | 6,412 行 rejected 0 | 强 |
| **泄漏检查（stage4 独立复核）** | **9,670 行 rejected 0** | 强 |
| **stage4 独立复算/执行** | math errors=0，code 810/810 通过 | 强 |
| 泄漏检查（改写真题） | 8 条 rejected 7 | 强（证明改写=泄漏） |

**已确认**：+9pt 不是前 100 题的题目分布；同一批 200 题上 base 48.0% → soup2 56.5%。但 n=200 的 95%CI 仍约 ±7pp，需要 broad-eval 的 4 个 bench × 600 题来判断是"全面能力"还是"数学格式红利"。

---

## H. 实验队列（正在跑 / 已排队）

1. `tfl_queue.py`：等 Qwen2.5-1.5B 下载 → 训练无关循环机制验证（ARC/OBQA/HellaSwag × 300 × 8 配置）→ 交回 alpha
2. `alpha_sweep.ps1`：α=0.10/0.20/0.35/0.50（sftonly）
3. `multibench_math500.ps1`：MATH500 上 base / soup2 / sftonly-0.25
4. `passes_sweep.ps1`（E1）：base/soup2 × passes 1/3
5. `broad_eval.ps1`：base vs soup2 × ARC/OBQA/HellaSwag/Winogrande 各 600 题（官方协议，逐题记录）
6. `randk_queue.py`（E3a）：随机 loop 位置监督 SFT（k~U[1,8]）→ soup 0.25 → depth 8/12/16
7. `pipeline_queue.py`：RANDK 结束后串行跑 MiniCPM5-1B → MiniCPM4-0.5B 的 sft/gspo/opd/mopd(pg)/mopd(topk)/eval
8. stage-4 数据：**已完成 9,670 行 / 37 家族，独立复核 rejected 0、errors=0**
9. MiniCPM 下载队列（GPU 无关，正在抓 V-4 小文件）
10. 已预取：ARC-Challenge / HellaSwag / OpenBookQA / Winogrande 本地 parquet；GSM-Symbolic 与 BBH 待补

---

## 硬性约束与环境事实

- 下载直连需 `GLOBAL=DIRECT`（本机 DNS 返回 Clash fake-IP `198.18.x.x`）。
- Clash 只能通过命名管道 `verge-mihomo-production-...` + secret `set-your-secret` 控制；收尾恢复 `🇯🇵 日本 东京-A1-BGP优化`。
- 含中文的 `.ps1` 必须 UTF-8 BOM；命令前设 `$env:PYTHONIOENCODING='utf-8'`。
- `recurloop.runtime.load_model` 强制校验 `model.safetensors` 与 `provenance.json` 的 SHA256；合并/插值后必须重写 provenance。
- `public_eval` 会 spawn `C:\Program Files\Python310\python.exe` 子进程，**不要单独 kill**。
- 磁盘：E: 约 2.0TB 可用；GPU：RTX 5070 Ti 16GB，严格串行。
