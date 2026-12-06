# 训练无关循环（Training-Free Looped Transformers）探索

来源：Chen, Li, Liang, Lao, Liu. *Training-Free Looped Transformers.* arXiv:2605.23872 (2026-05)。
用户 2026-12-05 提供深度对话，指定先验证这条「零训练成本」的 loop 切口。

## 1. 方法（严格按论文）

冻结权重，在推理时把**中间连续 n 层**当作一个算子 `g = L_b ∘ … ∘ L_a`，用阻尼 Euler 子步替代一次大更新：

```
x_{k+1} = x_k + (1/K) * (g(x_k) - x_k)      # K 个子步，步长 1/K
x_1     = β * g(x_0) + (1-β) * x_K          # 锚定到原单步输出
```

- `K=1, β=1` 必须**逐位等于**原模型（已数值验证：max|Δlogit| = 0.0）。
- 论文默认：n=4、K=3、block-mode（稠密模型）；MoE 用 layer-mode 防路由抖动。
- 论文警告：**naive 循环**（步长 1）几乎必然掉点，K≥4 会崩；n≥6 窗口出现悬崖。
- 论文结论：增益集中在**知识型选择题**（MMLU-Pro/GPQA/ARC），<1B 模型增益较小（+0.2~+0.6pp），失败集中在 sub-3B 蒸馏模型。

## 2. 我们的实验设置

- 模型：`openbmb/MiniCPM5-1B`（llama 24 层，dense，bf16）。
- 数据：`public_eval._load_cases` 的**原始 mc 用例**（同样的 25-shot ARC 提示词、同样的 acc_norm），本地 parquet 离线加载（`bench_shim.py`）。
  - **注意**：这是官方 bench 数据集，但不是 Recurloop 的官方成绩；用于机制验证，不写进能力线结论。
- bench：ARC-Challenge 200 / HellaSwag 200 / OpenBookQA 200。
- 配置（11 个）：

| 名称 | n | center | K | β | 说明 |
|---|---|---|---|---|---|
| base | 0 | — | 1 | 1 | 原模型 |
| n4_K1_b100 | 4 | 0.40 | 1 | 1 | 窗口无操作的等价性对照 |
| n4_naive2 | 4 | 0.40 | 2 | 0 | 论文的负对照（naive） |
| n4_K2_b0 | 4 | 0.40 | 2 | 0 | 纯阻尼 |
| n4_K2_b50 | 4 | 0.40 | 2 | 0.5 | 阻尼 + 锚定 |
| n4_K3_b50 | 4 | 0.40 | 3 | 0.5 | 论文默认附近 |
| n4_K4_b50 | 4 | 0.40 | 4 | 0.5 | 更多子步 |
| n3_K3_b50 | 3 | 0.40 | 3 | 0.5 | 更窄窗口 |
| n6_K3_b50 | 6 | 0.40 | 3 | 0.5 | 论文说的悬崖区 |
| n4_K3_b50_e | 4 | 0.25 | 3 | 0.5 | 窗口提前（<1B 的建议区） |
| n4_K3_b50_l | 4 | 0.58 | 3 | 0.5 | 窗口靠后 |

## 3. 判据（事先写死，避免事后讲故事）

1. **实现正确性**：`n4_K1_b100` 与原模型输出逐位一致（已验证 max|Δ|=0.0）。
2. **naive 会掉**：`n4_naive2` < base，否则说明我们的 wrapper 与论文机制不一致。
3. **阻尼有效**：若存在某配置在 **至少 2/3 个 bench** 上 ≥ base + 0.5pp，且没有单 bench 掉 >1pp，则「训练无关循环可用」成立。
4. **窗口/深度规律**：n=6 应差于 n=3/4；K=4 不应优于 K=3。
5. 若所有配置都在噪声内（±0.5pp，n=200 时约 ±3.5pp 的 95%CI），则结论是**在 1B 稠密模型上不成立**，需要训练侧适配（随机深度/逐圈监督），转入 E3。

> 统计提醒：n=200 时 1pp 的差异远小于抽样误差；本实验只能排除「大幅增益」和「大幅崩溃」，不能证明 +0.3pp 级别的效应。真正的效应量需要 n≥2000 或换更敏感的知识型 bench。

## 4. 运行

```powershell
$env:HF_HUB_OFFLINE='1'
python src/llm_lab/pretrain/training_free_loop/run_tfl.py `
  --model models/base/openbmb/MiniCPM-5/MiniCPM5-1B `
  --tasks arc_challenge,hellaswag,openbookqa --limit 200 `
  --configs all --out runs/legacy_2026-12-05/pretrain/training_free_loop/results_minicpm5.json
```

队列：`scripts/tfl_queue.py` 等 `ALL CONFIRM DONE` 后运行，结束后自动把 GPU 交回 `alpha_sweep.ps1`。

## 5. 已知风险

- 论文的增益主要在 4B/30B；1B 可能全平。这正是我们要验证的边界。
- 25-shot ARC 上下文约 1000 token，4 个选项 × 11 配置 × 200 题 ≈ 8800 次前向，需 ~30–40 min。
- 与 Recurloop 的官方成绩不可直接比较（不同模型、不同评测器）。
