# MATH500 答案格式对齐实验

## 问题

`RESULTS.md`：MATH500-100 base 36%，soup2 29%（-7pp）。但两个模型都只在
stage-3 CoT 上训练，数据固定以 `The answer is X.` 结尾；MATH500 官方 4-shot
prompt 是 Minerva 风格（`Problem:` / `Solution:` / `Final Answer: The final
answer is $X$. I hope it is correct.`），`MathJudge` 又只认 `\boxed{}` 或
那条完整大写 Minerva 句子。因此 29% 可能主要是**判分抽不到答案**，不是推理退化。

`src/llm_lab/eval/analysis/diag_math500_format.py` 用官方 prompt/stop/budget 生成 15 题，
同时记录 `judge_ok` 与宽松抽取 `loose_ok`；`src/llm_lab/eval/analysis/diag_summary.py`
打印 2×2 表和 judge-miss 例子。

## 干预

`src/llm_lab/data/make_format_mix.py` 把同一段 CoT 改写成两种格式，50/50：

| format | text |
|---|---|
| `gsm8k` | `Question: ...\n<CoT>\nThe answer is X.` |
| `minerva` | `Problem:\n...\n\nSolution: <CoT>\nFinal Answer: The final answer is \boxed{X}. I hope it is correct.` |

用 seeded shuffle 对半分，**不能按行号奇偶分**：stage3/stage4 交替拼接时，
奇偶分层会让格式与数据源完全混淆（stage3 全 Minerva、stage4 全 GSM8K）。

## 数据检查（已完成）

- `leak_check.py`：stage3 formatmix 6,412 行、stage34 formatmix 15,272 行，
  对 2,358 道官方 bench 题均为 **0 命中**。
- 随机抽 300 行（150 Minerva + 150 GSM8K）用官方 `MathJudge` /
  `numeric_answer` 判分：**300/300 可判为正确**，说明改写没有破坏答案。
- token 长度：p99 = 213，max = 229（`max_length=320` 不截断）。

## 实验臂

| arm | 数据 | 目的 |
|---|---|---|
| `format_mix` | stage3 only (6,412) | 只改格式，隔离格式伪影 |
| `stage34_formatmix` | stage3 + stage4 math (15,272) | 格式 + MATH500 技能数据 |

两臂同配方：LoRA r=16、lr=1e-4、60 步、max_length 320、seed 20261205，
merge 后 soup α=0.25。评测 GSM8K-100 与 MATH500-100（depth 8, passes 2）。

## 预注册判据

1. 若 `format_mix` 的 MATH500 ≥ 36% 且 GSM8K ≥ 56%，格式伪影成立，且格式
   条件化没有牺牲 GSM8K；这是双 bench 的真实修复。
2. 若 MATH500 仍 ≤ 32%，格式不是主因；转向 stage34 / 数据质量。
3. 若 GSM8K 掉 ≥ 5pt，格式混合伤害了 GSM8K 的 in-context 格式跟随，方案失败。
4. 所有结论以官方 `public_eval` 为准；n=100，只能排除大效应，超过 5pp 的差异
   才值得扩到 200/600。

## 运行链

```
MULTIBENCH DONE
  -> passes_sweep (base/soup2 x passes 1/3)
  -> diag_math500 (15 x base/soup2)
  -> format_queue (stage3 formatmix train + GSM8K/MATH500)
  -> holdout_queue (GSM8K items 400-599, base/soup2)
  -> stage34_queue (stage34 formatmix train + GSM8K/MATH500)
  -> confirm600_queue (GSM8K items 600-999, 600/arm)
  -> broad_eval
```

日志：`runs/logs/format.log`、`stage34.log`、`diag_math500.log`。
结果：`runs/eval_results/formatmixed_*.json`、`stage34fmt_*.json`。
