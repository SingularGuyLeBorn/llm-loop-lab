# 随机 loop 次数（passes）后训练

来源：`https://chat.deepseek.com/share/jjv1h9gvqm7k9w5zlm` 里「loop 会对后训练有什么新的要求」，
对应 Zhou et al., *Learning to Compute Is Not Learning to Retain or Reuse in Looped Transformers*
(arXiv:2610.19768, 2026-10) 的 Jitter-8：训练时在 horizon 附近随机化循环次数，能在更长循环上保住精度。

## 为什么改测 passes，而不是 depth

前置检查（`RESEARCH_NOTES.md` §3.5）：

| 配置 | GSM8K-100 |
|---|---|
| soup2 depth 8 | 62% |
| soup2 depth 12 | 63% |
| soup2 depth 16 | 62% |

训练只见过 depth 8，外推到 16 不掉点。**层轴没有 overthinking 失效模式**，随机深度训练没有要修复的目标。
Recurloop 还有第二条 loop 轴：`passes`（时间轴，带 decode feedback）。训练固定 passes=2。

## 零训练扫描结果（2026-12-05 15:45）

| 模型 | p=1 | p=2（训练值） | p=3 |
|---|---|---|---|
| base | 待补（50 题） | 52% | 49% |
| soup2 | **8%** | **62%** | 运行中 |

- **p=3 平坦**（base -3pp，n=100 噪声内）：没有"增加 loop 导致过思考"的失效模式。
- **p=1 对 soup2 崩溃 -54pp**：输出变长、重复，50 题耗时约 13 分钟。这是唯一确认的失效模式，
  方向是**更少的 pass**，不是更多。
- base 的 p=1 复核（50 题）用来判断这是 SFT 放大出来的依赖，还是预训练就存在。

**passes=1 解码 bug**：官方 `ParallelKV.step` 在单 pass 时把空的 `h[:-1]` split 成
`[0,1,d]` 放进 `previous`，下一步 stack 崩溃。已修 `recurloop/reference.py`（仅当
`h.shape[0] > 1` 时填充 `previous`）；训练前向不受影响。单测：
`src/llm_lab/eval/analysis/test_parallelkv_p1.py`。

## 实验

同一份 stage3 CoT 数据、LoRA r=16、lr=1e-4、60 步、seed 20261205、depth 8；仅改 passes 采样：

| arm | passes | 目的 |
|---|---|---|
| `ctrl_p2` | 固定 2 | 匹配对照（同时校准 train_randk 与 train_synth 的优化器差异） |
| `pjit` | 每 micro-batch ~ U{1,2} | 修 p=1，同时保留 p=2 |

**为什么是 U{1,2} 而不是 U{1,2,3}**：p=3 已经平坦，把 1/3 训练预算花在它上面只会稀释
p=2 的保留；文献的 Jitter 是在"训练 horizon 附近"抖动，我们的 horizon 是 2。

每个 adapter merge 后 soup α=0.25（项目唯一可用配方），在 GSM8K-100 上评 passes=2/1/3（depth 8）：

- passes=2：训练分布内，不能掉；
- passes=1：关键点。若 pjit 能把它从 8% 拉回接近 p=2，就是约 2 倍 decode 成本优势；
- passes=3：外推点，确认 jitter 没有把更长循环弄坏。

## 预先写死的判据

1. **成功**：`pjit` 的 p=1 ≥ `ctrl_p2` 的 p=1 + 25pp，且 p=2 掉 ≤5pt。
2. **部分成功**：p=1 明显回升（≥15pp）但 p=2 掉 5–8pt；结论是效率/精度权衡，不是免费收益。
3. **失败**：p=1 回升 <10pp，或 p=2 掉 >8pt。
4. 若三个点全在 ±3pt 噪声带内，结论是"该规模/60 步下不可检测"，不硬讲故事。

n=100/点，95% CI 约 ±10pp；只能排除大效应。若 pjit 有 ≥15pt 信号，再扩到 200/400 题。

## 成本与队列位置

- 训练：ctrl ~8 min，pjit ~8 min；评测：p=2 ~11 min、p=3 ~15 min、p=1 在退化时 ~26 min。
- 队列顺序：`format_queue` → **本实验** → `holdout_queue`（严格 400–599）→ `stage34_queue`
  → `confirm600_queue` → `broad_eval` → MiniCPM pipeline。GPU 严格串行。
- 本实验等 `FORMAT DONE`，结束后写 `PJIT DONE`；`holdout_queue.py` 已改成等这个 marker。

## 运行

```powershell
python src\midtrain\train_randk.py --model models\base\Recurloop\Recurloop-766M `
  --data data\synthesis\generated\gen_stage3_cot.jsonl `
  --output_dir runs\legacy_2026-12-05\midtrain\loop_pjit\pjit\adapter `
  --pos_mode all --kmin 8 --kmax 8 --passes_min 1 --passes_max 2 --max_steps 60

python scripts\loop_passjitter_queue.py   # 等 FORMAT DONE 后自动跑
```

日志：`runs/logs/loop_pjit.log`；结果：`runs/eval_results/pjit_*_p{1,2,3}.json`。
