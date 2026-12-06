# Loop 后训练目标验证（随机位置监督 / 随机 loop 深度）

> **状态（2026-12-05 15:00）：暂停，不要直接启动 5-arm 矩阵。**
> soup2 在 depth 8/12/16 = 62/63/62%，层轴没有 overthinking 失效模式，
> 随机深度训练没有要修复的目标；随机位置监督在标准全位置 next-token loss
> 下也基本冗余。当前只保留**时间轴 passes** 的验证：
> `src/llm_lab/midtrain/README_loop_pjit.md` 与 `scripts/queues/loop_passjitter_queue.py`。
> 本文件保留为最初的实验设计记录。

来源：`https://chat.deepseek.com/share/jjv1h9gvqm7k9w5zlm` 中「loop 会对后训练有什么新的要求」，
对应 Zhou et al., *Learning to Compute Is Not Learning to Retain or Reuse in Looped Transformers*
(arXiv:2610.19768, 2026-10)。

## 1. 论文结论（原始设定：合成 Mealy 机）

- 只在**最后一个位置**监督（final-only）：训练 loop 32 时 100%，loop 64 只剩 **22.3%**。
- 每个样本**随机选一个位置**监督（sampled-prefix）：loop 64 保留 **99.8%**，且每个样本仍只监督一个位置。
- **随机化训练 loop 数**（Jitter-8，R=H+U{0..8}）：在匹配期望预算下，loop 64 从 30.0% 提到 **85.6%**。
- 截断梯度（progressive training）**没有**帮助。

## 2. 我们的适配（Recurloop-766M，因果 LM）

原始论文的“position”是序列中的 token 位置，“loop”是共享块重复次数。Recurloop 的
`depth` 就是 core iterations（层轴 loop），`passes` 是时间轴 loop。我们把目标映射为：

| 论文 | 我们 |
|---|---|
| final-only（只监督最后位置） | `pos_mode=final`：只监督最后 8 个 token（答案句） |
| all-prefix（监督所有位置） | `pos_mode=all`：标准 next-token loss |
| sampled-prefix（每样本随机 1 个位置） | `pos_mode=random`：从**解答区**（问题之后）随机抽 16 个位置；比论文的 1 个位置密，原因是我们的训练步数只有 60，1 个位置/样本的梯度方差过大 |
| Jitter-8（随机 exit） | `--kmin 1 --kmax 8`：每个 micro-batch 抽 depth ~ U{1..8} |

所有 arm 固定：stage3 CoT 数据（6,412 行，已 leak-check）、LoRA r=16、lr=1e-4、
60 步、grad accum 8、max_length 320、seed 20261205。每个 adapter 合并后 soup α=0.25
（项目里唯一能用的配方），在 GSM8K-100 上评 depth 8 与 16（训练从不超过 8）。

## 3. 实验矩阵（2×2 + final-only 对照）

| arm | 监督位置 | 训练 depth | 目的 |
|---|---|---|---|
| `all_fixed` | 全部 token | 8 | 基线（≈ stage3-a） |
| `final_fixed` | 最后 8 token | 8 | 论文的 final-only，预期深层掉点最多 |
| `random_fixed` | 解答区随机 16 | 8 | 只改位置覆盖 |
| `all_jitter8` | 全部 token | U{1..8} | 只改 exit 分布（原 randk） |
| `random_jitter8` | 解答区随机 16 | U{1..8} | 两者结合，预期最好 |

## 4. 预先写死的预测（避免事后讲故事）

1. `final_fixed` 在 depth 16 的掉点 ≥ `all_fixed`（保留最差）。
2. `random_fixed` 在 depth 16 ≥ `all_fixed`，且 depth 8 不明显更差。
3. `all_jitter8` 在 depth 16 ≥ `all_fixed`。
4. `random_jitter8` 在 depth 16 最好；若它不赢 `random_fixed`，则“exit 抖动”在真实 LM 上没有迁移。
5. 若所有 arm 的 depth 16 都在 ±3pt 内（n=100 的噪声带），结论是**该机制在 766M/60 步规模上不可检测**，不要硬讲故事。

## 5. 判据与统计

- n=100/arm，95% CI 约 ±10pp；这是**探索性**实验，只能排除大效应，不能证明小效应。
- 先看方向一致性（depth 16 vs 8 的 within-arm Δ），再看跨 arm 排序。
- 若出现 ≥8pt 的跨 arm 差异，再用 200 题复核；否则进入下一阶段（per-visit 调制 / RLTT）。

## 6. 运行

```powershell
# 训练单个 arm
python src\midtrain\train_randk.py --model models\base\Recurloop\Recurloop-766M `
  --data data\synthesis\generated\gen_stage3_cot.jsonl `
  --output_dir runs\legacy_2026-12-05\midtrain\loop_objective\random_fixed\adapter `
  --pos_mode random --pos_samples 16 --kmin 8 --kmax 8 --max_steps 60

# 队列：等 broad eval 结束后自动跑 5 个 arm + 10 次评测
python scripts\loop_obj_queue.py
```

日志：`runs/logs/loop_obj.log`；结果：`runs/eval_results/loopobj_*_d{8,16}.json`。
