# Stage 3 Synthetic Math Data — Report

Date: 2026-12-05
Target model: Recurloop 766M (LoRA r=8, lr=2e-5, 15 steps, explicit-equation CoT, `max_length=320`)
Generator: `E:\llm-research\data\synthesis\generate_stage3.py` (deterministic Python, seeded RNG, **no LLM, no GPU, no downloads**)

## Files created

| File | Purpose |
|---|---|
| `E:\llm-research\data\synthesis\templates_stage3.json` | 30 new problem families (question/steps/answer expression/constraints) |
| `E:\llm-research\data\synthesis\generate_stage3.py` | Deterministic instantiator (fixed seed 20261205) |
| `E:\llm-research\data\synthesis\verify_stage3.py` | Independent text-level arithmetic verifier |
| `E:\llm-research\data\synthesis\generated\gen_stage3_cot.jsonl` | 6412 unique CoT rows |
| `E:\llm-research\data\synthesis\STAGE3_REPORT.md` | This report |

No existing file was modified or overwritten.

## Format

Every row is `{"text": ...}` plus bookkeeping fields (`question`, `answer`, `family`, `gold`, `type`, `steps_count`).
The `question` field is present because `leak_check.py` reads `r["question"]`; without it the leakage
test would compare empty strings.

```
Question: <question>
Let me solve step by step.
Step 1: <equation>
...
The answer is <number>.
```

All numbers are integers by construction (no floating point anywhere); every intermediate value is produced by the
same Python expression that renders the step text.

## Totals

- Rows written: **6412**
- Unique `text`: **6412** (dedup by exact `text`; generation rejects collisions, so dedup is a no-op)
- Unique questions: 6412
- Families: **30**
- Steps per row: 2–5 (2: 1096, 3: 2016, 4: 2420, 5: 880)
- Text length: mean 433.5 chars / 90.8 words; max 702 chars / 132 words (comfortably below `max_length=320` tokens)
- Answer magnitude: all |answer| ≤ 100000 (largest observed ~ 45k)

Per-family counts:

| # | Family | Category | Count | Answer verification |
|---|---|---|---|---|
| 1 | `chain_money_earn_spend` | multi-step chain | 220 | running balance `s+a-b+c-d`, exact int |
| 2 | `chain_inventory_restock_sell` | multi-step chain | 220 | ledger `s+a-b+c-d`, exact int |
| 3 | `chain_reading_remaining` | multi-step chain | 220 | read `a+(a+d1)+w`; left `T-read` |
| 4 | `chain_temperature_swings` | multi-step chain | 220 | signed sum `t0+r1-d1+r2-d2` |
| 5 | `compare_transfer_gap` | compare + arithmetic | 220 | after transfer `a-k`, `b+k`; gap `abs(diff)` |
| 6 | `compare_twice_plus_total` | compare + arithmetic | 220 | `B=2a+m`; total `3a+m` |
| 7 | `compare_ratio_shares` | compare + arithmetic | 220 | `T/(r1+r2)` per part; larger share `max(r)*part` |
| 8 | `compare_two_team_totals` | compare + arithmetic | 220 | two 3-score sums; margin `abs(SA-SB)` |
| 9 | `percent_discount_price` | percent / ratio | 220 | `disc=p*d/100`, `p-disc` (p multiple of 20 ⇒ exact) |
| 10 | `percent_tax_total` | percent / ratio | 220 | `tax=p*t/100`, `p+tax` |
| 11 | `percent_growth_new_value` | percent / ratio | 220 | `inc=p*g/100`, `p+inc` |
| 12 | `fraction_sold_remaining` | percent / ratio | 220 | `N=b*k`, `sold=N*a/b=a*k`, `N-sold` |
| 13 | `percent_discount_then_tax` | percent / ratio | 220 | `p=100k`; `after=p-save`; `tax=after*t/100`; check divisibility |
| 14 | `unit_length_ribbon_pieces` | unit conversion | 220 | `total=m*100+cm`; `pieces=total//L` (remainder kept) |
| 15 | `unit_weight_bags` | unit conversion | 220 | `total=kg*1000+g`; `bags=total//B` |
| 16 | `unit_time_output` | unit conversion | 220 | `mins=60h+m`; `output=r*mins` |
| 17 | `unit_money_change_cents` | unit conversion | 220 | `price=D*100+C`; `change=bill*100-price` |
| 18 | `speed_two_legs_total` | speed / work | 220 | `v1*t1+v2*t2` (rest contributes 0) |
| 19 | `speed_remaining_hours` | speed / work | 220 | `D=v1*t1+v2*t2`; `rem/v2=t2` exactly |
| 20 | `work_combined_rate` | speed / work | 220 | `(r1+r2)*t` |
| 21 | `work_remaining_hours` | speed / work | 220 | `J=r1*h+r2*t2`; `(J-done)/r2=t2` exactly |
| 22 | `multi_item_total_change` | price / average | 220 | `n1*p1+n2*p2`; `bill-cost` |
| 23 | `budget_leftover_afford` | price / average | 220 | `left=B-n*p`; `left//p` with remainder |
| 24 | `average_three_quiz_scores` | price / average | 220 | `s3=3m-s1-s2`; average `m` exactly |
| 25 | `seq_arithmetic_sum` | sequence / pattern | 220 | `last=a+(n-1)d`; `n*(a+last)/2` (always integer) |
| 26 | `seq_geometric_sum` | sequence / pattern | 36 | `a*(r^n-1)/(r-1)` |
| 27 | `seq_repeat_pattern_count` | sequence / pattern | 220 | `q,rem=divmod(N,4)`; `q + (1 if rem>=2 else 0)` |
| 28 | `mixed_paren_boxes_minus_staff` | mixed parentheses | 220 | `(a+b)*c-d` |
| 29 | `mixed_paren_shared_fund` | mixed parentheses | 220 | `(a+b)/c+e` (a,b multiples of 60; c∈{3,4,5,6}) |
| 30 | `mixed_paren_trays_snacks` | mixed parentheses | 220 | `a*(b+c)+d*e` |

(`seq_geometric_sum` is capped at 36 because its parameter space is only 6 starters × 2 ratios × 3 lengths = 36
genuinely distinct instances; padding it with duplicate text was intentionally avoided.)

## Correctness verification

`verify_stage3.py` does **not** trust the generator's stored answer. It re-parses every rendered equation and
recomputes it exactly with `fractions.Fraction`, including quotient/remainder lines (`check q*divisor+rem == dividend`),
then checks that the final `The answer is X.` equals the last step's result and the stored `gold`.

```
[verify] rows=6412 step-lines-checked=22320 errors=0
```

One real bug was caught by this verifier during development: in family 13 the intermediate reduced price was not
always divisible by 100, so the tax was truncated (e.g. `525 * 10 / 100 = 52` instead of 52.5). The family now
carries the constraint `(after * t) % 100 == 0`; all 220 rows of that family are exact.

## Leakage check (raw output)

Command:

```powershell
$env:PYTHONIOENCODING='utf-8'; & 'E:\llm-research\envs\recurloop\Scripts\python.exe' `
  'E:\llm-research\data\synthesis\leak_check.py' `
  --input 'E:\llm-research\data\synthesis\generated\gen_stage3_cot.jsonl'
```

(`leak_check.py` takes `--input`, not a positional path.)

```
[leak] benchmark questions loaded: 2358; gram index: 56939
[leak] checked 6412 generated items; rejected 0
[leak] PASS: zero benchmark leakage detected
```

`rejected 0` against GSM8K + MATH500 + HumanEvalPlus + MBPPPlus (2358 non-empty benchmark questions loaded by the
checker; 3 benchmark rows have empty questions and are skipped by its loader).

## Samples

Sample 1 (`chain_money_earn_spend`, 5 steps):

```
Question: Maya starts the week with 97 dollars. On Monday Maya earns 9 dollars delivering groceries. On Tuesday Maya spends 6 dollars on bus fare and lunch. On Wednesday Maya earns 28 dollars helping a neighbor move. On Thursday Maya spends 16 dollars on a used book. How many dollars does Maya have left at the end of Thursday?
Let me solve step by step.
Step 1: Maya starts with 97 dollars.
Step 2: After earning 9 dollars on Monday: 97 + 9 = 106 dollars.
Step 3: After spending 6 dollars on Tuesday: 106 - 6 = 100 dollars.
Step 4: After earning 28 dollars on Wednesday: 100 + 28 = 128 dollars.
Step 5: After spending 16 dollars on Thursday: 128 - 16 = 112 dollars.
The answer is 112.
```

Sample 2 (`seq_arithmetic_sum`, 3 steps):

```
Question: A sequence starts with 18 and each term is 8 larger than the term before it. What is the sum of the first 10 terms?
Let me solve step by step.
Step 1: The last of the 10 terms is 18 + (10 - 1) * 8 = 90.
Step 2: For an arithmetic sequence the sum is the number of terms times the average of the first and last terms: 10 * (18 + 90) / 2.
Step 3: Compute: 10 * 108 / 2 = 540.
The answer is 540.
```

## Design notes / coverage of weak areas

- Multi-step add/sub chains (3–5 steps, mid-course conditions): families 1–4.
- Compare-then-arithmetic (who has more, margin, ratio share, combined total): families 5–8.
- Fractions / ratios / percents (discount, tax, growth, fraction sold, discount-then-tax): families 9–13.
- Unit conversion (length, weight, time, money): families 14–17.
- Speed–time–distance and work rates (two legs, remaining time, combined output, remaining hours): families 18–21.
- Multi-item totals, change, budget, averages: families 22–24.
- Sequences and repeating patterns: families 25–27.
- Two-step mixed arithmetic with implied parentheses: families 28–30.

All families are structurally new relative to `templates_math_gsm.json`, `templates_math_symbolic.json`,
`templates_code.json` and `templates_stage2.json` (different scenarios, different step decompositions, different
answer expressions), and the 30 families are mutually distinct by construction.
