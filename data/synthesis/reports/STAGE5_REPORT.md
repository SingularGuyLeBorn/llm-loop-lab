# Stage-5 synthesis report (new math + coding families)

Status: **done**. All artifacts are new files; no existing stage-1/2/3/4 file was modified.

## Artifacts

| File | Role |
|---|---|
| `src/llm_lab/data/generate_stage5.py` | deterministic generator (fixed seed 20261205) |
| `src/llm_lab/data/verify_stage5.py` | independent re-check (exact math recomputation + code asserts) |
| `data/synthesis/generated/gen_stage5_cot.jsonl` | 11,500 rows, 11,500 unique texts |

## Totals

- families: **34** — **27 new math** + **7 new coding** (all distinct from stage-3/stage-4)
- rows: **11,500**
- unique `text`: **11,500** (equal to row count, no duplicates)
- math rows: 10,800, code rows: 700
- every math answer is computed from sampled integers by `src/llm_lab/data/generate_stage5.py`; no model was used
- answers are integers, terminating decimals, or exact reduced fraction strings; `|answer| <= 10^6`

## Math families (27 × 400 rows)

| family | area | skill |
|---|---|---|
| crt_two_congruences | number theory | Chinese remainder theorem, two congruences |
| euler_totient | number theory | Euler totient from a prime-power factorization |
| gcd_lcm_two_numbers | number theory | recover two integers from gcd and lcm |
| stars_and_bars | combinatorics | nonnegative solutions of a sum |
| inclusion_exclusion_divisibility | combinatorics | count divisible by a or b |
| derangements | combinatorics | derangement recurrence |
| bayes_urn_reversal | probability | Bayes rule with two urns |
| conditional_non_green | probability | conditional probability with a restricted pool |
| expected_successes | probability | linearity of expectation for Bernoulli trials |
| vieta_sum_of_squares | algebra | Vieta, sum of squared roots |
| remainder_theorem_eval | algebra | remainder theorem via Horner evaluation |
| telescoping_unit_fractions | sequences | telescoping sum of 1/(k(k+1)) |
| linear_recurrence_term | sequences | second-order linear recurrence term |
| determinant_2x2 | linear algebra | 2×2 determinant |
| determinant_3x3 | linear algebra | 3×3 determinant by cofactor expansion |
| vector_dot_product | linear algebra | dot product in the plane |
| vector_length_pythagorean | geometry | exact Euclidean length from a Pythagorean triple |
| shoelace_triangle_area | geometry | triangle area by the shoelace formula |
| midpoint_coordinate_sum | geometry | midpoint coordinates |
| log_equation_solve | algebra | solve log_b(x) = k |
| exponent_equation_solve | algebra | solve b^x = N |
| am_gm_minimum | inequalities | AM-GM minimum of t + a/t |
| max_product_fixed_sum | inequalities | maximum product for a fixed sum |
| base_to_decimal | number theory | convert base-b numeral to decimal |
| decimal_to_base_digit_sum | number theory | convert decimal to base b, sum digits |
| modular_exponentiation | number theory | repeated-squaring modular power |
| geometric_series_sum | sequences | finite geometric series |

## Coding families (7 × 100 rows)

| family | skill |
|---|---|
| code_dp_stairs | dynamic programming (1-or-2 step paths) |
| code_dp_max_subarray | dynamic programming (maximum subarray) |
| code_interval_overlap_pairs | intervals (overlap counting) |
| code_sliding_window_min | sliding window minimum |
| code_bfs_grid_distance | BFS shortest path on a grid |
| code_stack_balanced_parens | stack / bracket matching |
| code_binary_search_peak | binary search on a mountain array |

Each code row is `Question:` + `Answer:` + a function + exactly three `assert`
lines; the generator executes the function and all asserts before accepting a row.

## Leak check (raw output)

Command:

```
python leak_check.py --input generated/gen_stage5_cot.jsonl
```

```
[leak] benchmark questions loaded: 2358; gram index: 56939
[leak] checked 11500 generated items; rejected 0
[leak] PASS: zero benchmark leakage detected
```

## Verifier (raw output)

Command:

```
python verify_stage5.py
```

```
[verify5] rows=11500 unique=11500 math=10800 code=700 families=34
[verify5] code rows executed ok=700 failed=0
[verify5] errors=0
[verify5] PASS
```

The verifier re-parses every `a op b = c` and `a mod b = c` relation inside each
CoT with exact fractions, re-solves the answer from the stored `params` using
formulas written separately from the generator, and re-executes the code of every
code row together with its three asserts.

## Sample (Bayes)

```
Question: In a weekend puzzle column, urn A holds 6 red and 2 blue balls and urn B holds 1 red and 3 blue balls. An urn is chosen at random and a drawn ball is red. What is the probability that urn A was chosen?
Let me solve step by step.
Step 1: The two urns are chosen with equal chance.
Step 2: Urn A holds 6 red and 2 blue balls, urn B holds 1 red and 3 blue balls.
Step 3: A red ball was drawn, so we reweight the two urns.
Step 4: Weight for urn A: 6 * 4 = 24.
Step 5: Weight for urn B: 1 * 8 = 8.
Step 6: The total weight is 24 + 8 = 32.
Step 7: So the conditional probability is 0.75.
The answer is 0.75.
```

## Row schema

Math rows carry `text`, `question`, `answer`, `family`, `category`, `difficulty`,
plus `kind="math"`, `params`, `type="math_stage5"`. Code rows carry the same
top-level fields plus `kind="code"`, `asserts`, `type="code_stage5"`. Math text
always starts with `Question: <q>\n`, contains an explicit step-by-step CoT, and
ends with `The answer is <ans>.`
