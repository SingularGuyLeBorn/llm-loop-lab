# Stage-4 synthesis report (MATH500 skills + code tasks)

Status: **done**. All artifacts are new files; no existing stage-1/2/3 file was modified.

## Artifacts

| File | Role |
|---|---|
| `data/synthesis/templates/templates_stage4.json` | 37 family definitions (28 math, 9 code) |
| `src/llm_lab/data/generate_stage4.py` | deterministic generator, fixed seed 20261205 |
| `data/synthesis/generated/gen_stage4_cot.jsonl` | 9670 rows, 9670 unique texts |
| `src/llm_lab/data/verify_stage4.py` | independent re-check (CoT arithmetic + code asserts) |

## Totals

- families: **37** (within the 30-38 target)
- rows: **9670**
- unique `text`: **9670** (equal to row count, no duplicates)
- math rows: 8860, code rows: 810
- every answer comes from Python arithmetic over the sampled integers, no LLM answers
- answers are integers or terminating decimals with `|answer| <= 10^6`

## Families and skills

| family | kind | skill | rows |
|---|---|---|---|
| sys2_sum_diff | math | system of two linear equations from sum and difference | 320 |
| sys2_ticket_revenue | math | two-by-two linear system from count and revenue | 320 |
| quad_factor_integer_roots | math | quadratic equation with integer roots | 320 |
| quad_vertex_max_height | math | vertex of a downward parabola | 320 |
| inequality_compound_count | math | compound linear inequality and integer counting | 320 |
| abs_equation_solutions | math | absolute value equation | 320 |
| log_exp_simplify | math | exponent and logarithm simplification | 320 |
| piecewise_compose | math | piecewise function composition | 320 |
| seq_insert_arith_means | math | arithmetic sequence common difference | 320 |
| seq_sum_first_n_odds | math | sum of the first n odd numbers | 320 |
| comb_committee_mixed | math | combinations with a mixed group constraint | 320 |
| perm_office_slate | math | permutations with distinct roles | 320 |
| prob_exact_successes | math | classical probability with equally likely binary outcomes | 320 |
| expect_uniform_payout | math | expected value of a uniform discrete payout | 320 |
| gcd_lcm_find_other | math | gcd and lcm product relation | 320 |
| mod_linear_congruence | math | linear congruence modulo a prime | 320 |
| factorial_prime_exponent | math | prime exponent in a factorial | 320 |
| divisor_count_factorized | math | divisor count from prime factorization | 300 |
| units_digit_power_cycle | math | units digit of a large power via cycles | 320 |
| geo_right_triangle_area | math | area of a right triangle | 320 |
| geo_circle_circumference | math | circumference of a circle with 3.14 | 320 |
| geo_rectangle_perimeter_ratio | math | rectangle dimensions from perimeter and side ratio | 320 |
| geo_pythagorean_hypotenuse | math | Pythagorean theorem | 240 |
| geo_similar_area_scale | math | area scaling in similar figures | 320 |
| geo_coordinate_distance | math | distance between two coordinate points | 320 |
| rate_round_trip_average | math | average speed over equal distances | 320 |
| percent_compound_interest_2y | math | compound interest over two years | 320 |
| percent_reverse_discount | math | reverse percentage after a discount | 320 |
| code_unique_in_order | code | list deduplication preserving order | 90 |
| code_merge_intervals | code | interval merging | 90 |
| code_count_case_digits | code | string character counting | 90 |
| code_group_by_parity | code | grouping into a dictionary | 90 |
| code_sliding_window_max | code | sliding window maximum | 90 |
| code_first_at_least | code | binary search lower bound | 90 |
| code_factorial_recursive | code | simple recursion (factorial) | 90 |
| code_fib_recursive | code | simple recursion (Fibonacci) | 90 |
| code_transpose_matrix | code | matrix transpose | 90 |

`geo_pythagorean_hypotenuse` and `divisor_count_factorized` are lower because their
parameter spaces are finite (8 scaled triples x 30 scales; ordered prime-power
exponents); the top-up pass gave the remaining quota to the other families.

## Leak check (raw output)

Command:

```
& $py 'E:\llm-research\data\synthesis\leak_check.py' --input 'E:\llm-research\data\synthesis\generated\gen_stage4_cot.jsonl'
```

```
[leak] benchmark questions loaded: 2358; gram index: 56939
[leak] checked 9670 generated items; rejected 0
[leak] PASS: zero benchmark leakage detected
```

## Verifier (raw output)

Command:

```
& $py 'E:\llm-research\data\synthesis\verify_stage4.py'
```

```
[verify] rows=9670 unique=9670 math=8860 code=810 families=37
[verify] code rows executed ok=810 failed=0
[verify] errors=0
[verify] PASS
```

The verifier re-parses every `a op b = c` and `a mod b = c` inside each CoT with
exact fractions, re-solves the answer from the stored parameters using formulas
written separately from the generator, and re-executes the function plus its
three assertions for every code row.

## Samples

Math (probability):

```
Question: Each of 6 babies is equally likely to be a boy or a girl, and a boy counts as a success. What is the probability that exactly 6 of the 6 trials succeed? Write the probability as a decimal.
Let me solve step by step.
Step 1: Exactly 6 successes can occur in 1 of the outcome strings.
Step 2: All 64 outcome strings are equally likely.
Step 3: So the probability is 1 / 64 = 0.015625.
The answer is 0.015625.
```

Code (dedupe preserving order):

```
Question: Return a new list with each value kept once, in order of first appearance.
Answer:
def unique_in_order(values):
    seen = set()
    result = []
    for item in values:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result

assert unique_in_order([2, 5, 7, 3, 7, 2]) == [2, 5, 7, 3]
assert unique_in_order([8, 3, 2, 7, 3, 0, 0, 5, 2, 0, 9]) == [8, 3, 2, 7, 0, 5, 9]
assert unique_in_order([2, 2, 3, 9]) == [2, 3, 9]
```

## Notes

- Math text follows the fixed format `Question: ... / Let me solve step by step. /
  Step k: ... / The answer is <number>.`
- Code rows use the existing project code style (`Question:` + `Answer:` + function
  + three executed assertions), matching `gen_code.jsonl` rather than the numeric
  CoT template.
- No bench question text, names or ordering was reused; only the skill taxonomy
  guided the design.
