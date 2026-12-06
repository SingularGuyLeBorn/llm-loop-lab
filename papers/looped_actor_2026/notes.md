# Reading notes — Looped Actor (arXiv:2609.37432)

> Liquid AI researchers, submitted 2026-09-29. Official code: `repos/LoopedActor/`.

## One-line summary

An RL actor is a **weight-tied Transformer core applied repeatedly to a latent**,
refining it toward a fixed point; a **policy-KL halting rule** lets each state
choose how many loops to run. Matches or beats an untied baseline with **16x the
parameters** on 22 tasks across 6 environments.

## Mechanism (the part relevant to us)

- **FPRM core** (from `fprm_2026/`): one shared block, repeated input injection,
  fixed-point update between applications. Pre-norm + residual scaling fix the
  depth-induced signal-propagation problem.
- **Halting rule**: stop when consecutive policy readouts agree,
  `KL(pi_i || pi_{i-1}) < halt_kl`. This is *state-adaptive*, not a global
  `steps` flag.
- **Differentiable fixed-length scan**: halted examples are frozen inside the
  scan, so the same rule is active in rollouts and in the loss, and gradients
  flow through exactly the iterations that were executed. This is the key
  engineering trick — no masked-iteration mismatch between train and eval.
- Three controlled arms:

  | arm | actor | params | compute per decision |
  |---|---|---|---|
  | `looped` | one core, up to 16 applications, KL halting | 1x | adaptive, <=16 |
  | `iso_flops` | 16 untied cores stacked, no halting | 16x | fixed 16 |
  | `iso_param` | core applied once | 1x | fixed 1 |

## Main empirical claims

- Matched or exceeded the 16x-parameter untied baseline; largest gains where
  action selection needs **multi-step planning**.
- On Boxoban, loop count grows with the number of remaining pushes, and future
  optimal pushes become increasingly predictable from the latent over
  successive loops — i.e. the adaptive budget is *structured*, not noise.
- Complexity-theoretic motivation: there exist MDPs where a state-adaptive
  policy gets optimal return with asymptotically less expected computation
  than any optimal fixed-runtime policy.

## Why we keep it in this workspace

Our Stage-5 / E1 results are about exactly this axis:

- We found `soup2` collapses at `passes=1` (8% vs 62% at `p=2`) — a fixed-pass
  failure mode. A learned halting rule would avoid asking for one pass on a
  state that needs several.
- Our Stage-5 Recurloop depth sweep (d=2/4/6/8, p=2) and E0 depth reuse gave
  flat / negative results — consistent with "depth alone is not the lever;
  *where* you stop and *how* signal propagates is".
- Their `iso_flops` arm is the clean control we have been approximating with
  dense/unrolled comparisons (LoopTitan looped vs unrolled).

## Concrete things to try (porting notes)

1. Replace our fixed `--passes` with a readout-difference stop:
   `KL(p_i || p_{i-1}) < eps` using the LM head distribution on the last token.
2. Add a differentiable fixed-length scan around `loop_arch` forward so
   halting participates in the loss (their `models/fprm.py` is the reference).
3. Add `pre-norm + residual scaling` to our looped block before revisiting
   depth-saturation experiments (from the FPRM paper).
4. Log *per-example loop count* in `public_eval`; correlate with answer
   correctness and with remaining reasoning steps, as their Boxoban analysis
   does.

## Caveats

- It is an **RL policy** on puzzles / manipulation, not a 1.3B language model.
  No downloadable 1.3B LM checkpoint ships with the paper.
- Implementation is **JAX / Flax 0.12.8, JAX 0.10.2, Python 3.11** (our env is
  PyTorch 2.11 + transformers 4.57) — porting required.
- Reported runs used a single H100/B200; our target is a 5070 Ti 16 GB, so
  scale down accordingly.
