# Reading notes — FPRM (arXiv:2606.18206)

> Submitted 2026-06-16. This is the core that Looped Actor reuses
> (`repos/LoopedActor/models/fprm.py`, `ogbench/utils/fprm.py`).

## One-line summary

Deep looped Transformers suffer a depth-induced signal-propagation problem when
halting is postponed. **Pre-norm + residual scaling** fixes it; on top of that,
a **fixed-point convergence criterion** becomes an end-to-end halting mechanism
(FPRM) that adapts compute to task difficulty — with a simpler architecture
than prior hierarchical-looping state of the art.

## Key ideas

- Weight-tied core iterated on a latent; no hierarchical loop schedule needed.
- Pre-norm and residual scaling stabilize signal propagation through many
  iterations (the depth problem is a *propagation* problem, not a capacity one).
- Fixed-point convergence used as the halting signal: stop when the iterated
  state stops moving, rather than after a fixed iteration count.
- Evaluated on sudoku, maze, state-tracking and ARC-AGI.

## Relevance to this workspace

- Our fixed-pass sweep (`p=1/2/3`) treats depth as a hyperparameter; FPRM says
  the stop should be a function of the state. This is the principled upgrade
  path for our `passes` experiments.
- Explains why simply adding layers/iterations (our E0 depth reuse, Stage-5
  d=2/4/6/8) can be flat: without propagation fixes, deeper loops degrade.
- Pre-norm + residual scaling is a cheap, testable change to
  `src/llm_lab/pretrain/loop_arch/` before re-running depth sweeps.

## Follow-up

- Compare `fixed-point halting` vs `policy-KL halting` (Looped Actor) on the
  same GSM8K slice; the latter is cheaper to compute from an LM head.
- Re-run `run_e2_collapse_diag` with residual scaling enabled and check whether
  the time-axis `p1->p2` pulse refinement still appears.
