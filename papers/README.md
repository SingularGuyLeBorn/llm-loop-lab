# Paper shelf

Primary sources for the loop / depth-recurrence research line. PDFs are stored
locally so the workspace stays reproducible offline; metadata is in
`configs/registry.yaml:papers`.

| Paper | Date | Why it is here | Local files |
|---|---|---|---|
| **Looped Actor: Depth-Recurrent Reasoning Models for Reinforcement Learning** | 2026-09-29 | Policy-KL halting: each state chooses its own loop count; weight-tied core iterated to a fixed point. Direct reference for our `passes` / early-exit work. | `looped_actor_2026/` |
| **Fixed-Point Reasoners: Stable and Adaptive Deep Looped Transformers** | 2026-06-16 | The FPRM core used by Looped Actor: pre-norm + residual scaling for signal propagation, fixed-point convergence as end-to-end halting. | `fprm_2026/` |

Official code for Looped Actor is cloned at `repos/LoopedActor/`
(upstream: <https://github.com/camail-official/LoopedActor>).

Reading notes: `looped_actor_2026/notes.md`, `fprm_2026/notes.md`.
