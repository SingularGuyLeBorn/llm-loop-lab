# Mid-Training (`src/llm_lab/midtrain/`)

Mid-training / continual adaptation stage bridging pretrained base models and post-training alignment:
- **Random-depth & Passes-jitter (`train_randk.py`)**: Trains looped models across varying loop counts (e.g. `U{1,2}` or `U{1,2,3}`) to eliminate temporal-loop collapse when `passes=1`.
- **Loop-objective & Middle-loop conversion**: Continued mid-training to convert standard transformer checkpoints into recurrent/looped architectures (see `runs/legacy_2026-12-05/midtrain/` for archived `loop_pjit` and `loop_objective` checkpoints).
