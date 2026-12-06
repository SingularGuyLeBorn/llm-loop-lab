# Third-party notices

The source code in this repository is MIT-licensed (see `LICENSE`). The
weights, datasets and upstream code that this toolkit operates on are NOT
covered by that license:

| Asset | Location | Upstream | License |
|---|---|---|---|
| Recurloop checkpoints | `models/base/Recurloop/` | `Recurloop` repo | see upstream |
| MiniCPM family | `models/base/openbmb/` | `openbmb/*` | see each model card |
| Ouro | `models/base/ByteDance/Ouro/` | `ByteDance/Ouro-*` | see model card |
| LoopTitan | `models/base/NaturalScale/LoopTitan/` | `NaturalScale/*` | see model card |
| LFM3-1.7B-Looped | `models/base/vaultpls/LFM3/` | `vaultpls/LFM3-1.7B-Looped` | lfm1.0 |
| LFM3-1.7B-Base | `models/base/liquidai/LFM3/` | `LiquidAI/LFM3-1.7B-Base` | lfm1.0 |
| HRM / Huginn | `models/base/sapientinc/`, `models/base/tomg-group-umd/` | upstream cards | see cards |
| GSM8K / MATH500 / HumanEval+ / MBPP+ | `data/benches/` | upstream datasets | see cards |
| Official eval code | `repos/Recurloop/`, `repos/LoopTitan/` | upstream repos | see upstream |

`vaultpls/LFM3-1.7B-Looped` is a community training-free depth-loop derivative
of `LiquidAI/LFM3-1.7B-Base` (layers 8-11 run twice, 24 -> 28 layers). The
`<vendor>` segment in `models/base/<vendor>/<series>/<model>` denotes the
Hugging Face repository owner who published the weights, not the architecture
author. See `configs/registry.yaml:model_provenance`.
