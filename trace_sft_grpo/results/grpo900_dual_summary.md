# Project 2: dual 900-step run summary

Date: 2026-12-04. Code checkpoint: `597d9bc` (`proj2/sft_grpo.py`).

All runs use `Qwen/Qwen2.5-0.5B-Instruct`, seed 42, q/v LoRA with rank 8 and alpha 16 (540,672 trainable parameters), frozen base weights, and the official GRPO settings: 2 completions per microbatch, gradient accumulation 4, group size 4, learning rate `2e-5`, temperature `0.9`, KL beta `0.02`, and 64 completion tokens.

| Run | Steps | Validation overall | easy | medium | hard | valid |
|---|---:|---:|---:|---:|---:|---:|
| SFT-only, one completion-only epoch over 1,800 train rows | 225 | 158/300 (52.67%) | 98/100 | 56/100 | 4/100 | 300/300 |
| Official pure GRPO from frozen base | 900 | 151/300 (50.33%) | 98/100 | 49/100 | 4/100 | 300/300 |
| Same adapter after SFT, then official GRPO | 900 | 155/300 (51.67%) | 98/100 | 51/100 | 6/100 | 300/300 |

The SFT label check on a real TRL 0.18.1 sample showed all 70 prompt labels masked to `-100`; the seven supervised completion tokens decode to `FINAL: 14<|im_end|>\n`. The warm-start GRPO trainer retained one `default` adapter, kept 540,672 trainable parameters, and used `ref_model=None` with TRL's `PeftModel.disable_adapter()` forward for the frozen-base KL reference.

Final-step, finite-value, parameter-budget, train/validation ID, validation-order, adapter tensor, and checkpoint-load checks passed. Raw logs, histories, configs, adapters, responses, metrics, and commands are under:

- `runs/official_grpo900_20261204/`
- `runs/sft_grpo900_20261204/`

No test inference, Kaggle submission, seed study, or extra experiment was run.
