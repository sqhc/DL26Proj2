# 8-epoch SFT pair (2026-12-07)

Both runs used the frozen `Qwen/Qwen2.5-0.5B-Instruct` base, revision
`7ae557604adf67be50417f59c2c2f167def9a775`, q/v LoRA rank 8 / alpha 16
(`540672` trainable parameters), seed 42, 1,800 official training rows,
batch 8, accumulation 1, and `max_length=160`. Validation used the shared
official prompt/parser, one greedy completion per row, batch 8, and
`max_new_tokens=128`.

| Run | Target | Valid | Correct | easy | medium | hard | multi-step first line is an equation |
|---|---|---:|---:|---:|---:|---:|---:|
| A | FINAL-only | 300/300 | 181/300 | 100/100 | 73/100 | 8/100 | 0/150 |
| B | trace equations + FINAL | 300/300 | 297/300 | 100/100 | 98/100 | 99/100 | 150/150 |
| prior 1-epoch answer-only, 128-token re-eval | FINAL-only | 300/300 | 158/300 | 98/100 | 56/100 | 4/100 | 0/150 |

| Expression family | A | B | prior 1-epoch |
|---|---:|---:|---:|
| `a+b*c` (50) | 24/50 | 50/50 | 10/50 |
| `(a-b)*c` (50) | 7/50 | 50/50 | 3/50 |
| `a*b-c` (50) | 1/50 | 49/50 | 1/50 |

Paired transitions on the same 300 validation IDs: A→B had 179 both correct,
2 correct→wrong, 118 wrong→correct, and 1 both wrong. Prior 1-epoch→B had
156 both correct, 2 correct→wrong, 141 wrong→correct, and 1 both wrong.

Artifacts and raw responses:

- A: `runs/sft8_final_20261207/` and `runs/sft8_final_20261207_validation/`
- B: `runs/sft8_trace_20261207/` and `runs/sft8_trace_20261207_validation/`
- prior adapter re-evaluation: `runs/sft_grpo900_20261204/sft_validation_128_20261207/`

Both training runs reached `global_step=1800` and saved checkpoints at
450/900/1350 plus the final adapter. The run logs show that TRL's defaults
were actually used for the scheduler: `linear` with `warmup_ratio=0.0`.
Therefore these measurements are not the requested cosine + 5% warmup
configuration and must not be labeled as that exact configuration.
