# SFT schedule comparison

Both schedules use the frozen `Qwen/Qwen2.5-0.5B-Instruct` revision
`7ae557604adf67be50417f59c2c2f167def9a775`, q/v LoRA rank 8 / alpha 16
(`540672` trainable parameters), seed 42, 1,800 official training rows,
8 epochs (`global_step=1800`), batch 8, accumulation 1, learning rate
`2e-4`, `max_length=160`, and checkpoints every 450 steps. Validation uses
the shared official prompt/parser, one greedy completion per row, batch 8,
and `max_new_tokens=128`.

| Schedule | Target | Valid | Correct | easy | medium | hard | multi-step first line equation |
|---|---|---:|---:|---:|---:|---:|---:|
| linear, warmup 0 | FINAL-only | 300/300 | 181/300 | 100/100 | 73/100 | 8/100 | 0/150 |
| linear, warmup 0 | trace + FINAL | 300/300 | 297/300 | 100/100 | 98/100 | 99/100 | 150/150 |
| cosine, warmup 5% | FINAL-only | 300/300 | 181/300 | 99/100 | 71/100 | 11/100 | 0/150 |
| cosine, warmup 5% | trace + FINAL | 300/300 | 298/300 | 100/100 | 98/100 | 100/100 | 150/150 |

| Expression family (50 each) | linear A | cosine A | linear B | cosine B |
|---|---:|---:|---:|---:|
| `a+b*c` | 24/50 | 21/50 | 50/50 | 50/50 |
| `(a-b)*c` | 7/50 | 10/50 | 50/50 | 50/50 |
| `a*b-c` | 1/50 | 1/50 | 49/50 | 50/50 |

The exact cosine runs recorded `trainer.args.lr_scheduler_type=cosine` and
`warmup_ratio=0.05` in both `config.json` and `stats.json`. Their logged LR
was first `8.88888888888889e-06`, peaked at `0.0001999972998023366`, and
ended at `1.6876306598856417e-10`. The preserved linear runs logged first and
peak `0.00019955555555555558` and ended at `1.1111111111111112e-07`.

Paired transitions: linear A→cosine A had 175 both correct, 6 correct→wrong,
6 wrong→correct, 113 both wrong. Linear B→cosine B had 297 both correct,
0 correct→wrong, 1 wrong→correct, 2 both wrong. Within the exact cosine
pair, A→B had 179 both correct, 2 correct→wrong, 119 wrong→correct, and 0
both wrong.

Artifacts:

- Linear A/B: `runs/sft8_final_20261207/`, `runs/sft8_trace_20261207/`
- Exact cosine A/B: `runs/sft8_cosine_final_20261207/`, `runs/sft8_cosine_trace_20261207/`
- Exact cosine validation: `runs/sft8_cosine_final_20261207_validation/`, `runs/sft8_cosine_trace_20261207_validation/`

No GRPO, test inference, Kaggle submission, extra data, or seed study was run.
