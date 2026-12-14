# GRPO 150-step paired validation

Same 300 validation rows, shared prompt/parser, greedy cap 128; GRPO is the fixed step-150 adapter. Steps before FINAL count nonempty response lines before the first FINAL marker.

- Newly correct: 0; newly wrong: 0.
- Unchanged correct: 298; unchanged wrong: 2.

| subset | rows | SFT valid/correct | GRPO valid/correct | SFT steps before FINAL (mean/min/max) | GRPO steps before FINAL (mean/min/max) |
|---|---:|---:|---:|---:|---:|
| all | 300 | 300/298 | 300/298 | 1.333/0/4 | 1.333/0/4 |
| easy | 100 | 100/100 | 100/100 | 0.000/0/0 | 0.000/0/0 |
| medium | 100 | 100/98 | 100/98 | 1.000/0/2 | 1.000/0/2 |
| hard | 100 | 100/100 | 100/100 | 3.000/2/4 | 3.000/2/4 |
| add_multiply | 50 | 50/50 | 50/50 | 2.000/2/2 | 2.000/2/2 |
| parenthesized | 50 | 50/50 | 50/50 | 2.000/2/2 | 2.000/2/2 |
| multiply_subtract | 50 | 50/50 | 50/50 | 4.000/4/4 | 4.000/4/4 |

## Paired ID sets

```text
newly_correct (0): []
newly_wrong (0): []
```
