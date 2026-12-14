# Intermediate-equation SFT trace run

Date: 2026-12-07. The existing completion-only SFT path gained an opt-in `--trace` mode in `proj2/sft_grpo.py`; ordinary SFT and GRPO paths are unchanged.

The trace labels were generated deterministically from the same 1,800 official training rows. Simple additions, subtractions, and multiplications retain `FINAL: y`; the three composite shapes use the requested compact equations. The intermediate equations were checked for arithmetic consistency, and each final value matched the official training answer.

| Validation slice | Rows | Prior SFT-only | Trace SFT |
|---|---:|---:|---:|
| Overall | 300 | 158 (52.67%) | 144 (48.00%) |
| `a+b*c` | 50 | 10 (20.00%) | 2 (4.00%) |
| `(a-b)*c` | 50 | 3 (6.00%) | 2 (4.00%) |
| `a*b-c` | 50 | 1 (2.00%) | 1 (2.00%) |

Trace validation had 299/300 valid outputs; the prior SFT-only run had 300/300. IDs and order exactly match the official validation CSV and the prior SFT responses. Of 142 previously incorrect answers, none became correct. Of 158 previously correct answers, 14 became incorrect. All 300 new responses began with `FINAL:`; 299 consisted of a single line.

Training and audit checks passed: 1 epoch over 1,800 rows, fixed final `global_step=225`, 540,672 trainable LoRA parameters, `max_length=160`, no truncated rows, maximum full transformed example 131 tokens, maximum completion continuation 56 tokens, all 1,800 prompt portions masked, and all 1,800 completion portions supervised. No GRPO, test, Kaggle, or extra data was run.

Commands and artifacts:

- Training/evaluation commands: `runs/sft_trace_20261207/commands.txt`
- Adapter/config/stats: `runs/sft_trace_20261207/`
- Validation responses/metrics: `runs/sft_trace_20261207_validation/`
- Dataset audit: `runs/sft_trace_20261207/trace_dataset_audit.json`
- Prior comparison: `runs/sft_grpo900_20261204/sft_validation/`
