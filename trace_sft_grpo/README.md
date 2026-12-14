# Trace SFT -> GRPO (main submission in the report)

Code and results for the solver the report treats as the main submission:
Kaggle submission **59817666**, public score **0.98888** (178/180).

- Base model: `Qwen/Qwen2.5-0.5B-Instruct` at revision `7ae557604adf67be50417f59c2c2f167def9a775`, frozen.
- LoRA: q/v projections, rank 8, alpha 16, **540,672** trainable parameters.
- Prompt and parser: the official zero-shot starter prompt and `parse_answer` (`starter/reward.py`).
- Stage 1, trace SFT: each training answer is expanded into intermediate equations by a fixed template (`trace_completion()` in `sft_grpo.py`; for `a*b-c`, `b` is split into tens and ones). 8 epochs, lr 2e-4, cosine schedule with 5% warmup, `max_length` 160, seed 42.
- Stage 2, GRPO: 150 steps on top of the SFT adapter, with the frozen SFT adapter as the KL reference. lr 1e-5, 4 generations, temperature 0.9, beta 0.02, 128 completion tokens, official reward (1 / 0.1 / 0).
- Inference: one greedy completion per row, at most 128 new tokens.

## Results

| Run | Validation (300) | Test |
|---|---|---|
| Frozen base, official prompt | 138 (298 valid) | |
| Official starter GRPO, 150 steps | 144 | |
| Official starter GRPO, 900 steps | 151 | |
| Trace SFT only (8 epochs) | 298 | 0.98888 public (59580603) |
| **Trace SFT -> GRPO 150 (main)** | **298** | **0.98888 public (59817666)** |

During GRPO every sampled completion already earned the maximum reward
(reward 1.0, std 0 at every step), so loss, gradient, and KL were all zero.
The adapter after GRPO is byte-identical to the SFT adapter
(SHA-256 `3b06f496...`), and the two test submissions are byte-identical.
GRPO's contribution on top of this SFT adapter is therefore exactly zero; the
report states this.

## Layout

| Path | Contents |
|---|---|
| `common.py` | Model id and revision, prompt, answer parsing (wraps `starter/reward.py`) |
| `sft_grpo.py` | `sft` (with `--trace`) and `grpo` (with `--sft-reference`) training |
| `infer.py` | Greedy inference on a split, writes responses, metrics, and `submission.csv` |
| `check_data.py`, `check_lora.py`, `test_common.py` | Data, LoRA-budget, and parser checks |
| `starter/` | Official starter `reward.py` and its pinned `requirements.txt` |
| `results/` | Summaries of the runs |
| `runs/sft8_cosine_trace_grpo150_ref_20261207/adapter/` | Final LoRA adapter (2.2 MB) |
| `runs/*_validation/`, `runs/*_test_submission/` | Configs, metrics, raw responses, submission CSVs, Kaggle receipt |

## Reproducing

Run from this folder. The code expects the competition CSVs in `data/`:

```bash
pip install -r requirements.txt     # plus a CUDA build of PyTorch
mkdir -p data && cp ../train.csv ../validation.csv ../test.csv ../sample_submission.csv data/

# Stage 1: trace SFT
python sft_grpo.py sft --data data/train.csv --output runs/sft8_cosine_trace_20261207 \
  --seed 42 --trace --epochs 8 --learning-rate 2e-4 --max-length 160 \
  --save-steps 450 --lr-scheduler-type cosine --warmup-ratio 0.05

# Stage 2: GRPO with the frozen SFT adapter as reference
python sft_grpo.py grpo --data data/train.csv \
  --adapter runs/sft8_cosine_trace_20261207/adapter \
  --sft-reference runs/sft8_cosine_trace_20261207/adapter \
  --output runs/sft8_cosine_trace_grpo150_ref_20261207 \
  --steps 150 --max-completion-length 128 --learning-rate 1e-5

# Validation and test inference with the final adapter
python infer.py --split validation --adapter runs/sft8_cosine_trace_grpo150_ref_20261207/adapter \
  --out runs/check_validation --device cuda:0 --batch-size 8 --max-new-tokens 128
python infer.py --split test --adapter runs/sft8_cosine_trace_grpo150_ref_20261207/adapter \
  --out runs/check_test --device cuda:0 --batch-size 8 --max-new-tokens 128
```

Training ran on one RTX 4090.
