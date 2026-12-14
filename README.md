# Deep Learning Project 2 (Fall 2026) — LoRA + Canonical AST SFT + Dr. GRPO Arithmetic Reasoning

Reproducible codebase for the Fall 2026 Kaggle Arithmetic Reasoning competition on `Qwen/Qwen2.5-0.5B-Instruct` ($\le 1{,}000{,}000$ trainable parameters), achieving **0.98888** public leaderboard accuracy (178/180) on the final compliant SFT warm-start $\rightarrow$ Dr. GRPO submission.

## Experimental Progression (Public Leaderboard)
| Stage | LoRA Config (`params`) | Key Design Change | Public LB |
| :--- | :--- | :--- | :---: |
| **Stage 1: RFT + Curriculum GRPO** | `r=4`, `q/v/o/down` (`995,328`) | Base self-sampled RFT (2 ep) + `hard_focus` shaped-reward GRPO (`G=8`, `beta=0.01`) | `0.88333` |
| **Stage 2: Hard-Error Polish GRPO** | `r=4`, `q/v/o/down` (`995,328`) | Error-filtered `train_focused.csv` (3x missed + hard + 200 replay) + strict exact-match reward (`lr=8e-6`, `beta=0.005`, `T=1.0`) | `0.90000` |
| **Ablation: MLP-Heavy LoRA** | `r=2`, `q/v/gate/up/down` (`964,608`) | Full MLP projection adaptation (`gate/up/down`) at `r=2` through RFT + Stage 1 & 2 GRPO | `0.89444` |
| **Stage 3: `G=16`, `beta=0.0` Polish** | `r=4`, `q/v/o/down` (`995,328`) | Doubled group size (`G=16`) and removed KL tether (`beta=0.0`, `lr=5e-6`, `T=1.05`) | `0.90000` |
| **Stage 4: Round-2 RFT + `G=16` GRPO** | `r=4`, `q/v/o/down` (`995,328`) | Off-policy `K=16` self-distillation from 0.90 policy on missed `train.csv` items + 1 ep SFT (`lr=2e-5`) + 100-step `G=16, beta=0.0` GRPO | `0.90555` |
| **Stage 5 (1-Shot): RFT + Curriculum + Polish GRPO** | `r=4`, `q/v/o/down` (`995,328`) | Added fixed 1-shot tens/ones worked example to `custom_reward.py` + RFT (2 ep) + Curriculum GRPO + Hard-Error Polish GRPO | `0.915666` |
| **Stage 6 (2-Shot): `K=8` RFT + Curriculum + Polish GRPO** | `r=4`, `q/v/o/down` (`995,328`) | Fixed compact 2-shot prompt (2-digit mult + parentheses/negatives), `K=8` RFT warm start, bumped token caps (`224`/`352`), Curriculum + Hard-Error Polish GRPO | `0.9444` |
| **Stage 7 (2-Shot + RFT-2 + Dr. GRPO + Soup)** | `r=4`, `q/v/o/down` (`995,328`) | Round-2 `K=16` self-distillation + 100-step `G=16, beta=0.0` Dr. GRPO + LoRA checkpoint souping (Kaggle ref `59667951`) | `0.95000` |
| **Stage 8 (Warm-Start): Canonical AST SFT (8 Epochs)** | `r=4`, `q/v/o/down` (`995,328`) | Deterministic Python AST tens/ones traces on 100% of `train.csv`, compact 2-shot prompt, 8-epoch cosine SFT (`lr=1e-4`, `wd=0.05`) | `0.98888` |
| **Final Compliant (Canonical AST SFT $\rightarrow$ Dr. GRPO)** | `r=4`, `q/v/o/down` (`995,328`) | 8-epoch Canonical AST SFT warm-start + 60-step conservative Dr. GRPO polish on `train_focused_rl.csv` (`G=8`, `lr=3e-6`, `beta=0.03`, `T=0.8`, exact-match reward) | **`0.98888`** |

## Repository Structure
```text
.
├── README.md
├── requirements.txt
├── custom_reward.py                   # Fixed compact 2-shot structured prompt, exact parse_answer(), starter & shaped rewards
├── train_grpo.py                      # CLI for RFT, Curriculum GRPO / Dr. GRPO, and deterministic greedy prediction
├── project2_canon_grpo_pipeline.ipynb # Final compliant Canonical AST SFT + Dr. GRPO pipeline (0.98888 Public LB)
├── project2_2shot_pipeline.ipynb      # Earlier 2-shot + RFT-2 + Dr. GRPO + Souping pipeline (0.95000 Public LB)
├── project2_1shot_pipeline.ipynb      # 1-shot prompt ablation pipeline (0.915666 Public LB)
├── project2_pipeline.ipynb            # Initial 0-shot ablations and RFT/GRPO progression (0.88333 -> 0.90555)
├── submission.csv                     # Final compliant 0.98888 Kaggle submission (600 rows, greedy <= 128 tokens)
├── runs/
│   ├── canon_sft_grpo/                # Final compliant 0.98888 SFT + Dr. GRPO LoRA adapter checkpoint
│   ├── canon_sft_warmstart/           # 8-epoch Canonical AST SFT warm-start LoRA adapter checkpoint
│   ├── twoshot_095_best/              # Previous 0.95000 RFT-2 + Dr. GRPO + Soup checkpoint (Kaggle 59667951)
│   ├── oneshot_best/                  # 1-shot LoRA adapter checkpoint (0.915666)
│   └── rft_round2_grpo/               # 0-shot Round-2 RFT + GRPO checkpoint (0.90555)
└── outputs/                           # Validation metrics, traces (.jsonl), summary CSVs, and reward curves
```

## Quickstart (Kaggle / Colab / Local GPU)
1. Clone this repository and place the competition data files (`train.csv`, `validation.csv`, `test.csv`, `sample_submission.csv`) in the repository root (or attach the Kaggle competition dataset in a Kaggle Notebook).
2. Pin a single GPU (`export CUDA_VISIBLE_DEVICES=0`) to avoid multi-GPU `DataParallel` conflicts with PEFT LoRA.
3. Install dependencies and run reward unit tests:
   ```bash
   pip install -r requirements.txt
   python custom_reward.py
   ```
4. Execute `project2_canon_grpo_pipeline.ipynb` end-to-end to reproduce the final compliant **0.98888** pipeline (or run individual stages via `train_grpo.py`). To reproduce earlier RFT/GRPO ablations, see `project2_2shot_pipeline.ipynb`, `project2_1shot_pipeline.ipynb`, and `project2_pipeline.ipynb`.

## Competition Compliance
- **Base Model:** Frozen `Qwen/Qwen2.5-0.5B-Instruct`
- **Trainable Parameters:** `995,328` ($\le 1{,}000{,}000$ cap, enforced by assertion in `train_grpo.py` and the SFT script)
- **Data:** Strictly `train.csv` only (all canonical traces are deterministically formatted from `train.csv` via Python `ast` and verified against `train.csv` ground-truth answers; zero external data or teacher LLMs)
- **RL Training:** Full SFT warm-start $\rightarrow$ Dr. GRPO policy optimization (`runs/canon_sft_grpo/adapter`)
- **Inference:** Single greedy completion (`do_sample=False`), `max_new_tokens=128`, fixed prompt and parser

## Final Compliant Submission
- **Public Leaderboard Accuracy:** **0.98888** (178/180), zero format failures.
- **Model:** `runs/canon_sft_grpo/adapter` (LoRA rank 4 on `q/v/o/down`, **995,328** trainable parameters, 24 layers).
- **Inference (single greedy completion, fixed prompt, `max_new_tokens=128`, CUDA required):**
  ```bash
  python train_grpo.py predict --data test.csv --adapter runs/canon_sft_grpo/adapter --output submission.csv --prompt-style structured --max-new-tokens 128
  ```
- **Frozen base reference (structured prompt):** overall **0.4733** (easy 0.96, medium 0.44, hard 0.02) from `outputs/base_val.metrics.json`.
- **Previous RL milestone:** `runs/twoshot_095_best/adapter` (Kaggle ref `59667951`, public LB **0.95000**, validation **0.9500**).

## Runtime Notes (Reproduction)
- `train_grpo.py` requires a single CUDA GPU (`CUDA_VISIBLE_DEVICES=0`); the inference path raises if CUDA is unavailable.
- Tested environment: Python 3.11, `transformers==4.52.4`, `trl==0.18.1`, `peft==0.15.2`, `accelerate==1.7.0`, `datasets==3.6.0`, PyTorch with CUDA 12.x.
- End-to-end runtime on a single Tesla T4 GPU is ~25–30 minutes (~7 min for 8-epoch Canonical AST SFT warm-start + ~15–20 min for 60-step Dr. GRPO polish).
- Frozen base reference (no adapter, starter prompt): validation **0.4667** (easy 0.95 / medium 0.42 / hard 0.03).
## Trace SFT -> GRPO (report's main submission)
`trace_sft_grpo/` holds the code, final LoRA adapter, and results for Kaggle submission `59817666` (public 0.98888): trace SFT on intermediate equations (q/v LoRA, rank 8, 540,672 parameters, official zero-shot starter prompt) followed by 150 GRPO steps with a frozen SFT reference. See `trace_sft_grpo/README.md`.
