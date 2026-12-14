# Deep Learning Project 2 (Fall 2026) — LoRA + Trace SFT -> GRPO Arithmetic Reasoning

Reproducible codebase for the Fall 2026 Kaggle Arithmetic Reasoning competition on `Qwen/Qwen2.5-0.5B-Instruct` ($\le 1{,}000{,}000$ trainable parameters), achieving **0.98888** public leaderboard accuracy (178/180) on our final compliant **Trace SFT** $\rightarrow$ **GRPO** submission (`trace_sft_grpo/`, Kaggle submission **`59817666`**).

## Final Compliant Submission (`trace_sft_grpo/`)

The main submission analyzed in our report is located in `trace_sft_grpo/`:

* **Result:** **0.98888** Public LB (178/180, Kaggle ref **`59817666`**), **298/300** validation accuracy, zero format failures.
* **Method:** 8-epoch cosine Trace SFT on intermediate equations (`q/v` LoRA, `r=8`, **540,672** trainable parameters, official zero-shot starter prompt) followed by 150-step GRPO with the frozen SFT adapter as the KL reference.
* **GRPO Contribution:** Every sampled completion during GRPO already earned the maximum reward (`1.0`, `std = 0`), producing zero loss, gradient, and KL. The post-GRPO adapter is byte-identical to the SFT adapter, so GRPO's marginal contribution is exactly zero (as reported).

For exact hyperparameters, the full validation/test breakdown, subfolder layout, and step-by-step reproduction commands, see [`trace_sft_grpo/README.md`](trace_sft_grpo/README.md).

## Competition Compliance

* **Base Model:** Frozen `Qwen/Qwen2.5-0.5B-Instruct` (`7ae557604adf67be50417f59c2c2f167def9a775`)
* **Trainable Parameters:** `540,672` ($\le 1{,}000{,}000$ cap, verified by `trace_sft_grpo/check_lora.py`)
* **Data:** Strictly `train.csv` only (intermediate equation traces are deterministically generated from `train.csv`; zero external data or teacher LLMs)
* **RL Training:** Full Trace SFT warm-start $\rightarrow$ 150-step GRPO (`trace_sft_grpo/runs/sft8_cosine_trace_grpo150_ref_20261207/adapter/`)
* **Inference:** Single greedy completion (`do_sample=False`), `max_new_tokens=128`, official zero-shot prompt and parser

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
| **Stage 8: Canonical AST SFT** $\rightarrow$ **Dr. GRPO (2-Shot)** | `r=4`, `q/v/o/down` (`995,328`) | Deterministic Python AST tens/ones traces on 100% of `train.csv`, compact 2-shot prompt, 8-epoch cosine SFT + 60-step Dr. GRPO polish | `0.98888` |
| **Final Main Submission: Trace SFT** $\rightarrow$ **GRPO (`trace_sft_grpo/`)** | `r=8`, `q/v` (`540,672`) | Official zero-shot starter prompt, 8-epoch cosine trace SFT (`lr=2e-4`) + 150-step GRPO with frozen SFT reference (Kaggle ref `59817666`) | **`0.98888`** |

## Repository Structure

```text
.
├── README.md
├── trace_sft_grpo/                    # Final main submission (Kaggle 59817666, 0.98888 Public LB); see trace_sft_grpo/README.md
├── requirements.txt                   # Dependencies for earlier root-level ablations
├── custom_reward.py                   # Fixed 2-shot structured prompt and shaped rewards (earlier pipelines)
├── train_grpo.py                      # CLI for earlier RFT, Curriculum GRPO / Dr. GRPO pipelines
├── project2_canon_grpo_pipeline.ipynb # Earlier 2-shot Canonical AST SFT + Dr. GRPO ablation (0.98888)
├── project2_2shot_pipeline.ipynb      # Earlier 2-shot + RFT-2 + Dr. GRPO + Souping pipeline (0.95000)
├── project2_1shot_pipeline.ipynb      # Earlier 1-shot prompt ablation pipeline (0.915666)
├── project2_pipeline.ipynb            # Initial 0-shot ablations and RFT/GRPO progression (0.88333 -> 0.90555)
├── runs/                              # Archived checkpoints from earlier root-level ablations
└── outputs/                           # Archived validation metrics, traces, and reward curves
```

## Earlier Ablation Pipelines (Root Directory)

To reproduce the earlier 0-shot, 1-shot, and 2-shot RFT/Dr. GRPO ablations in the repository root:

1. Pin a single GPU (`export CUDA_VISIBLE_DEVICES=0`) to avoid multi-GPU `DataParallel` conflicts with PEFT LoRA.
2. Install dependencies and run reward unit tests:
   ```bash
   pip install -r requirements.txt
   python custom_reward.py
   ```
3. Run the corresponding notebook (`project2_pipeline.ipynb`, `project2_1shot_pipeline.ipynb`, `project2_2shot_pipeline.ipynb`, or `project2_canon_grpo_pipeline.ipynb`).

* Tested environment for root-level ablations: Python 3.11, `transformers==4.52.4`, `trl==0.18.1`, `peft==0.15.2`, `accelerate==1.7.0`, `datasets==3.6.0`, PyTorch with CUDA 12.x on a single Tesla T4 GPU.