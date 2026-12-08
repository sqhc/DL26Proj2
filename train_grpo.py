"""Deep Learning Project 2 (Fall 2026) — LoRA + RFT + Curriculum GRPO Pipeline.

Strictly adheres to all competition rules:
- Base model: Qwen/Qwen2.5-0.5B-Instruct (frozen)
- Trainable parameters: <= 1,000,000 (verified via assertion)
- Training data: train.csv only (no external data, no synthetic problems)
- Inference: single greedy completion, <= 128 new tokens, fixed prompt & parser
"""
import argparse
import csv
import json
import random
import time
from pathlib import Path

from custom_reward import messages, parse_answer, starter_reward, shaped_reward, INVALID

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
PARAM_CAP = 1_000_000


def load_base(padding_side="left"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU runtime is required.")
    bf16 = torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if bf16 else torch.float16
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, padding_side=padding_side)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=dtype, attn_implementation="sdpa"
    ).to("cuda")
    return model, tok, bf16


def attach_or_load_lora(model, rank, targets, alpha_mult=2.0, init_adapter=None):
    from peft import LoraConfig, PeftModel, get_peft_model

    if init_adapter is not None:
        model = PeftModel.from_pretrained(model, str(init_adapter), is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            task_type="CAUSAL_LM",
            r=rank,
            lora_alpha=int(rank * alpha_mult),
            target_modules=targets,
            lora_dropout=0.0,
            bias="none",
        )
        model = get_peft_model(model, lora_cfg)

    # Keep trainable LoRA weights in FP32 for stable FP16 GradScaler updates on T4/V100
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {n_trainable:,} / {n_total:,} ({100 * n_trainable / n_total:.4f}%)")
    assert 0 < n_trainable <= PARAM_CAP, f"Parameter cap exceeded: {n_trainable:,} > {PARAM_CAP:,}"
    return model, n_trainable


def build_curriculum_rows(rows, curriculum, seed):
    """Order/reweight train.csv rows ONLY (no external or synthetic data)."""
    rng = random.Random(seed)
    if curriculum == "uniform":
        out = list(rows)
        rng.shuffle(out)
        return out

    easy = [r for r in rows if r["difficulty"] == "easy"]
    med = [r for r in rows if r["difficulty"] == "medium"]
    hard = [r for r in rows if r["difficulty"] == "hard"]
    rng.shuffle(easy)
    rng.shuffle(med)
    rng.shuffle(hard)

    if curriculum == "easy_to_hard":
        # Classic curriculum: easy -> medium -> hard
        return easy + med + hard

    if curriculum == "hard_focus":
        # Oversample medium & hard where GRPO has non-zero reward variance
        # Stage 1: balanced warmup; Stage 2: medium + hard focus (1:2:4 ratio)
        stage1 = easy[:200] + med[:200] + hard[:200]
        rng.shuffle(stage1)
        stage2 = easy[:150] + med + hard + hard
        rng.shuffle(stage2)
        return stage1 + stage2

    raise ValueError(f"Unknown curriculum: {curriculum}")


# ------------------------------------------------------------------------------
# MODE 1: Self-Generated Rejection-Sampling SFT Warm Start (RFT)
# ------------------------------------------------------------------------------
def run_rft(args):
    """Generate self-sampled correct traces on train.csv, then LoRA SFT.

    100% compliant: uses ONLY Qwen2.5-0.5B-Instruct and train.csv labels.
    """
    import torch
    from torch.utils.data import Dataset, DataLoader
    from transformers import set_seed

    set_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    model, tok, bf16 = load_base(padding_side="left")
    amp_dtype = torch.bfloat16 if bf16 else torch.float16

    with open(args.data, newline="") as f:
        rows = list(csv.DictReader(f))

    # Step 1: Sample K completions per train.csv problem from the frozen base model
    # and keep ONLY verified-correct traces (matching ground-truth answer).
    print(f"[RFT] Sampling {args.samples_per_q} completions per train question (n={len(rows)})...")
    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    model.eval()
    model.config.use_cache = True

    accepted = []
    seen_q = 0
    for i in range(0, len(rows), args.gen_batch):
        batch = rows[i : i + args.gen_batch]
        prompts = [
            tok.apply_chat_template(
                messages(r["expression"], args.prompt_style),
                tokenize=False,
                add_generation_prompt=True,
            )
            for r in batch
        ]
        inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
        prompt_len = inputs["input_ids"].shape[1]

        with torch.inference_mode():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_completion_length,
                do_sample=True,
                temperature=0.8,
                top_p=0.95,
                num_return_sequences=args.samples_per_q,
                pad_token_id=tok.pad_token_id,
                use_cache=True,
            )

        texts = tok.batch_decode(out_ids[:, prompt_len:], skip_special_tokens=True)
        for idx_in_batch, r in enumerate(batch):
            seen_q += 1
            target = int(r["answer"])
            prompt_str = prompts[idx_in_batch]
            cand_texts = texts[idx_in_batch * args.samples_per_q : (idx_in_batch + 1) * args.samples_per_q]
            # Keep up to 2 shortest correct traces per question for clean, concise reasoning
            valid_cands = [t.strip() for t in cand_texts if parse_answer(t) == target]
            valid_cands.sort(key=len)
            for t in valid_cands[:2]:
                accepted.append({
                    "id": r["id"],
                    "difficulty": r["difficulty"],
                    "prompt_str": prompt_str,
                    "completion": t,
                })

    print(f"[RFT] Collected {len(accepted)} verified self-generated traces from {seen_q} train questions.")
    (args.output / "rft_traces.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in accepted)
    )

    # Step 2: Completion-only LoRA SFT on accepted self-generated traces
    targets = [m.strip() for m in args.targets.split(",") if m.strip()]
    model, n_trainable = attach_or_load_lora(model, args.rank, targets, args.alpha_mult)

    class RFTDataset(Dataset):
        def __init__(self, items, tokenizer, max_len=352):
            self.samples = []
            for ex in items:
                p_ids = tokenizer(ex["prompt_str"], add_special_tokens=False)["input_ids"]
                c_ids = tokenizer(ex["completion"], add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
                ids = (p_ids + c_ids)[:max_len]
                lbls = ([-100] * len(p_ids) + c_ids)[:max_len]
                self.samples.append((ids, lbls))

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, idx):
            return self.samples[idx]

    def collate(batch):
        ml = max(len(x[0]) for x in batch)
        in_ids, mask, lbls = [], [], []
        for ids, lb in batch:
            pad = ml - len(ids)
            in_ids.append(ids + [tok.pad_token_id] * pad)
            mask.append([1] * len(ids) + [0] * pad)
            lbls.append(lb + [-100] * pad)
        return {
            "input_ids": torch.tensor(in_ids, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
            "labels": torch.tensor(lbls, dtype=torch.long),
        }

    loader = DataLoader(RFTDataset(accepted, tok), batch_size=8, shuffle=True, collate_fn=collate)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    use_scaler = not bf16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    model.train()
    model.config.use_cache = False
    grad_accum = 2
    losses = []
    opt_step = 0
    optimizer.zero_grad()

    for ep in range(1, args.epochs + 1):
        for step_i, batch in enumerate(loader, 1):
            batch = {k: v.to("cuda") for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                loss = model(**batch).loss / grad_accum
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if step_i % grad_accum == 0 or step_i == len(loader):
                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad()
                opt_step += 1
                losses.append({"step": opt_step, "loss": round(loss.item() * grad_accum, 4)})
        print(f"[RFT] Epoch {ep}/{args.epochs} complete | Last Loss: {losses[-1]['loss']:.4f}")

    adapter_dir = args.output / "adapter"
    model.save_pretrained(str(adapter_dir))
    tok.save_pretrained(str(adapter_dir))
    (args.output / "history.json").write_text(json.dumps(losses, indent=2))
    stats = {
        "mode": "rft",
        "trainable_parameters": n_trainable,
        "rank": args.rank,
        "targets": targets,
        "accepted_traces": len(accepted),
        "epochs": args.epochs,
        "seconds": round(time.monotonic() - t0, 2),
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        "gpu": torch.cuda.get_device_name(),
        "seed": args.seed,
    }
    (args.output / "stats.json").write_text(json.dumps(stats, indent=2))
    print("[RFT] Stats:", stats)


# ------------------------------------------------------------------------------
# MODE 2: GRPO Training (from base or continuing from an RFT adapter)
# ------------------------------------------------------------------------------
def run_grpo(args):
    import torch
    from datasets import Dataset
    from transformers import set_seed
    from trl import GRPOConfig, GRPOTrainer

    set_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    model, tok, bf16 = load_base(padding_side="left")

    targets = [m.strip() for m in args.targets.split(",") if m.strip()]
    model, n_trainable = attach_or_load_lora(
        model, args.rank, targets, args.alpha_mult, init_adapter=args.init_adapter
    )

    with open(args.data, newline="") as f:
        rows = list(csv.DictReader(f))
    ordered_rows = build_curriculum_rows(rows, args.curriculum, args.seed)
    ds = Dataset.from_list([
        {"prompt": messages(r["expression"], args.prompt_style), "answer": int(r["answer"])}
        for r in ordered_rows
    ])

    reward_fn = shaped_reward if args.reward_mode == "shaped" else starter_reward

    # Ensure per_device_train_batch_size * grad_accum is a multiple of num_generations
    micro_bs = args.micro_batch
    grad_accum = max(1, (args.group_size * args.groups_per_step) // micro_bs)

    cfg = GRPOConfig(
        output_dir=str(args.output),
        max_steps=args.steps,
        per_device_train_batch_size=micro_bs,
        gradient_accumulation_steps=grad_accum,
        num_generations=args.group_size,
        max_prompt_length=224,
        max_completion_length=args.max_completion_length,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        temperature=args.temperature,
        top_p=1.0,
        top_k=None,
        beta=args.beta,
        loss_type="dr_grpo",
        num_iterations=1,
        fp16=not bf16,
        bf16=bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        use_vllm=False,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        seed=args.seed,
    )

    trainer = GRPOTrainer(
        model=model,
        args=cfg,
        processing_class=tok,
        reward_funcs=reward_fn,
        train_dataset=ds,
    )

    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    trainer.train()

    adapter_dir = args.output / "adapter"
    trainer.save_model(str(adapter_dir))
    tok.save_pretrained(str(adapter_dir))
    (args.output / "history.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    stats = {
        "mode": "grpo",
        "init_adapter": str(args.init_adapter) if args.init_adapter else None,
        "trainable_parameters": n_trainable,
        "rank": args.rank,
        "targets": targets,
        "reward_mode": args.reward_mode,
        "curriculum": args.curriculum,
        "group_size": args.group_size,
        "max_completion_length": args.max_completion_length,
        "steps": args.steps,
        "lr": args.lr,
        "beta": args.beta,
        "temperature": args.temperature,
        "seconds": round(time.monotonic() - t0, 2),
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        "gpu": torch.cuda.get_device_name(),
        "seed": args.seed,
    }
    (args.output / "stats.json").write_text(json.dumps(stats, indent=2))
    print("[GRPO] Stats:", stats)


# ------------------------------------------------------------------------------
# MODE 3: Deterministic Single-Sample Greedy Evaluation / Kaggle Submission
# ------------------------------------------------------------------------------
def run_predict(args):
    import torch
    from peft import PeftModel

    assert args.max_new_tokens <= 128, "Competition rule: max_new_tokens must be <= 128."
    model, tok, _ = load_base(padding_side="left")
    if args.adapter:
        model = PeftModel.from_pretrained(model, str(args.adapter))
    model.eval()
    model.config.use_cache = True

    with open(args.data, newline="") as f:
        rows = list(csv.DictReader(f))
    if args.limit:
        rows = rows[: args.limit]

    preds, traces = [], []
    t0 = time.monotonic()
    for i in range(0, len(rows), args.batch):
        batch = rows[i : i + args.batch]
        prompts = [
            tok.apply_chat_template(
                messages(r["expression"], args.prompt_style),
                tokenize=False,
                add_generation_prompt=True,
            )
            for r in batch
        ]
        inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
        prompt_len = inputs["input_ids"].shape[1]

        with torch.inference_mode():
            ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                use_cache=True,
            )

        texts = tok.batch_decode(ids[:, prompt_len:], skip_special_tokens=True)
        for r, t in zip(batch, texts):
            pred = parse_answer(t)
            preds.append({"id": r["id"], "answer": pred})
            traces.append({
                "id": r["id"],
                "expression": r["expression"],
                "difficulty": r.get("difficulty", ""),
                "target": int(r["answer"]) if "answer" in r and r["answer"] != "" else None,
                "prediction": pred,
                "completion": t,
            })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "answer"])
        w.writeheader()
        w.writerows(preds)
    args.output.with_suffix(".jsonl").write_text("".join(json.dumps(t) + "\n" for t in traces))

    valid_fmt = sum(p["answer"] != INVALID for p in preds) / max(len(preds), 1)
    summary = {
        "n": len(preds),
        "format_compliance": round(valid_fmt, 4),
        "seconds": round(time.monotonic() - t0, 2),
    }
    print(f"Format compliance: {valid_fmt:.2%} (n={len(preds)}) | Time: {summary['seconds']}s")

    if rows and "answer" in rows[0] and rows[0]["answer"] != "":
        for level in ("all", "easy", "medium", "hard"):
            pairs = [(r, p) for r, p in zip(rows, preds) if level == "all" or r["difficulty"] == level]
            if pairs:
                acc = sum(int(r["answer"]) == p["answer"] for r, p in pairs) / len(pairs)
                summary[level] = round(acc, 4)
                print(f"  {level:<6}: {acc:.2%} (n={len(pairs)})")

    args.output.with_suffix(".metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved {len(preds)} predictions to {args.output}")


def main():
    p = argparse.ArgumentParser(description="Project 2 LoRA + RFT + GRPO Pipeline")
    sub = p.add_subparsers(dest="mode", required=True)

    # RFT subcommand
    r = sub.add_parser("rft", help="Self-generated rejection-sampling SFT warm start")
    r.add_argument("--data", type=Path, default=Path("train.csv"))
    r.add_argument("--output", type=Path, default=Path("runs/rft_warmstart"))
    r.add_argument("--rank", type=int, default=4)
    r.add_argument("--alpha-mult", type=float, default=2.0)
    r.add_argument("--targets", type=str, default="q_proj,v_proj,o_proj,down_proj")
    r.add_argument("--prompt-style", type=str, default="structured", choices=["starter", "structured"])
    r.add_argument("--samples-per-q", type=int, default=4)
    r.add_argument("--gen-batch", type=int, default=16)
    r.add_argument("--max-completion-length", type=int, default=128)
    r.add_argument("--epochs", type=int, default=2)
    r.add_argument("--lr", type=float, default=1e-4)
    r.add_argument("--seed", type=int, default=42)

    # GRPO subcommand
    g = sub.add_parser("grpo", help="GRPO reinforcement learning with verifiable rewards")
    g.add_argument("--data", type=Path, default=Path("train.csv"))
    g.add_argument("--output", type=Path, default=Path("runs/grpo_final"))
    g.add_argument("--init-adapter", type=Path, default=None)
    g.add_argument("--rank", type=int, default=4)
    g.add_argument("--alpha-mult", type=float, default=2.0)
    g.add_argument("--targets", type=str, default="q_proj,v_proj,o_proj,down_proj")
    g.add_argument("--prompt-style", type=str, default="structured", choices=["starter", "structured"])
    g.add_argument("--reward-mode", type=str, default="shaped", choices=["starter", "shaped"])
    g.add_argument("--curriculum", type=str, default="hard_focus", choices=["uniform", "easy_to_hard", "hard_focus"])
    g.add_argument("--steps", type=int, default=300)
    g.add_argument("--group-size", type=int, default=8)
    g.add_argument("--groups-per-step", type=int, default=2)
    g.add_argument("--micro-batch", type=int, default=4)
    g.add_argument("--max-completion-length", type=int, default=128)
    g.add_argument("--lr", type=float, default=2e-5)
    g.add_argument("--beta", type=float, default=0.01)
    g.add_argument("--temperature", type=float, default=0.9)
    g.add_argument("--seed", type=int, default=42)

    # Predict subcommand
    e = sub.add_parser("predict", help="Single greedy completion evaluation / submission")
    e.add_argument("--data", type=Path, default=Path("validation.csv"))
    e.add_argument("--adapter", type=Path, default=None)
    e.add_argument("--output", type=Path, default=Path("predictions.csv"))
    e.add_argument("--prompt-style", type=str, default="structured", choices=["starter", "structured"])
    e.add_argument("--max-new-tokens", type=int, default=128)
    e.add_argument("--batch", type=int, default=16)
    e.add_argument("--limit", type=int, default=0)

    args = p.parse_args()
    if args.mode == "rft":
        run_rft(args)
    elif args.mode == "grpo":
        run_grpo(args)
    else:
        run_predict(args)


if __name__ == "__main__":
    main()
