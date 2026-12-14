"""Minimal completion-only SFT warm start followed by the official GRPO config."""
import argparse
import csv
import hashlib
import json
import re
import time
from pathlib import Path

from common import MODEL, REVISION, messages


TRAINABLE = 540_672


def rows(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def trace_completion(expression, answer):
    """Render the deterministic compact working requested for trace SFT."""
    binary = re.fullmatch(r"(\d+) ([+-]) (\d+)", expression)
    multiply = re.fullmatch(r"(\d+) \* (\d+)", expression)
    add_multiply = re.fullmatch(r"(\d+) \+ (\d+) \* (\d+)", expression)
    parenthesized = re.fullmatch(r"\((\d+) - (\d+)\) \* (\d+)", expression)
    multiply_subtract = re.fullmatch(r"(\d+) \* (\d+) - (\d+)", expression)
    if binary or multiply:
        assert int(answer) == (int(binary.group(1)) + int(binary.group(3))
                               if binary and binary.group(2) == "+"
                               else int(binary.group(1)) - int(binary.group(3))
                               if binary else int(multiply.group(1)) * int(multiply.group(2)))
        return f"FINAL: {answer}"
    if add_multiply:
        a, b, c = map(int, add_multiply.groups())
        product, result = b * c, a + b * c
        assert b * c == product and a + product == result
        assert int(answer) == result
        return f"{b}*{c}={product}\n{a}+{product}={result}\nFINAL: {result}"
    if parenthesized:
        a, b, c = map(int, parenthesized.groups())
        difference, result = a - b, (a - b) * c
        assert a - b == difference and difference * c == result
        assert int(answer) == result
        return f"{a}-{b}={difference}\n{difference}*{c}={result}\nFINAL: {result}"
    if multiply_subtract:
        a, b, c = map(int, multiply_subtract.groups())
        ones = b % 10
        tens = b - ones
        p, q, product, result = a * tens, a * ones, a * b, a * b - c
        assert a * tens == p and a * ones == q and p + q == product
        assert product - c == result
        assert int(answer) == result
        return (f"{a}*{tens}={p}\n{a}*{ones}={q}\n{p}+{q}={product}\n"
                f"{product}-{c}={result}\nFINAL: {result}")
    raise ValueError(f"Unsupported official expression: {expression}")


def dataset(path, with_completion=False, trace=False):
    from datasets import Dataset

    records = []
    for row in rows(path):
        record = {"prompt": messages(row["expression"])}
        if with_completion:
            content = trace_completion(row["expression"], row["answer"]) if trace else f"FINAL: {row['answer']}"
            record["completion"] = [{"role": "assistant", "content": content}]
        else:
            record["answer"] = int(row["answer"])
        records.append(record)
    return Dataset.from_list(records)


def load_lora_model(warm_adapter=None):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime.")
    bf16 = torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if bf16 else torch.float16
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, torch_dtype=dtype, attn_implementation="sdpa"
    ).to("cuda")
    if warm_adapter is None:
        model = get_peft_model(model, LoraConfig(
            task_type="CAUSAL_LM", r=8, lora_alpha=16,
            target_modules=["q_proj", "v_proj"], lora_dropout=0.0, bias="none",
        ))
    else:
        model = PeftModel.from_pretrained(model, str(warm_adapter), is_trainable=True)
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    assert count == TRAINABLE, count
    assert list(model.peft_config) == ["default"], list(model.peft_config)
    assert model.active_adapter == "default", model.active_adapter
    assert all(("lora_" in name) == parameter.requires_grad
               for name, parameter in model.named_parameters())
    assert torch.isfinite(torch.stack([p.detach().float().abs().mean() for p in model.parameters()
                                       if p.requires_grad])).all()
    return model, tok, bf16, count


def load_frozen_reference(adapter):
    import torch
    from peft import PeftConfig, PeftModel
    from transformers import AutoModelForCausalLM

    cfg = PeftConfig.from_pretrained(adapter)
    assert cfg.base_model_name_or_path == MODEL, cfg.base_model_name_or_path
    assert cfg.peft_type == "LORA", cfg.peft_type
    bf16 = torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if bf16 else torch.float16
    reference = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, torch_dtype=dtype, attn_implementation="sdpa"
    ).to("cuda")
    reference = PeftModel.from_pretrained(reference, str(adapter), is_trainable=False)
    reference.requires_grad_(False).eval()
    assert not any(parameter.requires_grad for parameter in reference.parameters())
    return reference


def model_sha256(model):
    import torch

    digest = hashlib.sha256()
    for name, parameter in sorted(model.named_parameters()):
        digest.update(name.encode() + b"\0")
        tensor = parameter.detach().cpu().contiguous()
        digest.update(tensor.view(torch.uint8).reshape(-1).numpy().tobytes())
    return digest.hexdigest()


def probe_logits(model, tok):
    import torch

    prompt = tok.apply_chat_template(messages("69 - 41"), tokenize=False,
                                      add_generation_prompt=True)
    inputs = tok(prompt, add_special_tokens=False, return_tensors="pt").to("cuda")
    model.eval()
    with torch.inference_mode():
        return model(**inputs).logits[:, -1, :].float()


def save_metadata(output, name, value):
    Path(output).mkdir(parents=True, exist_ok=True)
    (Path(output) / name).write_text(json.dumps(value, indent=2) + "\n")


def train_sft(args):
    import torch
    from transformers import set_seed
    from trl import SFTConfig, SFTTrainer

    set_seed(args.seed)
    output = Path(args.output)
    model, tok, bf16, count = load_lora_model()
    train_rows = rows(args.data)
    ds = dataset(args.data, with_completion=True, trace=args.trace)
    max_length = args.max_length if args.max_length is not None else (160 if args.trace else 128)
    preview = tok.apply_chat_template(
        ds[0]["prompt"] + ds[0]["completion"], tokenize=False
    )
    assert tok.eos_token in preview.split("FINAL:", 1)[1]
    if args.trace:
        assert all("FINAL:" in record["completion"][0]["content"] for record in ds)
        lengths = [len(tok.apply_chat_template(record["prompt"] + record["completion"],
                                                tokenize=True, add_generation_prompt=False))
                   for record in ds]
        assert max(lengths) <= 160, max(lengths)
    config = dict(
        method="trace_completion_sft" if args.trace else "completion_only_sft",
        trace=args.trace, model=MODEL, revision=REVISION,
        data=str(Path(args.data).resolve()), rows=len(train_rows), epochs=args.epochs,
        batch_size=8, gradient_accumulation_steps=1, learning_rate=args.learning_rate,
        rank=8, alpha=16, target_modules=["q_proj", "v_proj"],
        trainable_parameters=count,
        completion_template="intermediate equations + FINAL: <computed answer> + EOS"
        if args.trace else "FINAL: <provided answer> + EOS",
        seed=args.seed, max_length=max_length, save_steps=args.save_steps or None,
        lr_scheduler_type=args.lr_scheduler_type, warmup_ratio=args.warmup_ratio,
        fp16=not bf16, bf16=bf16,
    )
    trainer_config = SFTConfig(
        output_dir=str(output), per_device_train_batch_size=8,
        gradient_accumulation_steps=1, num_train_epochs=args.epochs,
        learning_rate=args.learning_rate, max_length=max_length, packing=False,
        completion_only_loss=True,
        lr_scheduler_type=args.lr_scheduler_type, warmup_ratio=args.warmup_ratio,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        fp16=not bf16, bf16=bf16, logging_steps=5,
        save_strategy="steps" if args.save_steps else "no",
        save_steps=args.save_steps or 500,
        report_to="none", remove_unused_columns=False, seed=args.seed,
    )
    trainer = SFTTrainer(model=model, args=trainer_config, processing_class=tok,
                         train_dataset=ds)
    actual_scheduler = getattr(trainer.args.lr_scheduler_type, "value",
                               trainer.args.lr_scheduler_type)
    actual_warmup = float(trainer.args.warmup_ratio)
    assert actual_scheduler == args.lr_scheduler_type, actual_scheduler
    assert actual_warmup == args.warmup_ratio, actual_warmup
    config["trainer_args"] = dict(lr_scheduler_type=actual_scheduler,
                                   warmup_ratio=actual_warmup)
    save_metadata(output, "config.json", config)
    assert list(trainer.model.peft_config) == ["default"]
    assert sum(p.numel() for p in trainer.model.parameters() if p.requires_grad) == count
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    trainer.save_model(str(output / "adapter"))
    tok.save_pretrained(str(output / "adapter"))
    (output / "history.json").write_text(json.dumps(trainer.state.log_history, indent=2) + "\n")
    logged_lrs = [float(entry["learning_rate"]) for entry in trainer.state.log_history
                  if "learning_rate" in entry]
    assert logged_lrs
    save_metadata(output, "stats.json", dict(
        trainable_parameters=count, rows=len(train_rows), epochs=args.epochs,
        global_step=trainer.state.global_step, seconds=time.monotonic() - start,
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        gpu=torch.cuda.get_device_name(), seed=args.seed, max_length=max_length,
        learning_rate=args.learning_rate, save_steps=args.save_steps or None,
        trainer_args=dict(lr_scheduler_type=actual_scheduler, warmup_ratio=actual_warmup),
        logged_learning_rate_first=logged_lrs[0],
        logged_learning_rate_peak=max(logged_lrs),
        logged_learning_rate_last=logged_lrs[-1],
    ))


def train_grpo(args):
    import torch
    from transformers import set_seed
    from trl import GRPOConfig, GRPOTrainer
    from starter.reward import arithmetic_reward

    set_seed(args.seed)
    output = Path(args.output)
    model, tok, bf16, count = load_lora_model(args.adapter)
    reference = load_frozen_reference(args.sft_reference) if args.sft_reference else None
    initial_logit_max_abs_diff = None
    reference_hash_before = None
    if reference is not None:
        policy_logits = probe_logits(model, tok)
        reference_logits = probe_logits(reference, tok)
        initial_logit_max_abs_diff = float((policy_logits - reference_logits).abs().max())
        assert torch.allclose(policy_logits, reference_logits, atol=1e-5, rtol=1e-4), \
            initial_logit_max_abs_diff
        reference_hash_before = model_sha256(reference)
    train_rows = rows(args.data)
    ds = dataset(args.data, with_completion=False)
    config = dict(
        method="sft_warm_start_grpo", model=MODEL, data=str(Path(args.data).resolve()),
        warm_adapter=str(Path(args.adapter).resolve()), rows=len(train_rows), steps=args.steps,
        sft_reference=str(Path(args.sft_reference).resolve()) if args.sft_reference else None,
        per_device_train_batch_size=2, gradient_accumulation_steps=4, num_generations=4,
        max_prompt_length=128, max_completion_length=args.max_completion_length,
        learning_rate=args.learning_rate,
        temperature=0.9, top_p=1.0, top_k=None, beta=0.02, loss_type="grpo",
        num_iterations=1, rank=8, alpha=16, target_modules=["q_proj", "v_proj"],
        trainable_parameters=count, kl_reference="same frozen base via PeftModel.disable_adapter",
        seed=args.seed, fp16=not bf16, bf16=bf16,
    )
    if reference is not None:
        config.update(kl_reference="independent frozen SFT adapter",
                      reference_initial_logit_max_abs_diff=initial_logit_max_abs_diff,
                      reference_hash_before=reference_hash_before)
    trainer_config = GRPOConfig(
        output_dir=str(output), max_steps=args.steps, per_device_train_batch_size=2,
        gradient_accumulation_steps=4, num_generations=4, max_prompt_length=128,
        max_completion_length=args.max_completion_length, learning_rate=args.learning_rate,
        temperature=0.9, top_p=1.0,
        top_k=None, beta=0.02, loss_type="grpo", num_iterations=1,
        fp16=not bf16, bf16=bf16, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, use_vllm=False,
        logging_steps=5, save_strategy="no", report_to="none",
        remove_unused_columns=False, seed=args.seed,
    )
    trainer = GRPOTrainer(model=model, args=trainer_config, processing_class=tok,
                          reward_funcs=arithmetic_reward, train_dataset=ds)
    assert trainer.ref_model is None
    if reference is not None:
        trainer.ref_model = trainer.accelerator.prepare_model(reference, evaluation_mode=True)
        trainer.ref_model.requires_grad_(False).eval()
        assert trainer.ref_model is not None
        assert not any(parameter.requires_grad for parameter in trainer.ref_model.parameters())
    assert list(trainer.model.peft_config) == ["default"]
    assert sum(p.numel() for p in trainer.model.parameters() if p.requires_grad) == count
    config["trainer_args"] = dict(
        per_device_train_batch_size=trainer.args.per_device_train_batch_size,
        gradient_accumulation_steps=trainer.args.gradient_accumulation_steps,
        num_generations=trainer.args.num_generations,
        max_prompt_length=trainer.args.max_prompt_length,
        max_completion_length=trainer.args.max_completion_length,
        learning_rate=trainer.args.learning_rate,
        temperature=trainer.args.temperature,
        beta=trainer.args.beta,
        loss_type=trainer.args.loss_type,
        num_iterations=trainer.args.num_iterations,
    )
    save_metadata(output, "config.json", config)
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    trainer.save_model(str(output / "adapter"))
    tok.save_pretrained(str(output / "adapter"))
    (output / "history.json").write_text(json.dumps(trainer.state.log_history, indent=2) + "\n")
    stats = dict(
        trainable_parameters=count, rows=len(train_rows), steps=args.steps,
        global_step=trainer.state.global_step, seconds=time.monotonic() - start,
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        gpu=torch.cuda.get_device_name(), seed=args.seed,
        ref_model="independent frozen SFT adapter" if reference is not None
        else "none; PeftModel.disable_adapter()",
    )
    if reference is not None:
        reference_hash_after = model_sha256(trainer.accelerator.unwrap_model(trainer.ref_model))
        assert reference_hash_after == reference_hash_before
        stats.update(reference_hash_before=reference_hash_before,
                     reference_hash_after=reference_hash_after,
                     reference_unchanged=True,
                     reference_initial_logit_max_abs_diff=initial_logit_max_abs_diff)
    save_metadata(output, "stats.json", stats)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    sft = sub.add_parser("sft")
    sft.add_argument("--data", type=Path, required=True)
    sft.add_argument("--output", type=Path, required=True)
    sft.add_argument("--seed", type=int, default=42)
    sft.add_argument("--trace", action="store_true")
    sft.add_argument("--epochs", type=int, default=1)
    sft.add_argument("--learning-rate", type=float, default=2e-5)
    sft.add_argument("--max-length", type=int)
    sft.add_argument("--save-steps", type=int, default=0)
    sft.add_argument("--lr-scheduler-type", default="linear")
    sft.add_argument("--warmup-ratio", type=float, default=0.0)
    grpo = sub.add_parser("grpo")
    grpo.add_argument("--data", type=Path, required=True)
    grpo.add_argument("--adapter", type=Path, required=True)
    grpo.add_argument("--output", type=Path, required=True)
    grpo.add_argument("--steps", type=int, default=900)
    grpo.add_argument("--seed", type=int, default=42)
    grpo.add_argument("--sft-reference", type=Path)
    grpo.add_argument("--max-completion-length", type=int, default=64)
    grpo.add_argument("--learning-rate", type=float, default=2e-5)
    args = parser.parse_args()
    (train_sft if args.mode == "sft" else train_grpo)(args)


if __name__ == "__main__":
    main()
