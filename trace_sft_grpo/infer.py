"""Greedy validation or test prediction, preserving exact model responses."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import time
from pathlib import Path

import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import (ROOT, MODEL, REVISION, MAX_NEW_TOKENS, INVALID_ANSWER,
                    messages, parse_answer, read_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=['validation', 'test'], default='validation')
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--max-new-tokens', type=int, default=MAX_NEW_TOKENS)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    if args.max_new_tokens < 1:
        parser.error('--max-new-tokens must be positive')
    data_path = ROOT / 'data' / f'{args.split}.csv'
    rows = read_rows(data_path)
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    dtype = torch.bfloat16 if device.type == 'cuda' else torch.float32
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side='left')
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION,
        torch_dtype=dtype, attn_implementation='sdpa').to(device)
    adapter_parameters = 0
    if args.adapter:
        cfg = PeftConfig.from_pretrained(args.adapter)
        if cfg.base_model_name_or_path != MODEL or cfg.peft_type != 'LORA':
            raise ValueError('Expected a LoRA adapter for the specified Instruct model')
        if cfg.bias != 'none' or cfg.modules_to_save:
            raise ValueError('Only LoRA parameters may be adapted')
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
        adapter_parameters = sum(p.numel() for n, p in model.named_parameters() if 'lora_' in n)
        if not 0 < adapter_parameters <= 1_000_000:
            raise ValueError(f'Adapter parameter budget exceeded: {adapter_parameters}')
    model.requires_grad_(False).eval()
    generation = dict(do_sample=False, num_beams=1, num_return_sequences=1,
        max_new_tokens=args.max_new_tokens, pad_token_id=tok.pad_token_id,
        use_cache=True)
    config = dict(model=MODEL, revision=REVISION, split=args.split,
        adapter=str(args.adapter.resolve()) if args.adapter else None,
        adapter_parameters=adapter_parameters, dtype=str(dtype), batch_size=args.batch_size,
        messages_template=messages('{expression}'),
        generation_overrides=generation, base_generation=model.generation_config.to_dict(),
        parser='supplied starter/reward.py; invalid mapped to None',
        data_sha256=hashlib.sha256(data_path.read_bytes()).hexdigest(),
        code_sha256={f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest()
                     for f in ['common.py', 'infer.py', 'starter/reward.py']},
        versions={p: importlib.metadata.version(p) for p in ['torch', 'transformers', 'peft']},
        device=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU')
    (args.out / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    results = []
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    with torch.inference_mode(), (args.out / 'responses.jsonl').open('w') as output:
        for offset in range(0, len(rows), args.batch_size):
            batch = rows[offset:offset + args.batch_size]
            prompts = [tok.apply_chat_template(messages(r['expression']), tokenize=False,
                                               add_generation_prompt=True) for r in batch]
            inputs = tok(prompts, add_special_tokens=False, padding=True, return_tensors='pt').to(device)
            generated = model.generate(**inputs, **generation)
            texts = tok.batch_decode(generated[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
            for row, text in zip(batch, texts):
                answer = parse_answer(text)
                result = dict(id=row['id'], expression=row['expression'], difficulty=row['difficulty'],
                              response=text, prediction=answer, valid=answer is not None)
                if args.split == 'validation':
                    result.update(answer=int(row['answer']), correct=answer == int(row['answer']))
                results.append(result)
                output.write(json.dumps(result) + '\n')
            output.flush()
            print(f'{len(results)}/{len(rows)}', flush=True)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    metrics = dict(rows=len(results), valid=sum(r['valid'] for r in results),
                   inference_seconds=time.perf_counter() - start)
    if device.type == 'cuda':
        metrics['peak_allocated_gib'] = torch.cuda.max_memory_allocated(device) / 2**30
    if args.split == 'validation':
        for name in ['all', 'easy', 'medium', 'hard']:
            subset = [r for r in results if name == 'all' or r['difficulty'] == name]
            metrics[name] = dict(rows=len(subset), correct=sum(r['correct'] for r in subset),
                                 accuracy=sum(r['correct'] for r in subset) / len(subset))
    else:
        template = read_rows(ROOT / 'data/sample_submission.csv')
        predictions = {r['id']: r['prediction'] for r in results}
        if set(predictions) != {r['id'] for r in template}:
            raise ValueError('Predicted IDs do not match the sample submission')
        with (args.out / 'submission.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=['id', 'answer'])
            writer.writeheader()
            writer.writerows(dict(id=r['id'], answer=predictions[r['id']]
                if predictions[r['id']] is not None else INVALID_ANSWER) for r in template)
    (args.out / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == '__main__':
    main()
