"""Check the advertised q/v rank-8 parameter budget without allocating weights."""
import json
from accelerate import init_empty_weights
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM
from common import ROOT, MODEL, REVISION


def main():
    cfg = AutoConfig.from_pretrained(MODEL, revision=REVISION)
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(cfg)
        model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16,
            target_modules=['q_proj', 'v_proj'], lora_dropout=0,
            bias='none', task_type='CAUSAL_LM'))
    trainable = [(name, p.numel()) for name, p in model.named_parameters() if p.requires_grad]
    assert all('lora_' in name for name, _ in trainable)
    count = sum(n for _, n in trainable)
    assert count == 540672 and count <= 1000000
    result = dict(model=MODEL, revision=REVISION, layers=cfg.num_hidden_layers,
        rank=8, alpha=16, target_modules=['q_proj', 'v_proj'],
        trainable_parameters=count, base_frozen=True,
        check='PEFT model construction on meta device; no training')
    out = ROOT / 'results/lora_setup.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
