import json
import os
from typing import Dict, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen4MoeForCausalLM, Qwen4MoeTextConfig


def load_tokenizer(tokenizer_dir: str):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def summarize_model_params(model: torch.nn.Module) -> Dict[str, float]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    ple = sum(p.numel() for n, p in model.named_parameters() if "ple" in n or "ngram" in n)
    routed_experts = sum(
        p.numel() for n, p in model.named_parameters() if "experts" in n and "shared" not in n
    )
    cfg = model.config
    n_exp = getattr(cfg, "num_experts", 1) or 1
    top_k = getattr(cfg, "num_experts_per_tok", 1) or 1
    active = total - routed_experts * (1.0 - top_k / n_exp)
    return {
        "total_m": total / 1e6,
        "trainable_m": trainable / 1e6,
        "active_m": active / 1e6,
        "routed_experts_m": routed_experts / 1e6,
        "ple_m": ple / 1e6,
    }


def build_mini_qwen4_model(
    config_path: str,
    tokenizer_dir: str,
    from_pretrained: Optional[str] = None,
    device: str = "cuda:0",
    use_kernels: Optional[bool] = None,
) -> Tuple[Qwen4MoeForCausalLM, AutoTokenizer]:
    tokenizer = load_tokenizer(tokenizer_dir)

    if from_pretrained and os.path.isdir(from_pretrained):
        # T4 (sm_75) 上 transformers 自动拉取的 Triton FLA kernel 可能编译极慢或卡死，默认仅在 sm>=80 (L4/A100/H100) 开启
        if use_kernels is None:
            use_kernels = bool(
                torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
            )
        model = AutoModelForCausalLM.from_pretrained(
            from_pretrained, dtype=torch.float32, use_kernels=use_kernels
        )
    else:
        with open(config_path, "r", encoding="utf-8") as f:
            raw_cfg = json.load(f)
        # Strip inline documentation keys (prefixed with "_") so exported HF config.json stays clean
        cfg_dict = {k: v for k, v in raw_cfg.items() if not k.startswith("_")}
        cfg_dict["vocab_size"] = len(tokenizer)
        cfg_dict["bos_token_id"] = tokenizer.bos_token_id
        cfg_dict["eos_token_id"] = tokenizer.eos_token_id
        cfg_dict["pad_token_id"] = tokenizer.pad_token_id
        config = Qwen4MoeTextConfig(**cfg_dict)
        model = Qwen4MoeForCausalLM(config)

    model = model.to(device)
    return model, tokenizer
