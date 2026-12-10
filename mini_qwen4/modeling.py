import json
import os
from typing import Dict, Optional, Tuple, Union

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Qwen2VLImageProcessor,
    Qwen4MoeConfig,
    Qwen4MoeForCausalLM,
    Qwen4MoeForConditionalGeneration,
    Qwen4MoeTextConfig,
    Qwen4MoeVisionConfig,
)

MiniQwen4ModelType = Union[Qwen4MoeForCausalLM, Qwen4MoeForConditionalGeneration]


def load_tokenizer(tokenizer_dir: str):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def build_qwen4_image_processor(
    min_pixels: int = 128 * 128,
    max_pixels: int = 256 * 256,
    patch_size: int = 16,
    temporal_patch_size: int = 2,
    merge_size: int = 2,
    image_mean=None,
    image_std=None,
) -> Qwen2VLImageProcessor:
    kwargs = dict(
        patch_size=patch_size,
        temporal_patch_size=temporal_patch_size,
        merge_size=merge_size,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )
    if image_mean is not None:
        kwargs["image_mean"] = list(image_mean)
    if image_std is not None:
        kwargs["image_std"] = list(image_std)
    return Qwen2VLImageProcessor(**kwargs)


def is_unified_multimodal_model(model: torch.nn.Module) -> bool:
    if isinstance(model, Qwen4MoeForConditionalGeneration):
        return True
    cfg = getattr(model, "config", None)
    return cfg is not None and hasattr(cfg, "vision_config") and hasattr(cfg, "text_config")


def get_text_config(model: torch.nn.Module):
    cfg = model.config
    return getattr(cfg, "text_config", cfg)


def summarize_model_params(model: torch.nn.Module) -> Dict[str, float]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    ple = sum(p.numel() for n, p in model.named_parameters() if "ple" in n or "ngram" in n)
    vision = sum(p.numel() for n, p in model.named_parameters() if ".visual." in n or n.startswith("visual."))
    routed_experts = sum(
        p.numel() for n, p in model.named_parameters() if "experts" in n and "shared" not in n
    )
    tcfg = get_text_config(model)
    n_exp = getattr(tcfg, "num_experts", 1) or 1
    top_k = getattr(tcfg, "num_experts_per_tok", 1) or 1
    text_total = total - vision
    active = text_total - routed_experts * (1.0 - top_k / n_exp)
    return {
        "total_m": total / 1e6,
        "trainable_m": trainable / 1e6,
        "text_m": text_total / 1e6,
        "vision_m": vision / 1e6,
        "active_m": active / 1e6,
        "routed_experts_m": routed_experts / 1e6,
        "ple_m": ple / 1e6,
    }


def _is_unified_config_dict(raw_cfg: dict) -> bool:
    archs = raw_cfg.get("architectures") or []
    return (
        "Qwen4MoeForConditionalGeneration" in archs
        or ("vision_config" in raw_cfg and "text_config" in raw_cfg)
    )


def _strip_doc_keys(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if k.startswith("_"):
            continue
        out[k] = _strip_doc_keys(v) if isinstance(v, dict) else v
    return out


def build_mini_qwen4_model(
    config_path: str,
    tokenizer_dir: str,
    from_pretrained: Optional[str] = None,
    device: str = "cuda:0",
    use_kernels: Optional[bool] = None,
    dtype: torch.dtype = torch.float32,
) -> Tuple[MiniQwen4ModelType, AutoTokenizer]:
    tokenizer = load_tokenizer(tokenizer_dir)

    if from_pretrained and os.path.isdir(from_pretrained):
        # T4 (sm_75) 上 Triton FLA kernel 可能编译极慢或卡死，默认仅在 sm>=80 (L4/A100/H100) 开启
        if use_kernels is None:
            use_kernels = bool(
                torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
            )
        cfg_file = os.path.join(from_pretrained, "config.json")
        is_unified = False
        if os.path.exists(cfg_file):
            with open(cfg_file, "r", encoding="utf-8") as f:
                is_unified = _is_unified_config_dict(json.load(f))
        if is_unified:
            model = Qwen4MoeForConditionalGeneration.from_pretrained(
                from_pretrained, dtype=dtype, use_kernels=use_kernels
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                from_pretrained, dtype=dtype, use_kernels=use_kernels
            )
    else:
        with open(config_path, "r", encoding="utf-8") as f:
            raw_cfg = json.load(f)
        cfg_dict = _strip_doc_keys(raw_cfg)
        if _is_unified_config_dict(cfg_dict):
            text_dict = dict(cfg_dict["text_config"])
            text_dict["vocab_size"] = len(tokenizer)
            text_dict["bos_token_id"] = tokenizer.bos_token_id
            text_dict["eos_token_id"] = tokenizer.eos_token_id
            text_dict["pad_token_id"] = tokenizer.pad_token_id
            vision_dict = dict(cfg_dict["vision_config"])
            text_cfg = Qwen4MoeTextConfig(**text_dict)
            vision_cfg = Qwen4MoeVisionConfig(**vision_dict)
            config = Qwen4MoeConfig(
                text_config=text_cfg,
                vision_config=vision_cfg,
                vision_start_token_id=cfg_dict.get(
                    "vision_start_token_id", tokenizer.convert_tokens_to_ids("<|vision_start|>")
                ),
                vision_end_token_id=cfg_dict.get(
                    "vision_end_token_id", tokenizer.convert_tokens_to_ids("<|vision_end|>")
                ),
                image_token_id=cfg_dict.get(
                    "image_token_id", tokenizer.convert_tokens_to_ids("<|image_pad|>")
                ),
                video_token_id=cfg_dict.get(
                    "video_token_id", tokenizer.convert_tokens_to_ids("<|video_pad|>")
                ),
                tie_word_embeddings=cfg_dict.get("tie_word_embeddings", False),
            )
            model = Qwen4MoeForConditionalGeneration(config)
        else:
            cfg_dict["vocab_size"] = len(tokenizer)
            cfg_dict["bos_token_id"] = tokenizer.bos_token_id
            cfg_dict["eos_token_id"] = tokenizer.eos_token_id
            cfg_dict["pad_token_id"] = tokenizer.pad_token_id
            config = Qwen4MoeTextConfig(**cfg_dict)
            model = Qwen4MoeForCausalLM(config)

    model = model.to(device)
    return model, tokenizer
