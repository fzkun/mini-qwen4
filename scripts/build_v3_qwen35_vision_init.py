#!/usr/bin/env python3
"""
Build Mini-Qwen4-350M-Omni v3 initialization checkpoint:
  - 100% official single-file `Qwen4MoeForConditionalGeneration`
  - Language backbone (247.23M / 98.60M active): transplanted from our trained
    `fzkun/mini-qwen4-280m-omni` (revision `grpo` or local dir)
  - Native 12-layer Vision Tower (99.8M): 151/153 tensors transplanted directly
    from Alibaba's official pretrained `Qwen/Qwen3.5-0.8B` Vision Tower
    (identical Conv3d patch_embed, 2304 pos_embed, 12x 2D-RoPE ViT blocks,
    merger.norm, merger.linear_fc1; only merger.linear_fc2 [3072->768] is freshly
    initialized to project into our 768-d language hidden space).
"""

from __future__ import annotations

import argparse
import os
import sys

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors.torch import load_file

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mini_qwen4.modeling import build_mini_qwen4_model, build_qwen4_image_processor, summarize_model_params


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/mini_qwen4_omni_350m.json")
    parser.add_argument("--tokenizer_dir", default="tokenizer")
    parser.add_argument("--llm_repo", default="fzkun/mini-qwen4-280m-omni")
    parser.add_argument("--llm_revision", default="grpo")
    parser.add_argument("--vision_repo", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--out_dir", default="out/omni_350m_v3_init")
    parser.add_argument("--min_pixels", type=int, default=65536)   # 256x256
    parser.add_argument("--max_pixels", type=int, default=147456)  # 384x384
    args = parser.parse_args()

    print(f"🏗️  Building fresh Qwen4MoeForConditionalGeneration from {args.config}...", flush=True)
    model, tokenizer = build_mini_qwen4_model(
        config_path=args.config,
        tokenizer_dir=args.tokenizer_dir,
        from_pretrained=None,
        device="cpu",
        use_kernels=False,
        dtype=torch.float32,
    )
    target_sd = model.state_dict()

    # 1. Transplant trained Mini-Qwen4 language backbone (247.23M) via official HF loader
    #    (properly handles fused 3D MoE expert tensors vs saved per-expert safetensors!)
    if os.path.isdir(args.llm_repo):
        llm_dir = args.llm_repo
    else:
        print(f"📥 Downloading LLM backbone {args.llm_repo}@{args.llm_revision}...", flush=True)
        llm_dir = snapshot_download(
            args.llm_repo, revision=args.llm_revision, allow_patterns=["*.safetensors", "config.json"]
        )
    from transformers import Qwen4MoeForConditionalGeneration

    src_llm = Qwen4MoeForConditionalGeneration.from_pretrained(llm_dir, dtype=torch.float32, use_kernels=False)
    model.model.language_model.load_state_dict(src_llm.model.language_model.state_dict(), strict=True)
    model.lm_head.load_state_dict(src_llm.lm_head.state_dict(), strict=True)
    llm_copied = len(src_llm.model.language_model.state_dict()) + len(src_llm.lm_head.state_dict())
    del src_llm
    target_sd = model.state_dict()
    print(
        f"✅ Transplanted ALL {llm_copied} language backbone tensors (strict=True, incl. all MoE experts) "
        f"from {args.llm_repo}@{args.llm_revision}",
        flush=True,
    )

    # 2. Transplant official pretrained Qwen/Qwen3.5-0.8B native Vision Tower (151/153 tensors)
    print(f"📥 Downloading official Vision Tower from {args.vision_repo}...", flush=True)
    vis_file = hf_hub_download(args.vision_repo, "model.safetensors-00001-of-00001.safetensors")
    vis_st = load_file(vis_file, device="cpu")
    vis_copied = 0
    vis_skipped = []
    for k, v in vis_st.items():
        if not k.startswith("model.visual."):
            continue
        if k in target_sd and target_sd[k].shape == v.shape:
            target_sd[k] = v.to(target_sd[k].dtype)
            vis_copied += 1
        else:
            vis_skipped.append((k, tuple(v.shape), tuple(target_sd[k].shape) if k in target_sd else None))

    # Clean initialization for merger.linear_fc2 so initial visual feature norm ~ 1.0 (matches text embed norm)
    torch.manual_seed(42)
    if "model.visual.merger.linear_fc2.weight" in target_sd:
        w = target_sd["model.visual.merger.linear_fc2.weight"]
        torch.nn.init.normal_(w, mean=0.0, std=0.015)
        target_sd["model.visual.merger.linear_fc2.weight"] = w
    if "model.visual.merger.linear_fc2.bias" in target_sd:
        target_sd["model.visual.merger.linear_fc2.bias"] = torch.zeros_like(
            target_sd["model.visual.merger.linear_fc2.bias"]
        )

    model.load_state_dict(target_sd, strict=True)
    print(f"✅ Transplanted {vis_copied} pretrained Qwen3.5 Vision tensors (skipped {len(vis_skipped)}: {vis_skipped})", flush=True)

    stats = summarize_model_params(model)
    print(
        f"📊 Mini-Qwen4-350M-Omni Ready | Total={stats['total_m']:.2f}M "
        f"(Text={stats['text_m']:.2f}M / Active={stats['active_m']:.2f}M + Vision={stats['vision_m']:.2f}M)",
        flush=True,
    )

    # 3. Quick sanity check on real images if available
    img_proc = build_qwen4_image_processor(
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
        image_mean=[0.5, 0.5, 0.5],
        image_std=[0.5, 0.5, 0.5],
    )
    eval_dir = "dataset/eval_images"
    if not os.path.isdir(eval_dir):
        eval_dir = "dataset_v2/eval_images"
    if os.path.isdir(eval_dir):
        from PIL import Image
        imgs = sorted(f for f in os.listdir(eval_dir) if f.lower().endswith((".jpg", ".png")))
        if len(imgs) >= 2:
            model.eval()
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
            model.to(device, dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32)
            feats = []
            with torch.no_grad():
                for fn in imgs[:4]:
                    im = Image.open(os.path.join(eval_dir, fn)).convert("RGB")
                    inp = img_proc(images=[im], return_tensors="pt")
                    pv = inp["pixel_values"].to(device, dtype=model.dtype)
                    thw = inp["image_grid_thw"].to(device)
                    # Check ViT pre-merger & post-merger features
                    out = model.model.get_image_features(pv, image_grid_thw=thw, return_dict=True)
                    f = out.pooler_output[0].float()
                    feats.append((fn, f.norm(dim=-1).mean().item(), F.normalize(f.mean(dim=0), dim=-1)))
            for fn, nrm, _ in feats:
                print(f"  🔍 Init Vision Check [{fn}]: post-merger norm={nrm:.3f}", flush=True)
            c01 = float((feats[0][2] * feats[1][2]).sum().item())
            print(f"  🔍 Cross-image cosine({feats[0][0]}, {feats[1][0]}) = {c01:.4f}", flush=True)
            model.to("cpu")

    os.makedirs(args.out_dir, exist_ok=True)
    model.to(dtype=torch.bfloat16).save_pretrained(args.out_dir)
    tokenizer.save_pretrained(args.out_dir)
    img_proc.save_pretrained(args.out_dir)
    print(f"💾 Saved v3 init checkpoint -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
