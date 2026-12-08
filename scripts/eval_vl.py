import argparse
import os
import sys
import time
import warnings

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
from PIL import Image

from mini_qwen4.modeling_vl import MiniQwen4VLModel
from mini_qwen4.vl_dataset import format_vl_conversations

warnings.filterwarnings("ignore")


def main():
    parser = argparse.ArgumentParser(description="Mini-Qwen4-VL-MoE Image Recognition Evaluation")
    parser.add_argument("--model_dir", type=str, default="./out/vl_sft")
    parser.add_argument("--image_dir", type=str, default="./eval_images/dataset/eval_images")
    parser.add_argument("--prompt", type=str, default="请详细描述这张图片的内容。<image>")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--repetition_penalty", type=float, default=1.15)
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    dtype = torch.bfloat16 if (args.device.startswith("cuda") and torch.cuda.is_bf16_supported(including_emulation=False)) else (
        torch.float16 if args.device.startswith("cuda") else torch.float32
    )
    model, tokenizer, image_processor = MiniQwen4VLModel.from_pretrained(
        args.model_dir, device=args.device, llm_dtype=dtype, vision_dtype=dtype
    )
    model.eval()
    print(f"✅ 已加载 Mini-Qwen4-VL-MoE ({args.model_dir}) | 图像 Token 数: {model.num_image_tokens}\n")

    images = sorted(
        f for f in os.listdir(args.image_dir) if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
    )
    for fname in images:
        fpath = os.path.join(args.image_dir, fname)
        img = Image.open(fpath).convert("RGB")
        pv = image_processor(images=img, return_tensors="pt")["pixel_values"].to(args.device)
        convs = format_vl_conversations([{"role": "user", "content": args.prompt}], model.num_image_tokens)
        text = tokenizer.apply_chat_template(convs, tokenize=False, add_generation_prompt=True, open_thinking=False)
        enc = tokenizer(text, return_tensors="pt").to(args.device)

        st = time.time()
        gen_ids = model.generate(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            pixel_values=pv,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
        )
        # Note: when inputs_embeds is passed to generate(), transformers returns only generated tokens
        resp = tokenizer.decode(gen_ids[0], skip_special_tokens=True)
        dt = max(time.time() - st, 1e-6)
        print(f"🖼️  图片: {fname}")
        print(f"💬 提问: {args.prompt.replace('<image>', '')}")
        print(f"🧠 回答: {resp}")
        print(f"[Speed: {gen_ids.shape[1]/dt:.1f} tok/s | Tokens: {gen_ids.shape[1]}]\n" + "-" * 55)


if __name__ == "__main__":
    main()
