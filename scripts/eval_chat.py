import argparse
import sys
import os
import time
import warnings

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from mini_qwen4.modeling import summarize_model_params

warnings.filterwarnings("ignore")

DEFAULT_PROMPTS = [
    "你好，请介绍一下你自己。",
    "为什么天空是蓝色的？",
    "解释什么是机器学习。",
    "推荐一些中国的特色美食。",
    "如果明天下雨，我出门需要注意什么？",
    "请用简单的语言解释什么是光合作用。",
]


def generate_once(model, tokenizer, prompt: str, args, device: str) -> None:
    if args.mode == "pretrain":
        text = tokenizer.bos_token + prompt
    else:
        conv = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(
            conv,
            tokenize=False,
            add_generation_prompt=True,
            open_thinking=bool(args.open_thinking),
        )

    inputs = tokenizer(text, return_tensors="pt", truncation=True).to(device)
    st = time.time()
    with torch.no_grad():
        prev_rl = getattr(model.config, "output_router_logits", False)
        model.config.output_router_logits = False
        out_ids = model.generate(
            inputs=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=args.temperature,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        model.config.output_router_logits = prev_rl
    gen_ids = out_ids[0][inputs["input_ids"].shape[1] :]
    resp = tokenizer.decode(gen_ids, skip_special_tokens=True)
    speed = len(gen_ids) / max(time.time() - st, 1e-6)
    print(f"💬: {prompt}")
    print(f"🧠: {resp}")
    print(f"[Speed: {speed:.1f} tokens/s | Tokens: {len(gen_ids)}]\n" + "-" * 50)


def main():
    parser = argparse.ArgumentParser(description="Mini-Qwen4-MoE Inference & Evaluation")
    parser.add_argument("--model_dir", type=str, default="./out/sft", help="HF 格式模型目录")
    parser.add_argument("--mode", type=str, default="chat", choices=["chat", "pretrain"])
    parser.add_argument("--prompt", type=str, default="", help="单条提问；留空运行内置测试题")
    parser.add_argument("--interactive", action="store_true", help="进入命令行交互对话")
    parser.add_argument("--open_thinking", type=int, default=0, choices=[0, 1])
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--repetition_penalty", type=float, default=1.15)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    dtype = torch.bfloat16 if (args.device.startswith("cuda") and torch.cuda.is_bf16_supported(including_emulation=False)) else (
        torch.float16 if args.device.startswith("cuda") else torch.float32
    )
    use_kernels = bool(
        args.device.startswith("cuda") and torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    )
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=dtype, use_kernels=use_kernels).to(args.device).eval()
    stats = summarize_model_params(model)
    print(f"✅ 已加载 Mini-Qwen4-MoE ({args.model_dir}) | Total: {stats['total_m']:.2f}M | Active: {stats['active_m']:.2f}M\n")

    if args.interactive:
        while True:
            try:
                q = input("💬: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not q or q.lower() in ("exit", "quit"):
                break
            generate_once(model, tokenizer, q, args, args.device)
    else:
        prompts = [args.prompt.strip()] if args.prompt.strip() else DEFAULT_PROMPTS
        for p in prompts:
            generate_once(model, tokenizer, p, args, args.device)


if __name__ == "__main__":
    main()
