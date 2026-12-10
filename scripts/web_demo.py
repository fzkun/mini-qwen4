#!/usr/bin/env python3
"""
Mini-Qwen4-MoE Interactive Web Demo (Pure Text Chat + Multimodal Vision-Language)

Supports both local checkpoints (e.g. ./out/grpo_160m_full & ./out/vl_160m_full_sft)
and Hugging Face Hub repos (fzkun/mini-qwen4-moe-160m & fzkun/mini-qwen4-vl-moe-160m).

Usage:
  pip install gradio
  python3 scripts/web_demo.py \
    --text_model ./out/grpo_160m_full \
    --vl_model ./out/vl_160m_full_sft \
    --share
"""

from __future__ import annotations

import argparse
import inspect
import os
import sys
import threading
import time
import warnings
from typing import List, Optional, Tuple

warnings.filterwarnings("ignore")

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

from mini_qwen4.modeling import summarize_model_params
from mini_qwen4.modeling_vl import MiniQwen4VLModel
from mini_qwen4.vl_dataset import format_vl_conversations


def resolve_device_and_dtype(device_arg: str) -> Tuple[str, torch.dtype]:
    if device_arg == "auto":
        if torch.cuda.is_available():
            device = "cuda:0"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = device_arg

    if device.startswith("cuda"):
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    elif device == "mps":
        dtype = torch.float16
    else:
        dtype = torch.float32
    return device, dtype


def load_text_model(model_id: str, device: str, dtype: torch.dtype):
    print(f"⏳ Loading text model: {model_id} ({device}, {dtype})...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device)
    if not device.startswith("cuda") or torch.cuda.get_device_capability()[0] < 8:
        model.config.use_kernels = False
    model.eval()
    stats = summarize_model_params(model)
    print(
        f"✅ Text model ready | Total: {stats['total_m']:.2f}M | Active: {stats['active_m']:.2f}M",
        flush=True,
    )
    return model, tok, stats


def load_vl_model(model_id: str, device: str, dtype: torch.dtype):
    if not model_id:
        return None, None, None
    # Support downloading Hugging Face VL repo snapshot if not a local dir
    local_dir = model_id
    if not os.path.isdir(model_id):
        from huggingface_hub import snapshot_download

        print(f"⏳ Downloading VL model from HF Hub: {model_id}...", flush=True)
        local_dir = snapshot_download(repo_id=model_id)
    print(f"⏳ Loading VL model: {local_dir} ({device}, {dtype})...", flush=True)
    vl_model, vl_tok, img_proc = MiniQwen4VLModel.from_pretrained(
        local_dir, device=device, llm_dtype=dtype, vision_dtype=dtype
    )
    if not device.startswith("cuda") or torch.cuda.get_device_capability()[0] < 8:
        vl_model.llm.config.use_kernels = False
    vl_model.eval()
    print(f"✅ VL model ready | Image tokens: {vl_model.num_image_tokens}", flush=True)
    return vl_model, vl_tok, img_proc


def build_ui(
    text_model,
    text_tok,
    text_stats: dict,
    vl_model,
    vl_tok,
    img_proc,
    device: str,
    sample_image_dir: str,
):
    import gradio as gr

    eos_ids = [text_tok.eos_token_id]
    im_end = text_tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0 and im_end not in eos_ids:
        eos_ids.append(im_end)

    def _history_to_messages(history) -> List[dict]:
        msgs: List[dict] = []
        for item in history or []:
            if isinstance(item, dict) and "role" in item:
                content = item.get("content", "")
                if isinstance(content, list):
                    content = "".join(
                        p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
                    )
                msgs.append({"role": item["role"], "content": str(content)})
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                u, a = item
                if u:
                    msgs.append({"role": "user", "content": str(u)})
                if a:
                    msgs.append({"role": "assistant", "content": str(a)})
        return msgs

    def chat_stream(
        user_msg: str,
        history,
        system_prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        repetition_penalty: float,
    ):
        user_msg = (user_msg or "").strip()
        if not user_msg:
            yield history, "", "请输入问题。"
            return

        msgs = []
        if system_prompt.strip():
            msgs.append({"role": "system", "content": system_prompt.strip()})
        msgs.extend(_history_to_messages(history))
        msgs.append({"role": "user", "content": user_msg})

        prompt = text_tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, open_thinking=False
        )
        enc = text_tok(prompt, return_tensors="pt").to(device)

        streamer = TextIteratorStreamer(text_tok, skip_prompt=True, skip_special_tokens=True)
        gen_kwargs = dict(
            **enc,
            max_new_tokens=int(max_new_tokens),
            do_sample=(temperature > 0.05),
            temperature=max(float(temperature), 1e-4),
            top_p=float(top_p),
            repetition_penalty=float(repetition_penalty),
            eos_token_id=eos_ids,
            pad_token_id=text_tok.pad_token_id or text_tok.eos_token_id,
            streamer=streamer,
        )

        # Build updated Gradio messages list (compatible with both Gradio 5 & 6)
        new_hist = list(history or [])
        new_hist.append({"role": "user", "content": user_msg})
        new_hist.append({"role": "assistant", "content": ""})

        err_box: List[Optional[str]] = [None]
        t0 = time.time()
        thread = threading.Thread(
            target=lambda: _run_generate(text_model, gen_kwargs, streamer, err_box),
            daemon=True,
        )
        thread.start()

        acc = ""
        n_chunks = 0
        for piece in streamer:
            acc += piece
            n_chunks += 1
            new_hist[-1]["content"] = acc
            dt = max(time.time() - t0, 1e-6)
            yield new_hist, "", f"⚡ 生成中... {n_chunks} tokens | {n_chunks / dt:.1f} tok/s"

        thread.join(timeout=2.0)
        if err_box[0]:
            new_hist[-1]["content"] = f"[生成出错] {err_box[0]}"
            yield new_hist, "", f"❌ 出错：{err_box[0]}"
            return
        dt = max(time.time() - t0, 1e-6)
        tok_count = len(text_tok.encode(acc, add_special_tokens=False))
        yield new_hist, "", f"✅ 完成 | {tok_count} tokens | 耗时 {dt:.2f}s | {tok_count / dt:.1f} tok/s"

    def _run_generate(model, kwargs, streamer, err_box):
        try:
            with torch.no_grad():
                model.generate(**kwargs)
        except Exception as e:
            err_box[0] = str(e)
            streamer.end()

    def vl_infer(
        image: Optional[Image.Image],
        prompt_text: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        repetition_penalty: float,
    ):
        if vl_model is None:
            return "未加载多模态模型（请通过 --vl_model 指定路径或 HF 仓库）。", ""
        if image is None:
            return "请先上传或点击下方样例图片。", ""

        q = (prompt_text or "请详细描述这张图片的内容。").strip()
        if "<image>" not in q:
            q = q + "<image>"

        rgb = image.convert("RGB")
        pv = img_proc(images=rgb, return_tensors="pt")["pixel_values"].to(device)
        convs = format_vl_conversations([{"role": "user", "content": q}], vl_model.num_image_tokens)
        prompt = vl_tok.apply_chat_template(
            convs, tokenize=False, add_generation_prompt=True, open_thinking=False
        )
        enc = vl_tok(prompt, return_tensors="pt").to(device)

        t0 = time.time()
        with torch.no_grad():
            gen_ids = vl_model.generate(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                pixel_values=pv,
                max_new_tokens=int(max_new_tokens),
                temperature=float(temperature),
                top_p=float(top_p),
                repetition_penalty=float(repetition_penalty),
            )
        ans = vl_tok.decode(gen_ids[0], skip_special_tokens=True).strip()
        dt = max(time.time() - t0, 1e-6)
        n_tok = int(gen_ids.shape[1])
        return ans, f"✅ 完成 | {n_tok} tokens | 耗时 {dt:.2f}s | {n_tok / dt:.1f} tok/s"

    sample_images = []
    if sample_image_dir and os.path.isdir(sample_image_dir):
        for fn in sorted(os.listdir(sample_image_dir)):
            if fn.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                sample_images.append([os.path.join(sample_image_dir, fn), "请详细描述这张图片的内容。"])

    with gr.Blocks(title="Mini-Qwen4-MoE-160M 实测台") as demo:
        gr.Markdown(
            f"""
            # 🚀 Mini-Qwen4-MoE-160M 在线实测台
            原生 `Qwen4MoeForCausalLM` 架构（**Total `{text_stats['total_m']:.2f}M` / Active `{text_stats['active_m']:.2f}M`** · 12 层 3:1 Gated DeltaNet + QSA · 16 选 2 MoE + Shared Expert · PLE）· 运行设备：`{device}`
            """
        )

        with gr.Tabs():
            with gr.Tab("💬 纯文本对话（Mini-Qwen4-MoE-160M）"):
                with gr.Row():
                    with gr.Column(scale=4):
                        cb_kwargs = {"height": 440, "label": "对话窗口"}
                        if "type" in inspect.signature(gr.Chatbot.__init__).parameters:
                            cb_kwargs["type"] = "messages"
                        chatbot = gr.Chatbot(**cb_kwargs)
                        with gr.Row():
                            msg_box = gr.Textbox(
                                placeholder="输入问题按回车发送，例如：解释什么是机器学习。",
                                show_label=False,
                                scale=5,
                            )
                            send_btn = gr.Button("发送", variant="primary", scale=1)
                            clear_btn = gr.Button("清空", scale=1)
                        speed_md = gr.Markdown("等待输入...")

                        gr.Examples(
                            examples=[
                                ["你好，请介绍一下你自己。"],
                                ["为什么天空是蓝色的？"],
                                ["水在标准大气压下的沸点是多少摄氏度？"],
                                ["解释什么是机器学习。"],
                                ["请用简单的语言解释什么是光合作用。"],
                                ["如果明天下雨，我出门需要注意什么？"],
                            ],
                            inputs=msg_box,
                            label="一键快捷测试题",
                        )

                    with gr.Column(scale=1):
                        sys_box = gr.Textbox(
                            label="System Prompt（可选）",
                            value="",
                            placeholder="留空则使用默认对话模板",
                            lines=2,
                        )
                        s_max = gr.Slider(32, 512, value=220, step=16, label="max_new_tokens")
                        s_temp = gr.Slider(0.0, 1.5, value=0.7, step=0.05, label="temperature")
                        s_topp = gr.Slider(0.1, 1.0, value=0.9, step=0.05, label="top_p")
                        s_rep = gr.Slider(1.0, 1.5, value=1.1, step=0.05, label="repetition_penalty")

                inputs_chat = [msg_box, chatbot, sys_box, s_max, s_temp, s_topp, s_rep]
                outputs_chat = [chatbot, msg_box, speed_md]
                send_btn.click(chat_stream, inputs=inputs_chat, outputs=outputs_chat)
                msg_box.submit(chat_stream, inputs=inputs_chat, outputs=outputs_chat)
                clear_btn.click(lambda: ([], "", "已清空对话。"), outputs=outputs_chat)

            with gr.Tab("🖼️ 多模态识图（Mini-Qwen4-VL-MoE-160M）"):
                with gr.Row():
                    with gr.Column(scale=2):
                        img_in = gr.Image(type="pil", label="上传或拖拽图片", height=360)
                        vl_prompt = gr.Textbox(
                            label="提问内容",
                            value="请详细描述这张图片的内容。",
                        )
                        vl_btn = gr.Button("🔍 开始识图", variant="primary")
                    with gr.Column(scale=3):
                        vl_out = gr.Textbox(label="模型回答", lines=12)
                        vl_speed = gr.Markdown("等待上传图片...")
                        with gr.Row():
                            v_max = gr.Slider(32, 320, value=160, step=16, label="max_new_tokens")
                            v_temp = gr.Slider(0.1, 1.2, value=0.6, step=0.05, label="temperature")
                            v_topp = gr.Slider(0.1, 1.0, value=0.9, step=0.05, label="top_p")
                            v_rep = gr.Slider(1.0, 1.5, value=1.15, step=0.05, label="repetition_penalty")

                if sample_images:
                    gr.Examples(
                        examples=sample_images,
                        inputs=[img_in, vl_prompt],
                        label="官方多模态测试图（点击即载入）",
                    )

                vl_btn.click(
                    vl_infer,
                    inputs=[img_in, vl_prompt, v_max, v_temp, v_topp, v_rep],
                    outputs=[vl_out, vl_speed],
                )

    return demo


def main():
    parser = argparse.ArgumentParser(description="Mini-Qwen4-MoE-160M Interactive Gradio Web UI")
    parser.add_argument(
        "--text_model",
        type=str,
        default="./out/grpo_160m_full" if os.path.isdir("./out/grpo_160m_full") else "fzkun/mini-qwen4-moe-160m",
        help="Local checkpoint dir or Hugging Face repo id for text chat",
    )
    parser.add_argument(
        "--vl_model",
        type=str,
        default="./out/vl_160m_full_sft" if os.path.isdir("./out/vl_160m_full_sft") else "fzkun/mini-qwen4-vl-moe-160m",
        help="Local VL checkpoint dir or Hugging Face repo id (empty string to disable VL tab)",
    )
    parser.add_argument("--sample_image_dir", type=str, default="./eval_images/dataset/eval_images")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Create public gradio.live share URL")
    args = parser.parse_args()

    device, dtype = resolve_device_and_dtype(args.device)
    text_model, text_tok, text_stats = load_text_model(args.text_model, device, dtype)
    vl_model, vl_tok, img_proc = load_vl_model(args.vl_model, device, dtype)

    demo = build_ui(
        text_model=text_model,
        text_tok=text_tok,
        text_stats=text_stats,
        vl_model=vl_model,
        vl_tok=vl_tok,
        img_proc=img_proc,
        device=device,
        sample_image_dir=args.sample_image_dir,
    )
    demo.queue().launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
