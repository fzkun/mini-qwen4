#!/usr/bin/env python3
"""
Mini-Qwen4 Interactive Web Demo (Pure Text Chat + Multimodal Vision-Language)

Supports BOTH:
  1. Official Unified Native Multimodal (`Qwen4MoeForConditionalGeneration`, e.g. ./out/omni_280m_final)
     -> One single model powers both pure-text streaming chat and multimodal image understanding!
  2. Legacy Dual-Model mode (`--text_model` + `--vl_model`, e.g. fzkun/mini-qwen4-moe-160m + fzkun/mini-qwen4-vl-moe-160m)

Usage:
  pip install gradio
  python3 scripts/web_demo.py --model ./out/omni_280m_final --share
"""

from __future__ import annotations

import argparse
import inspect
import json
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
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Qwen2VLImageProcessor,
    Qwen4MoeForConditionalGeneration,
    TextIteratorStreamer,
)

from mini_qwen4.modeling import build_qwen4_image_processor, is_unified_multimodal_model, summarize_model_params
from mini_qwen4.modeling_vl import MiniQwen4VLModel
from mini_qwen4.native_vl_dataset import format_native_vl_conversations
from mini_qwen4.rl.tools_sandbox import execute_tool_call, parse_tool_calls
from mini_qwen4.vl_dataset import format_vl_conversations

DEMO_TOOLS = [
    {
        "function": {
            "name": "calculate_math",
            "description": "计算数学表达式的结果，支持加减乘除、幂运算与括号",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "数学表达式，如 7109*2920"}},
                "required": ["expression"],
            },
        }
    },
    {
        "function": {
            "name": "get_current_weather",
            "description": "获取指定城市的当前天气信息",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string", "description": "城市名称，如 北京、杭州"}},
                "required": ["location"],
            },
        }
    },
    {
        "function": {
            "name": "convert_unit",
            "description": "进行常见单位换算（温度 C/F、长度 km/m、重量 kg/g/lb）",
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {"type": "number"},
                    "from_unit": {"type": "string"},
                    "to_unit": {"type": "string"},
                },
                "required": ["value", "from_unit", "to_unit"],
            },
        }
    },
]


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


def _detect_unified_dir(model_id: str) -> bool:
    if os.path.isdir(model_id):
        cfg_p = os.path.join(model_id, "config.json")
        if os.path.exists(cfg_p):
            with open(cfg_p, "r", encoding="utf-8") as f:
                raw = json.load(f)
            archs = raw.get("architectures") or []
            return "Qwen4MoeForConditionalGeneration" in archs or ("vision_config" in raw and "text_config" in raw)
    return False


def load_models(unified_id: str, text_id: str, vl_id: str, device: str, dtype: torch.dtype):
    use_kernels = bool(device.startswith("cuda") and torch.cuda.get_device_capability()[0] >= 8)

    if unified_id or _detect_unified_dir(text_id):
        target = unified_id or text_id
        print(f"⏳ Loading Official Unified Omni Model: {target} ({device}, {dtype})...", flush=True)
        tok = AutoTokenizer.from_pretrained(target)
        model = Qwen4MoeForConditionalGeneration.from_pretrained(
            target, dtype=dtype, use_kernels=use_kernels
        ).to(device)
        model.eval()
        try:
            img_proc = Qwen2VLImageProcessor.from_pretrained(target)
        except Exception:
            img_proc = build_qwen4_image_processor()
        stats = summarize_model_params(model)
        print(
            f"✅ Unified Omni Model Ready | Total: {stats['total_m']:.2f}M | "
            f"Text: {stats['text_m']:.2f}M (Active {stats['active_m']:.2f}M) | Vision: {stats['vision_m']:.2f}M",
            flush=True,
        )
        return model, tok, stats, model, tok, img_proc, True

    print(f"⏳ Loading text model: {text_id} ({device}, {dtype})...", flush=True)
    tok = AutoTokenizer.from_pretrained(text_id)
    text_model = AutoModelForCausalLM.from_pretrained(text_id, dtype=dtype, use_kernels=use_kernels).to(device)
    text_model.eval()
    stats = summarize_model_params(text_model)
    print(f"✅ Text model ready | Total: {stats['total_m']:.2f}M | Active: {stats['active_m']:.2f}M", flush=True)

    vl_model, vl_tok, img_proc = None, None, None
    if vl_id:
        local_dir = vl_id
        if not os.path.isdir(vl_id):
            from huggingface_hub import snapshot_download

            print(f"⏳ Downloading VL model from HF Hub: {vl_id}...", flush=True)
            local_dir = snapshot_download(repo_id=vl_id)
        vl_model, vl_tok, img_proc = MiniQwen4VLModel.from_pretrained(
            local_dir, device=device, llm_dtype=dtype, vision_dtype=dtype
        )
        vl_model.eval()
        print(f"✅ Legacy VL model ready | Image tokens: {vl_model.num_image_tokens}", flush=True)
    return text_model, tok, stats, vl_model, vl_tok, img_proc, False


def build_ui(
    text_model,
    text_tok,
    text_stats: dict,
    vl_model,
    vl_tok,
    img_proc,
    unified_mode: bool,
    device: str,
    dtype: torch.dtype,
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

    def _run_generate(model, kwargs, streamer, err_box):
        try:
            with torch.no_grad():
                model.generate(**kwargs)
        except Exception as e:
            err_box[0] = str(e)
            streamer.end()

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

    def tool_agent_run(user_query: str, max_new_tokens: int):
        q = (user_query or "").strip()
        if not q:
            return "请输入需要测试 Function Call 的问题。", ""
        t0 = time.time()
        msgs = [{"role": "system", "content": ""}, {"role": "user", "content": q}]
        p1 = text_tok.apply_chat_template(
            msgs, tools=DEMO_TOOLS, tokenize=False, add_generation_prompt=True, open_thinking=False
        )
        enc1 = text_tok(p1, return_tensors="pt").to(device)
        with torch.no_grad():
            o1 = text_model.generate(
                **enc1,
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
                repetition_penalty=1.05,
                eos_token_id=eos_ids,
                pad_token_id=text_tok.pad_token_id or text_tok.eos_token_id,
            )
        t1 = text_tok.decode(o1[0][enc1["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        calls, bad = parse_tool_calls(t1)
        trace = [f"### 🤖 Turn 1（模型输出）\n```text\n{t1}\n```"]
        if not calls:
            dt = time.time() - t0
            note = "（检测到格式错误）" if bad else "（无需调用外部工具，已直接作答）"
            trace.append(f"### ✅ 判定 {note}")
            return "\n\n".join(trace), f"完成 | 耗时 {dt:.2f}s"

        tool_msgs = []
        exec_lines = []
        for c in calls[:4]:
            ok, res = execute_tool_call(c)
            exec_lines.append(
                f"- `{c['name']}({json.dumps(c['arguments'], ensure_ascii=False)})` → {'✅' if ok else '❌'} `{res}`"
            )
            tool_msgs.append({"role": "tool", "content": res})
        trace.append("### 🛠️ 沙箱真实执行返回（`<tool_response>`）\n" + "\n".join(exec_lines))

        msgs.append({"role": "assistant", "content": "", "tool_calls": [{"function": c} for c in calls[:4]]})
        msgs.extend(tool_msgs)
        p2 = text_tok.apply_chat_template(
            msgs, tools=DEMO_TOOLS, tokenize=False, add_generation_prompt=True, open_thinking=False
        )
        enc2 = text_tok(p2, return_tensors="pt").to(device)
        with torch.no_grad():
            o2 = text_model.generate(
                **enc2,
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
                repetition_penalty=1.08,
                eos_token_id=eos_ids,
                pad_token_id=text_tok.pad_token_id or text_tok.eos_token_id,
            )
        t2 = text_tok.decode(o2[0][enc2["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        trace.append(f"### 💬 Turn 2（读取工具结果后的最终答复）\n{t2}")
        dt = time.time() - t0
        return "\n\n".join(trace), f"✅ 双轮 Function Call 闭环完成 | 耗时 {dt:.2f}s"

    def vl_infer(
        image: Optional[Image.Image],
        prompt_text: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        repetition_penalty: float,
    ):
        if vl_model is None:
            return "未加载多模态模型。", ""
        if image is None:
            return "请先上传或点击下方样例图片。", ""

        q = (prompt_text or "请详细描述这张图片的内容。").strip()
        if "<image>" not in q:
            q = "<image>\n" + q

        rgb = image.convert("RGB")
        t0 = time.time()

        if unified_mode or is_unified_multimodal_model(vl_model):
            vis = img_proc(images=[rgb], return_tensors="pt")
            pv = vis["pixel_values"].to(device, dtype=dtype)
            thw = vis["image_grid_thw"].to(device)
            merge = getattr(img_proc, "merge_size", 2)
            n_img_tok = int(thw[0, 0] * (thw[0, 1] // merge) * (thw[0, 2] // merge))
            convs = format_native_vl_conversations([{"role": "user", "content": q}], num_image_tokens=n_img_tok)
            prompt = vl_tok.apply_chat_template(
                convs, tokenize=False, add_generation_prompt=True, open_thinking=False
            )
            enc = vl_tok(prompt, return_tensors="pt").to(device)
            mm_types = torch.zeros_like(enc["input_ids"], dtype=torch.int32)
            mm_types[enc["input_ids"] == int(vl_model.config.image_token_id)] = 1
            with torch.no_grad():
                out = vl_model.generate(
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                    pixel_values=pv,
                    image_grid_thw=thw,
                    mm_token_type_ids=mm_types,
                    max_new_tokens=int(max_new_tokens),
                    do_sample=(temperature > 0.05),
                    temperature=max(float(temperature), 1e-4),
                    top_p=float(top_p),
                    repetition_penalty=float(repetition_penalty),
                    eos_token_id=eos_ids,
                    pad_token_id=vl_tok.pad_token_id or vl_tok.eos_token_id,
                )
            gen_ids = out[:, enc["input_ids"].shape[1] :]
        else:
            pv = img_proc(images=rgb, return_tensors="pt")["pixel_values"].to(device)
            convs = format_vl_conversations([{"role": "user", "content": q}], vl_model.num_image_tokens)
            prompt = vl_tok.apply_chat_template(
                convs, tokenize=False, add_generation_prompt=True, open_thinking=False
            )
            enc = vl_tok(prompt, return_tensors="pt").to(device)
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

    arch_label = (
        f"原生统一多模态 `Qwen4MoeForConditionalGeneration`（Total `{text_stats['total_m']:.2f}M` = "
        f"Text `{text_stats['text_m']:.2f}M` / Active `{text_stats['active_m']:.2f}M` + Vision `{text_stats['vision_m']:.2f}M`）"
        if unified_mode
        else f"`Qwen4MoeForCausalLM`（Total `{text_stats['total_m']:.2f}M` / Active `{text_stats['active_m']:.2f}M`）"
    )

    with gr.Blocks(title="Mini-Qwen4 在线实测台") as demo:
        gr.Markdown(f"# 🚀 Mini-Qwen4 在线实测台\n{arch_label} · 运行设备：`{device}`")

        with gr.Tabs():
            with gr.Tab("💬 纯文本对话"):
                with gr.Row():
                    with gr.Column(scale=4):
                        cb_kwargs = {"height": 440, "label": "对话窗口"}
                        if "type" in inspect.signature(gr.Chatbot.__init__).parameters:
                            cb_kwargs["type"] = "messages"
                        chatbot = gr.Chatbot(**cb_kwargs)
                        with gr.Row():
                            msg_box = gr.Textbox(
                                placeholder="输入问题按回车发送，例如：北京是哪个国家的首都？",
                                show_label=False,
                                scale=5,
                            )
                            send_btn = gr.Button("发送", variant="primary", scale=1)
                            clear_btn = gr.Button("清空", scale=1)
                        speed_md = gr.Markdown("等待输入...")

                        gr.Examples(
                            examples=[
                                ["你好，请介绍一下你自己。"],
                                ["1+1等于几？"],
                                ["北京是哪个国家的首都？"],
                                ["水在标准大气压下的沸点是多少摄氏度？"],
                                ["Python如何反转一个列表？"],
                                ["写一首关于春天的五言绝句。"],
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
                        s_max = gr.Slider(32, 512, value=256, step=16, label="max_new_tokens")
                        s_temp = gr.Slider(0.0, 1.5, value=0.6, step=0.05, label="temperature")
                        s_topp = gr.Slider(0.1, 1.0, value=0.9, step=0.05, label="top_p")
                        s_rep = gr.Slider(1.0, 1.5, value=1.1, step=0.05, label="repetition_penalty")

                inputs_chat = [msg_box, chatbot, sys_box, s_max, s_temp, s_topp, s_rep]
                outputs_chat = [chatbot, msg_box, speed_md]
                send_btn.click(chat_stream, inputs=inputs_chat, outputs=outputs_chat)
                msg_box.submit(chat_stream, inputs=inputs_chat, outputs=outputs_chat)
                clear_btn.click(lambda: ([], "", "已清空对话。"), outputs=outputs_chat)

            with gr.Tab("🛠️ Function Call 工具沙箱"):
                gr.Markdown(
                    "内置 3 个严格 Schema 沙箱工具：`calculate_math`、`get_current_weather`、`convert_unit`。"
                    "实时展示 **Turn 1 `<tool_call>` → 沙箱执行 `<tool_response>` → Turn 2 最终答复** 全闭环。"
                )
                with gr.Row():
                    tool_q = gr.Textbox(label="提问内容", value="算算 7109*2920", scale=4)
                    tool_max = gr.Slider(48, 256, value=144, step=16, label="max_new_tokens", scale=1)
                    tool_btn = gr.Button("🚀 运行 Function Call", variant="primary", scale=1)
                tool_out = gr.Markdown("点击按钮测试 Function Call...")
                tool_status = gr.Markdown("")
                gr.Examples(
                    examples=[
                        ["算算 7109*2920"],
                        ["帮我算一下(771-242)+84*27等于多少，另外算一下14**2等于多少"],
                        ["帮我查一下杭州现在的天气怎么样？"],
                        ["请把 25 摄氏度换算成华氏度。"],
                        ["北京是哪个国家的首都？"],
                    ],
                    inputs=tool_q,
                    label="Function Call 测试样例（含单/多工具算术、天气、单位换算与负样本）",
                )
                tool_btn.click(tool_agent_run, inputs=[tool_q, tool_max], outputs=[tool_out, tool_status])

            with gr.Tab("🖼️ 多模态识图"):
                with gr.Row():
                    with gr.Column(scale=2):
                        img_in = gr.Image(type="pil", label="上传或拖拽图片", height=360)
                        vl_prompt = gr.Textbox(label="提问内容", value="请详细描述这张图片的内容。")
                        vl_btn = gr.Button("🔍 开始识图", variant="primary")
                    with gr.Column(scale=3):
                        vl_out = gr.Textbox(label="模型回答", lines=12)
                        vl_speed = gr.Markdown("等待上传图片...")
                        with gr.Row():
                            v_max = gr.Slider(32, 320, value=160, step=16, label="max_new_tokens")
                            v_temp = gr.Slider(0.0, 1.2, value=0.5, step=0.05, label="temperature")
                            v_topp = gr.Slider(0.1, 1.0, value=0.9, step=0.05, label="top_p")
                            v_rep = gr.Slider(1.0, 1.5, value=1.1, step=0.05, label="repetition_penalty")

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
    parser = argparse.ArgumentParser(description="Mini-Qwen4 Interactive Gradio Web UI")
    parser.add_argument(
        "--model",
        type=str,
        default="./out/omni_280m_final" if os.path.isdir("./out/omni_280m_final") else "",
        help="Unified native Qwen4MoeForConditionalGeneration checkpoint dir or HF repo",
    )
    parser.add_argument(
        "--text_model",
        type=str,
        default="./out/grpo_160m_full" if os.path.isdir("./out/grpo_160m_full") else "fzkun/mini-qwen4-moe-160m",
        help="Legacy text-only checkpoint dir or HF repo id",
    )
    parser.add_argument(
        "--vl_model",
        type=str,
        default="./out/vl_160m_full_sft" if os.path.isdir("./out/vl_160m_full_sft") else "fzkun/mini-qwen4-vl-moe-160m",
        help="Legacy VL checkpoint dir or HF repo id",
    )
    parser.add_argument("--sample_image_dir", type=str, default="./eval_images/dataset/eval_images")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Create public gradio.live share URL")
    args = parser.parse_args()

    device, dtype = resolve_device_and_dtype(args.device)
    text_model, text_tok, text_stats, vl_model, vl_tok, img_proc, unified = load_models(
        args.model, args.text_model, args.vl_model, device, dtype
    )

    demo = build_ui(
        text_model=text_model,
        text_tok=text_tok,
        text_stats=text_stats,
        vl_model=vl_model,
        vl_tok=vl_tok,
        img_proc=img_proc,
        unified_mode=unified,
        device=device,
        dtype=dtype,
        sample_image_dir=args.sample_image_dir,
    )
    demo.queue().launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
