#!/usr/bin/env python3
"""
Mini-Qwen4-280M-Omni — ModelScope Studio 3-Tab Interactive App
  Tab 1: Pure-Text Streaming Chat
  Tab 2: Function Call / Multi-Turn Tool Use Live Sandbox
  Tab 3: Native Multimodal Image Understanding (Qwen4MoeForConditionalGeneration)
"""

from __future__ import annotations

import ast
import inspect
import json
import math
import operator
import os
import re
import threading
import time
import warnings
from typing import Any, Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

import gradio as gr
import torch
from modelscope.hub.snapshot_download import dataset_snapshot_download, snapshot_download
from PIL import Image
from transformers import (
    AutoTokenizer,
    Qwen2VLImageProcessor,
    Qwen4MoeForConditionalGeneration,
    TextIteratorStreamer,
)

MODEL_ID = os.environ.get("MODELSCOPE_MODEL_ID", "a412657308/mini-qwen4-280m-omni")
DATASET_ID = os.environ.get("MODELSCOPE_DATASET_ID", "a412657308/mini-qwen4-omni-dataset")

# ---------------------------------------------------------------------------
# 1. Load Unified Model directly from ModelScope CDN
# ---------------------------------------------------------------------------
if torch.cuda.is_available():
    DEVICE = "cuda:0"
    DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    USE_KERNELS = torch.cuda.get_device_capability(0)[0] >= 8
else:
    DEVICE = "cpu"
    DTYPE = torch.float32
    USE_KERNELS = False

print(f"⏳ Downloading & loading {MODEL_ID} on {DEVICE} ({DTYPE})...", flush=True)
model_dir = snapshot_download(MODEL_ID)
tokenizer = AutoTokenizer.from_pretrained(model_dir)
model = Qwen4MoeForConditionalGeneration.from_pretrained(
    model_dir, dtype=DTYPE, use_kernels=USE_KERNELS
).to(DEVICE)
model.eval()

try:
    image_processor = Qwen2VLImageProcessor.from_pretrained(model_dir)
except Exception:
    image_processor = Qwen2VLImageProcessor(
        patch_size=16, temporal_patch_size=2, merge_size=2, min_pixels=128 * 128, max_pixels=256 * 256
    )

EOS_IDS = [tokenizer.eos_token_id]
_im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
if isinstance(_im_end, int) and _im_end >= 0 and _im_end not in EOS_IDS:
    EOS_IDS.append(_im_end)

TOTAL_M = sum(p.numel() for p in model.parameters()) / 1e6
VISION_M = sum(p.numel() for n, p in model.named_parameters() if ".visual." in n) / 1e6
print(f"✅ Unified Omni Model Ready | Total={TOTAL_M:.2f}M (Text={TOTAL_M-VISION_M:.2f}M + Vision={VISION_M:.2f}M)", flush=True)

SAMPLE_IMAGES: List[List[str]] = []
try:
    ds_dir = dataset_snapshot_download(DATASET_ID, allow_patterns=["eval_images/*"])
    eval_dir = os.path.join(ds_dir, "eval_images")
    if os.path.isdir(eval_dir):
        for fn in sorted(os.listdir(eval_dir)):
            if fn.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                SAMPLE_IMAGES.append([os.path.join(eval_dir, fn), "请详细描述这张图片的内容。"])
except Exception as e:
    print(f"ℹ️ Sample eval_images optional load skipped: {e}", flush=True)

# ---------------------------------------------------------------------------
# 2. Strict Safe AST Tool Sandbox (Tab 2 Function Call)
# ---------------------------------------------------------------------------
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", flags=re.S)
_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARYOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {"abs": abs, "round": round, "min": min, "max": max, "pow": pow, "sqrt": math.sqrt}
_WEATHER = {
    "北京": {"city": "北京", "condition": "晴", "temp_c": 18, "humidity": "35%"},
    "上海": {"city": "上海", "condition": "多云", "temp_c": 22, "humidity": "62%"},
    "广州": {"city": "广州", "condition": "阵雨", "temp_c": 27, "humidity": "78%"},
    "深圳": {"city": "深圳", "condition": "多云", "temp_c": 26, "humidity": "72%"},
    "杭州": {"city": "杭州", "condition": "小雨", "temp_c": 19, "humidity": "70%"},
    "成都": {"city": "成都", "condition": "阴", "temp_c": 17, "humidity": "68%"},
    "武汉": {"city": "武汉", "condition": "晴", "temp_c": 21, "humidity": "50%"},
    "东京": {"city": "东京", "condition": "晴", "temp_c": 15, "humidity": "45%"},
    "纽约": {"city": "纽约", "condition": "多云", "temp_c": 12, "humidity": "55%"},
    "伦敦": {"city": "伦敦", "condition": "小雨", "temp_c": 11, "humidity": "80%"},
}
_TIMES = {
    "北京": "2026-12-10 14:30:00 (UTC+8)",
    "上海": "2026-12-10 14:30:00 (UTC+8)",
    "东京": "2026-12-10 15:30:00 (UTC+9)",
    "伦敦": "2026-12-10 06:30:00 (UTC+0)",
    "纽约": "2026-12-10 01:30:00 (UTC-5)",
}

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
    {
        "function": {
            "name": "get_current_time",
            "description": "获取指定城市的当前时间",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string", "description": "城市名称，如 北京、东京、纽约"}},
                "required": ["location"],
            },
        }
    },
]


def _safe_math(expr: str) -> str:
    expr = str(expr).strip().replace("×", "*").replace("÷", "/").replace("^", "**")
    node = ast.parse(expr, mode="eval").body

    def _ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.UnaryOp) and type(n.op) in _UNARYOPS:
            return _UNARYOPS[type(n.op)](_ev(n.operand))
        if isinstance(n, ast.BinOp) and type(n.op) in _BINOPS:
            l, r = _ev(n.left), _ev(n.right)
            if isinstance(n.op, ast.Pow) and abs(r) > 500:
                raise ValueError("Exponent too large")
            return _BINOPS[type(n.op)](l, r)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCS:
            return _FUNCS[n.func.id](*[_ev(a) for a in n.args])
        raise ValueError(f"Unsupported op: {type(n).__name__}")

    v = _ev(node)
    if isinstance(v, float) and abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return str(v)


def _exec_tool(call: Dict[str, Any]) -> Tuple[bool, str]:
    name = str(call.get("name", "")).strip()
    args = call.get("arguments")
    if not isinstance(args, dict):
        return False, json.dumps({"error": "arguments must be an object"}, ensure_ascii=False)
    try:
        if name == "calculate_math":
            if "expression" not in args or not str(args["expression"]).strip():
                return False, json.dumps({"error": "Missing required argument 'expression'"}, ensure_ascii=False)
            res = _safe_math(args["expression"])
            return True, json.dumps({"expression": args["expression"], "result": res}, ensure_ascii=False)
        if name == "get_current_weather":
            if "location" not in args or not str(args["location"]).strip():
                return False, json.dumps({"error": "Missing required argument 'location'"}, ensure_ascii=False)
            loc = str(args["location"]).strip()
            for city, info in _WEATHER.items():
                if city in loc or loc in city:
                    return True, json.dumps(info, ensure_ascii=False)
            return True, json.dumps({"city": loc, "condition": "晴", "temp_c": 20, "humidity": "50%"}, ensure_ascii=False)
        if name == "convert_unit":
            if not ({"value", "from_unit", "to_unit"} <= set(args.keys())):
                return False, json.dumps({"error": "Missing required arguments: value, from_unit, to_unit"}, ensure_ascii=False)
            v = float(args["value"])
            fu, tu = str(args["from_unit"]).lower(), str(args["to_unit"]).lower()
            if fu in {"c", "摄氏度"} and tu in {"f", "华氏度"}:
                r = v * 9 / 5 + 32
            elif fu in {"f", "华氏度"} and tu in {"c", "摄氏度"}:
                r = (v - 32) * 5 / 9
            elif fu in {"km", "千米"} and tu in {"m", "米"}:
                r = v * 1000
            elif fu in {"kg", "千克"} and tu in {"g", "克"}:
                r = v * 1000
            elif fu in {"kg", "千克"} and tu in {"lb", "磅"}:
                r = v * 2.20462
            else:
                raise ValueError(f"Unsupported unit: {fu} -> {tu}")
            r_str = str(int(round(r))) if abs(r - round(r)) < 1e-6 else f"{r:.2f}"
            return True, json.dumps({"result": r_str, "unit": args["to_unit"]}, ensure_ascii=False)
        if name == "get_current_time":
            loc = str(args.get("location", args.get("timezone", ""))).strip()
            if not loc:
                return False, json.dumps({"error": "Missing required argument 'location'"}, ensure_ascii=False)
            for city, ts in _TIMES.items():
                if city in loc:
                    return True, json.dumps({"location": city, "time": ts}, ensure_ascii=False)
            return True, json.dumps({"location": loc, "time": "2026-12-10 14:30:00 (UTC+8)"}, ensure_ascii=False)
        return False, json.dumps({"error": f"Unknown tool: {name}"}, ensure_ascii=False)
    except Exception as e:
        return False, json.dumps({"error": str(e)}, ensure_ascii=False)


# ---------------------------------------------------------------------------
# 3. Inference Handlers
# ---------------------------------------------------------------------------
def _history_to_msgs(history) -> List[dict]:
    msgs = []
    for item in history or []:
        if isinstance(item, dict) and "role" in item:
            c = item.get("content", "")
            if isinstance(c, list):
                c = "".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")
            msgs.append({"role": item["role"], "content": str(c)})
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            if item[0]:
                msgs.append({"role": "user", "content": str(item[0])})
            if item[1]:
                msgs.append({"role": "assistant", "content": str(item[1])})
    return msgs


def chat_stream(user_msg, history, system_prompt, max_new_tokens, temperature, top_p, rep_penalty):
    user_msg = (user_msg or "").strip()
    if not user_msg:
        yield history, "", "请输入问题。"
        return

    msgs = []
    if system_prompt.strip():
        msgs.append({"role": "system", "content": system_prompt.strip()})
    msgs.extend(_history_to_msgs(history))
    msgs.append({"role": "user", "content": user_msg})

    prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, open_thinking=False)
    enc = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    gen_kwargs = dict(
        **enc,
        max_new_tokens=int(max_new_tokens),
        do_sample=(temperature > 0.05),
        temperature=max(float(temperature), 1e-4),
        top_p=float(top_p),
        repetition_penalty=float(rep_penalty),
        eos_token_id=EOS_IDS,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        streamer=streamer,
    )

    new_hist = list(history or [])
    new_hist.append({"role": "user", "content": user_msg})
    new_hist.append({"role": "assistant", "content": ""})
    err_box: List[Optional[str]] = [None]

    def _run():
        try:
            with torch.no_grad():
                model.generate(**gen_kwargs)
        except Exception as e:
            err_box[0] = str(e)
            streamer.end()

    t0 = time.time()
    th = threading.Thread(target=_run, daemon=True)
    th.start()
    acc = ""
    n = 0
    for piece in streamer:
        acc += piece
        n += 1
        new_hist[-1]["content"] = acc
        dt = max(time.time() - t0, 1e-6)
        yield new_hist, "", f"⚡ 生成中... {n} tokens | {n / dt:.1f} tok/s ({DEVICE})"
    th.join(timeout=2.0)
    if err_box[0]:
        new_hist[-1]["content"] = f"[错误] {err_box[0]}"
        yield new_hist, "", f"❌ {err_box[0]}"
        return
    dt = max(time.time() - t0, 1e-6)
    toks = len(tokenizer.encode(acc, add_special_tokens=False))
    yield new_hist, "", f"✅ 完成 | {toks} tokens | {dt:.2f}s | {toks / dt:.1f} tok/s ({DEVICE})"


def tool_agent_run(user_query: str, max_new_tokens: int):
    q = (user_query or "").strip()
    if not q:
        return "请输入需要测试 Function Call 的问题。", ""

    t0 = time.time()
    msgs = [{"role": "system", "content": ""}, {"role": "user", "content": q}]
    p1 = tokenizer.apply_chat_template(
        msgs, tools=DEMO_TOOLS, tokenize=False, add_generation_prompt=True, open_thinking=False
    )
    enc1 = tokenizer(p1, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        o1 = model.generate(
            **enc1,
            max_new_tokens=int(max_new_tokens),
            do_sample=False,
            repetition_penalty=1.05,
            eos_token_id=EOS_IDS,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    t1 = tokenizer.decode(o1[0][enc1["input_ids"].shape[1] :], skip_special_tokens=True).strip()

    calls = []
    for raw in TOOL_CALL_RE.findall(t1):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and "name" in obj and isinstance(obj.get("arguments"), dict):
                calls.append(obj)
        except Exception:
            pass

    trace = [f"### 🤖 Turn 1（模型输出）\n```text\n{t1}\n```"]
    if not calls:
        dt = time.time() - t0
        trace.append("### ✅ 判定：无需调用外部工具，已直接作答。")
        return "\n\n".join(trace), f"完成 | 耗时 {dt:.2f}s"

    tool_msgs = []
    exec_lines = []
    for c in calls[:4]:
        ok, res = _exec_tool(c)
        exec_lines.append(
            f"- `{c['name']}({json.dumps(c['arguments'], ensure_ascii=False)})` → {'✅' if ok else '❌'} `{res}`"
        )
        tool_msgs.append({"role": "tool", "content": res})
    trace.append("### 🛠️ 沙箱真实执行返回（`<tool_response>`）\n" + "\n".join(exec_lines))

    msgs.append({"role": "assistant", "content": "", "tool_calls": [{"function": c} for c in calls[:4]]})
    msgs.extend(tool_msgs)
    p2 = tokenizer.apply_chat_template(
        msgs, tools=DEMO_TOOLS, tokenize=False, add_generation_prompt=True, open_thinking=False
    )
    enc2 = tokenizer(p2, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        o2 = model.generate(
            **enc2,
            max_new_tokens=int(max_new_tokens),
            do_sample=False,
            repetition_penalty=1.08,
            eos_token_id=EOS_IDS,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    t2 = tokenizer.decode(o2[0][enc2["input_ids"].shape[1] :], skip_special_tokens=True).strip()
    trace.append(f"### 💬 Turn 2（读取工具结果后的最终答复）\n{t2}")
    dt = time.time() - t0
    return "\n\n".join(trace), f"✅ 双轮 Function Call 闭环完成 | 耗时 {dt:.2f}s"


def vl_infer(image: Optional[Image.Image], prompt_text: str, max_new_tokens: int, temperature: float):
    if image is None:
        return "请先上传图片或点击下方样例图。", ""
    q = (prompt_text or "请详细描述这张图片的内容。").strip()
    rgb = image.convert("RGB")
    t0 = time.time()
    vis = image_processor(images=[rgb], return_tensors="pt")
    pv = vis["pixel_values"].to(DEVICE, dtype=DTYPE)
    thw = vis["image_grid_thw"].to(DEVICE)
    merge = getattr(image_processor, "merge_size", 2)
    n_tok = int(thw[0, 0] * (thw[0, 1] // merge) * (thw[0, 2] // merge))
    img_block = f"<|vision_start|>{'<|image_pad|>' * n_tok}<|vision_end|>"
    user_content = q.replace("<image>", img_block, 1) if "<image>" in q else f"{img_block}\n{q}"
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_content}], tokenize=False, add_generation_prompt=True, open_thinking=False
    )
    enc = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    mm_types = torch.zeros_like(enc["input_ids"], dtype=torch.int32)
    mm_types[enc["input_ids"] == int(model.config.image_token_id)] = 1
    with torch.no_grad():
        out = model.generate(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            pixel_values=pv,
            image_grid_thw=thw,
            mm_token_type_ids=mm_types,
            max_new_tokens=int(max_new_tokens),
            do_sample=(temperature > 0.05),
            temperature=max(float(temperature), 1e-4),
            top_p=0.9,
            repetition_penalty=1.1,
            eos_token_id=EOS_IDS,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    gen = out[:, enc["input_ids"].shape[1] :]
    ans = tokenizer.decode(gen[0], skip_special_tokens=True).strip()
    dt = max(time.time() - t0, 1e-6)
    return ans, f"✅ 完成 | {gen.shape[1]} tokens | {dt:.2f}s | {gen.shape[1]/dt:.1f} tok/s ({DEVICE})"


# ---------------------------------------------------------------------------
# 4. Gradio 3-Tab UI
# ---------------------------------------------------------------------------
with gr.Blocks(title="Mini-Qwen4-280M-Omni 魔搭体验台") as demo:
    gr.Markdown(
        f"""
        # 🚀 Mini-Qwen4-280M-Omni 在线体验台（ModelScope）
        原生统一多模态 **`Qwen4MoeForConditionalGeneration`**（总参 `{TOTAL_M:.2f}M` = 语言主干 `{TOTAL_M-VISION_M:.2f}M` / 激活 `98.60M` + 原生 12 层 ViT `{VISION_M:.2f}M`）· 运行设备：`{DEVICE}`
        模型：[`{MODEL_ID}`](https://modelscope.cn/models/{MODEL_ID}) ｜ 数据集：[`{DATASET_ID}`](https://modelscope.cn/datasets/{DATASET_ID}) ｜ 源码：[GitHub](https://github.com/fzkun/mini-qwen4)
        """
    )

    with gr.Tabs():
        with gr.Tab("💬 纯文本对话"):
            with gr.Row():
                with gr.Column(scale=4):
                    cb_kwargs = {"height": 420, "label": "对话窗口"}
                    if "type" in inspect.signature(gr.Chatbot.__init__).parameters:
                        cb_kwargs["type"] = "messages"
                    chatbot = gr.Chatbot(**cb_kwargs)
                    with gr.Row():
                        msg_box = gr.Textbox(placeholder="输入问题按回车发送...", show_label=False, scale=5)
                        send_btn = gr.Button("发送", variant="primary", scale=1)
                        clear_btn = gr.Button("清空", scale=1)
                    speed_md = gr.Markdown("等待输入...")
                    gr.Examples(
                        examples=[
                            ["你好，请介绍一下你自己。"],
                            ["1+1等于几？"],
                            ["北京是哪个国家的首都？"],
                            ["李白是哪个朝代的诗人？"],
                            ["写一首关于春天的五言绝句。"],
                            ["Python如何反转一个列表？"],
                        ],
                        inputs=msg_box,
                        label="一键快捷测试题",
                    )
                with gr.Column(scale=1):
                    sys_box = gr.Textbox(label="System Prompt（可选）", value="", lines=2)
                    s_max = gr.Slider(32, 384, value=192, step=16, label="max_new_tokens")
                    s_temp = gr.Slider(0.0, 1.2, value=0.4, step=0.05, label="temperature")
                    s_topp = gr.Slider(0.1, 1.0, value=0.9, step=0.05, label="top_p")
                    s_rep = gr.Slider(1.0, 1.4, value=1.1, step=0.05, label="repetition_penalty")

            chat_in = [msg_box, chatbot, sys_box, s_max, s_temp, s_topp, s_rep]
            chat_out = [chatbot, msg_box, speed_md]
            send_btn.click(chat_stream, inputs=chat_in, outputs=chat_out)
            msg_box.submit(chat_stream, inputs=chat_in, outputs=chat_out)
            clear_btn.click(lambda: ([], "", "已清空对话。"), outputs=chat_out)

        with gr.Tab("🛠️ Function Call 工具沙箱"):
            gr.Markdown("内置 4 个严格 Schema 沙箱工具：`calculate_math`、`get_current_weather`、`convert_unit`、`get_current_time`。实时展示 **Turn 1 `<tool_call>` → 沙箱执行 `<tool_response>` → Turn 2 最终答复** 全闭环。")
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
                    ["现在东京几点了？"],
                    ["北京是哪个国家的首都？"],
                ],
                inputs=tool_q,
                label="Function Call 测试样例（含单/多工具算术、天气、单位换算、时间与无需调用负样本）",
            )
            tool_btn.click(tool_agent_run, inputs=[tool_q, tool_max], outputs=[tool_out, tool_status])

        with gr.Tab("🖼️ 原生多模态识图"):
            with gr.Row():
                with gr.Column(scale=2):
                    img_in = gr.Image(type="pil", label="上传或拖拽图片", height=340)
                    vl_prompt = gr.Textbox(label="提问内容", value="请详细描述这张图片的内容。")
                    vl_btn = gr.Button("🔍 开始识图", variant="primary")
                with gr.Column(scale=3):
                    vl_out = gr.Textbox(label="模型回答", lines=10)
                    vl_speed = gr.Markdown("等待上传图片...")
                    with gr.Row():
                        v_max = gr.Slider(32, 256, value=128, step=16, label="max_new_tokens")
                        v_temp = gr.Slider(0.0, 1.0, value=0.3, step=0.05, label="temperature")
            if SAMPLE_IMAGES:
                gr.Examples(examples=SAMPLE_IMAGES, inputs=[img_in, vl_prompt], label="官方测试样例图（点击即载入）")
            vl_btn.click(vl_infer, inputs=[img_in, vl_prompt, v_max, v_temp], outputs=[vl_out, vl_speed])

demo.queue().launch(server_name="0.0.0.0", server_port=7860)
