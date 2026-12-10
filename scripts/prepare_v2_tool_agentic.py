#!/usr/bin/env python3
"""
Builds Tool-Use SFT (`dataset_v2/tool_use_sft.jsonl`) + Multi-Turn Agentic RL
(`dataset_v2/agentic_rl.jsonl`), merges Tool-Use trajectories cleanly into
`dataset_v2/sft_clean.jsonl`, and optionally updates `fzkun/mini-qwen4-omni-dataset` on HF Hub.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from typing import Any, Dict, List

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download

from mini_qwen4.rl.tools_sandbox import execute_tool_call, safe_eval_math

STANDARD_TOOLS = [
    {
        "function": {
            "name": "calculate_math",
            "description": "计算数学表达式的结果，支持加减乘除、幂运算与括号",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "数学表达式，如 123*456、(771-242)+84*27"}},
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
                "properties": {"location": {"type": "string", "description": "城市名称，如 北京、上海、杭州"}},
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
                    "value": {"type": "number", "description": "需要换算的数值"},
                    "from_unit": {"type": "string", "description": "原始单位，如 C、km、kg"},
                    "to_unit": {"type": "string", "description": "目标单位，如 F、m、lb"},
                },
                "required": ["value", "from_unit", "to_unit"],
            },
        }
    },
    {
        "function": {
            "name": "get_current_time",
            "description": "获取指定城市或时区的当前时间",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string", "description": "城市名称，如 北京、东京、伦敦、纽约"}},
                "required": ["location"],
            },
        }
    },
]

EXPR_RE = re.compile(r"(?:\(\s*)?\d+(?:\.\d+)?(?:\s*(?:\*\*|[+\-*/])\s*\(?\s*\d+(?:\.\d+)?\s*\)?)+")


def _extract_math_exprs_matching_gt(user_text: str, gt_list: List[str]) -> List[tuple]:
    """Extract math expressions from `agent_rl_math.jsonl` query and verify each against `gt`."""
    candidates = EXPR_RE.findall(user_text)
    matched = []
    used_gt = set()
    for expr in candidates:
        expr_clean = expr.strip()
        try:
            val = safe_eval_math(expr_clean)
        except Exception:
            continue
        for idx, gt in enumerate(gt_list):
            if idx not in used_gt and str(val) == str(gt).strip():
                matched.append((expr_clean, str(val)))
                used_gt.add(idx)
                break
    return matched if len(matched) == len(gt_list) and matched else []


def build_tool_use_and_agentic(out_dir: str, seed: int = 42):
    rng = random.Random(seed)
    tool_sft: List[Dict[str, Any]] = []
    agentic_rl: List[Dict[str, Any]] = []

    # 1. From MiniMind `agent_rl_math.jsonl` (20,000 real Chinese single/multi-calc tasks)
    #    First 18,000 -> gold multi-turn Tool-Use SFT trajectories; last 650 -> held-out Agentic RL!
    print("📥 [1/3] Processing MiniMind agent_rl_math.jsonl...", flush=True)
    math_path = hf_hub_download("jingyaogong/minimind_dataset", "agent_rl_math.jsonl", repo_type="dataset")
    with open(math_path, "r", encoding="utf-8") as f:
        math_rows = [json.loads(line) for line in f if line.strip()]

    sft_math_cnt = 0
    for row in math_rows[:18500]:
        convs = row["conversations"]
        gt = [str(x).strip() for x in (row.get("gt") or [])]
        if not gt or len(convs) < 2:
            continue
        sys_msg = convs[0]
        user_msg = convs[1]
        matched = _extract_math_exprs_matching_gt(user_msg["content"], gt)
        if not matched:
            continue

        tool_calls = [
            {"function": {"name": "calculate_math", "arguments": {"expression": expr}}}
            for expr, _ in matched
        ]
        tool_responses = [
            {"role": "tool", "content": json.dumps({"expression": expr, "result": val}, ensure_ascii=False)}
            for expr, val in matched
        ]
        if len(matched) == 1:
            expr, val = matched[0]
            final_ans = f"根据计算工具的结果，`{expr}` 等于 **{val}**。"
        else:
            parts = [f"`{expr} = {val}`" for expr, val in matched]
            final_ans = "根据计算结果：\n" + "\n".join(f"- {p}" for p in parts)

        traj = [
            sys_msg,
            user_msg,
            {"role": "assistant", "content": "", "tool_calls": json.dumps(tool_calls, ensure_ascii=False)},
            *tool_responses,
            {"role": "assistant", "content": final_ans},
        ]
        tool_sft.append({"conversations": traj})
        sft_math_cnt += 1
        if sft_math_cnt >= 16000:
            break
    print(f"   ✓ Chinese math multi-turn tool-use SFT: {sft_math_cnt:,}", flush=True)

    # Held-out tail of agent_rl_math.jsonl -> Agentic RL (650 tasks)
    rl_math_cnt = 0
    for row in math_rows[18500:]:
        convs = row["conversations"]
        gt = [str(x).strip() for x in (row.get("gt") or [])]
        if not gt or len(convs) < 2:
            continue
        agentic_rl.append({
            "conversations": [convs[0], convs[1]],
            "gt": gt,
            "expect_tool": "calculate_math",
        })
        rl_math_cnt += 1
        if rl_math_cnt >= 650:
            break
    print(f"   ✓ Held-out Chinese math Agentic RL tasks: {rl_math_cnt:,}", flush=True)

    # 2. Synthetic Chinese multi-domain tool-use (weather, unit conversion, time) + negative no-tool calibration
    print("📥 [2/3] Generating Chinese multi-domain tool-use & no-tool calibration...", flush=True)
    cities = ["北京", "上海", "广州", "深圳", "杭州", "成都", "武汉", "南京", "西安", "东京", "纽约", "伦敦"]
    tools_str = json.dumps(STANDARD_TOOLS, ensure_ascii=False)
    sys_std = {"role": "system", "content": "", "tools": tools_str}

    # Weather (2,000 SFT + 80 RL)
    weather_templates = [
        "帮我查一下{city}现在的天气怎么样？",
        "{city}今天天气如何？气温多少度？",
        "查询{city}实时天气。",
        "我要去{city}出差，帮忙看看那边天气。",
    ]
    for i in range(2080):
        city = rng.choice(cities)
        q = rng.choice(weather_templates).format(city=city)
        call = {"name": "get_current_weather", "arguments": {"location": city}}
        ok, res_str = execute_tool_call(call)
        info = json.loads(res_str)
        if i < 2000:
            ans = f"{info['city']}当前天气为{info['condition']}，气温 {info['temp_c']}℃，湿度 {info['humidity']}。"
            tool_sft.append({
                "conversations": [
                    sys_std,
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": "", "tool_calls": json.dumps([{"function": call}], ensure_ascii=False)},
                    {"role": "tool", "content": res_str},
                    {"role": "assistant", "content": ans},
                ]
            })
        else:
            agentic_rl.append({
                "conversations": [sys_std, {"role": "user", "content": q}],
                "gt": [str(info["temp_c"]), info["condition"]],
                "expect_tool": "get_current_weather",
            })

    # Unit conversion (2,000 SFT + 80 RL)
    unit_specs = [
        ("C", "F", "摄氏度", "华氏度", lambda: rng.randint(-10, 45)),
        ("km", "m", "千米", "米", lambda: rng.randint(1, 50)),
        ("kg", "g", "千克", "克", lambda: rng.randint(1, 25)),
        ("kg", "lb", "千克", "磅", lambda: rng.randint(5, 100)),
    ]
    for i in range(2080):
        fu, tu, fu_cn, tu_cn, val_fn = rng.choice(unit_specs)
        val = val_fn()
        q = rng.choice([
            f"请把 {val} {fu_cn}换算成{tu_cn}。",
            f"{val}{fu}等于多少{tu}？请调用工具换算。",
            f"帮我转换单位：{val} {fu_cn} -> {tu_cn}",
        ])
        call = {"name": "convert_unit", "arguments": {"value": val, "from_unit": fu, "to_unit": tu}}
        ok, res_str = execute_tool_call(call)
        res_val = json.loads(res_str)["result"]
        if i < 2000:
            ans = f"换算结果：{val} {fu_cn}等于 **{res_val} {tu_cn}**。"
            tool_sft.append({
                "conversations": [
                    sys_std,
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": "", "tool_calls": json.dumps([{"function": call}], ensure_ascii=False)},
                    {"role": "tool", "content": res_str},
                    {"role": "assistant", "content": ans},
                ]
            })
        else:
            agentic_rl.append({
                "conversations": [sys_std, {"role": "user", "content": q}],
                "gt": [str(res_val)],
                "expect_tool": "convert_unit",
            })

    # Current time (800 SFT + 40 RL)
    time_cities = ["北京", "上海", "东京", "伦敦", "纽约"]
    for i in range(840):
        city = rng.choice(time_cities)
        q = rng.choice([f"现在{city}几点了？", f"帮我查一下{city}当前时间。"])
        call = {"name": "get_current_time", "arguments": {"location": city}}
        ok, res_str = execute_tool_call(call)
        tstr = json.loads(res_str)["time"]
        if i < 800:
            ans = f"{city}当前时间是 {tstr}。"
            tool_sft.append({
                "conversations": [
                    sys_std,
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": "", "tool_calls": json.dumps([{"function": call}], ensure_ascii=False)},
                    {"role": "tool", "content": res_str},
                    {"role": "assistant", "content": ans},
                ]
            })
        else:
            agentic_rl.append({
                "conversations": [sys_std, {"role": "user", "content": q}],
                "gt": [tstr.split()[1][:5]],
                "expect_tool": "get_current_time",
            })

    # Negative no-tool calibration (2,000 SFT + 150 RL): tools given in system prompt, direct answer expected!
    no_tool_bank = [
        ("北京是哪个国家的首都？", "北京是中华人民共和国的首都。", "中国|中华人民共和国"),
        ("水在标准大气压下的沸点是多少摄氏度？", "在标准大气压下，水的沸点是 100 摄氏度。", "100"),
        ("李白是哪个朝代的诗人？", "李白是唐代伟大的浪漫主义诗人，被称为“诗仙”。", "唐"),
        ("中国的四大发明是什么？", "中国古代四大发明是造纸术、印刷术、指南针和火药。", "造纸|指南针|火药|印刷"),
        ("你好，请介绍一下你自己。", "你好！我是 Mini-Qwen4，一个原生多模态混合专家 AI 助手，支持对话、识图和工具调用。", "Mini-Qwen4"),
        ("Python如何反转一个列表？", "可以使用切片 `lst[::-1]` 或原地方法 `lst.reverse()` 来反转列表。", "reverse|[::-1]"),
        ("解释什么是光合作用。", "光合作用是绿色植物利用太阳光能将二氧化碳和水转化为有机物并释放氧气的过程。", "二氧化碳|氧气"),
        ("地球绕着什么公转？", "地球围绕太阳公转，周期约为一年。", "太阳"),
    ]
    for _ in range(250):
        for q, ans, _ in no_tool_bank:
            tool_sft.append({
                "conversations": [
                    sys_std,
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": ans},
                ]
            })
    for _ in range(19):
        for q, _, gt_s in no_tool_bank:
            if len(agentic_rl) >= 1000:
                break
            agentic_rl.append({
                "conversations": [sys_std, {"role": "user", "content": q}],
                "gt": [gt_s],
                "expect_tool": "",
            })
    print(f"   ✓ Multi-domain + no-tool calibration added (total tool_sft={len(tool_sft):,}, agentic_rl={len(agentic_rl):,})", flush=True)

    # 3. English function calling from NousResearch/hermes-function-calling-v1 (up to 8,000 clean)
    print("📥 [3/3] Collecting NousResearch/hermes-function-calling-v1...", flush=True)
    hermes_cnt = 0
    try:
        ds_h = load_dataset("NousResearch/hermes-function-calling-v1", "func_calling_singleturn", split="train", streaming=True)
        for row in ds_h:
            raw_convs = row.get("conversations") or []
            raw_tools = row.get("tools")
            if not raw_convs or not raw_tools:
                continue
            try:
                tools_obj = json.loads(raw_tools) if isinstance(raw_tools, str) else raw_tools
            except Exception:
                continue
            if not isinstance(tools_obj, list) or len(tools_obj) == 0 or len(tools_obj) > 6:
                continue
            mapped = [{"role": "system", "content": "", "tools": json.dumps(tools_obj, ensure_ascii=False)}]
            ok = True
            for m in raw_convs:
                frm = m.get("from", "")
                val = str(m.get("value", "")).strip()
                if frm == "system":
                    continue
                elif frm == "human":
                    mapped.append({"role": "user", "content": val})
                elif frm == "gpt":
                    # Normalize Hermes <tool_call> into standard tool_calls field or direct text
                    tc_matches = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", val, flags=re.S)
                    if tc_matches:
                        calls = []
                        for raw_tc in tc_matches:
                            try:
                                parsed = json.loads(raw_tc)
                                if isinstance(parsed, dict) and "name" in parsed and "arguments" in parsed:
                                    calls.append({"function": parsed})
                            except Exception:
                                ok = False
                                break
                        if not ok or not calls:
                            ok = False
                            break
                        mapped.append({"role": "assistant", "content": "", "tool_calls": json.dumps(calls, ensure_ascii=False)})
                    else:
                        mapped.append({"role": "assistant", "content": val})
                elif frm == "tool":
                    clean_resp = re.sub(r"</?tool_response>", "", val).strip()
                    mapped.append({"role": "tool", "content": clean_resp})
            if not ok or len(mapped) < 3 or len(json.dumps(mapped, ensure_ascii=False)) > 3200:
                continue
            tool_sft.append({"conversations": mapped})
            hermes_cnt += 1
            if hermes_cnt >= 8000:
                break
    except Exception as e:
        print(f"   ⚠️ Skipped Hermes subset due to: {e}", flush=True)
    print(f"   ✓ English Hermes function-calling SFT: {hermes_cnt:,}", flush=True)

    # Save tool_use_sft.jsonl
    rng.shuffle(tool_sft)
    tool_sft_path = os.path.join(out_dir, "tool_use_sft.jsonl")
    with open(tool_sft_path, "w", encoding="utf-8") as fout:
        for item in tool_sft:
            fout.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"✅ Wrote {tool_sft_path} ({len(tool_sft):,} trajectories)", flush=True)

    # Save agentic_rl.jsonl
    rng.shuffle(agentic_rl)
    agentic_rl_path = os.path.join(out_dir, "agentic_rl.jsonl")
    with open(agentic_rl_path, "w", encoding="utf-8") as fout:
        for item in agentic_rl:
            fout.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"✅ Wrote {agentic_rl_path} ({len(agentic_rl):,} multi-turn Agentic RL tasks)", flush=True)

    # Merge tool_use_sft into sft_clean.jsonl (idempotent: keep original backup if needed)
    sft_clean_path = os.path.join(out_dir, "sft_clean.jsonl")
    base_backup = os.path.join(out_dir, "sft_clean_base.jsonl")
    if os.path.exists(sft_clean_path):
        if not os.path.exists(base_backup):
            os.link(sft_clean_path, base_backup)
        print(f"🔀 Merging {len(tool_sft):,} Tool-Use trajectories into {sft_clean_path}...", flush=True)
        merged: List[str] = []
        with open(base_backup, "r", encoding="utf-8") as fin:
            for line in fin:
                if line.strip():
                    merged.append(line.strip())
        for item in tool_sft:
            merged.append(json.dumps(item, ensure_ascii=False))
        rng.shuffle(merged)
        tmp_p = sft_clean_path + ".tmp"
        with open(tmp_p, "w", encoding="utf-8") as fout:
            for line in merged:
                fout.write(line + "\n")
        os.replace(tmp_p, sft_clean_path)
        print(f"✅ Updated {sft_clean_path} -> {len(merged):,} total dialogues (Chat + Math + Code + Tool Use)!", flush=True)

    return tool_sft_path, agentic_rl_path, len(tool_sft), len(agentic_rl)


def upload_to_hf(tool_sft_path: str, agentic_rl_path: str, n_tool: int, n_agent: int, repo_id: str):
    import pyarrow as pa
    import pyarrow.parquet as pq

    stage = "/content/hf_tool_agentic_staging"
    os.makedirs(f"{stage}/data/tool_use_sft", exist_ok=True)
    os.makedirs(f"{stage}/data/agentic_rl", exist_ok=True)

    with open(tool_sft_path, "r", encoding="utf-8") as f:
        rows = [json.loads(l)["conversations"] for l in f if l.strip()]
    # Store conversations JSON string so optional tool_calls/tools fields have uniform Parquet schema
    t_sft = pa.table({"conversations_json": pa.array([json.dumps(r, ensure_ascii=False) for r in rows], type=pa.large_string())})
    pq.write_table(t_sft, f"{stage}/data/tool_use_sft/train-00000.parquet", compression="zstd")

    with open(agentic_rl_path, "r", encoding="utf-8") as f:
        arows = [json.loads(l) for l in f if l.strip()]
    t_rl = pa.table({
        "conversations_json": pa.array([json.dumps(r["conversations"], ensure_ascii=False) for r in arows], type=pa.large_string()),
        "gt": [r.get("gt", []) for r in arows],
        "expect_tool": pa.array([str(r.get("expect_tool", "")) for r in arows], type=pa.string()),
    })
    pq.write_table(t_rl, f"{stage}/data/agentic_rl/train-00000.parquet", compression="zstd")

    api = HfApi()
    api.upload_folder(
        folder_path=stage,
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=f"Add tool_use_sft ({n_tool:,}) and agentic_rl ({n_agent:,}) subsets",
    )
    print(f"🎉 Uploaded tool_use_sft + agentic_rl subsets to https://huggingface.co/datasets/{repo_id}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default="./dataset_v2")
    parser.add_argument("--upload_hf_repo", type=str, default="")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tool_p, rl_p, n_t, n_a = build_tool_use_and_agentic(args.out_dir, seed=args.seed)
    if args.upload_hf_repo:
        upload_to_hf(tool_p, rl_p, n_t, n_a, args.upload_hf_repo)


if __name__ == "__main__":
    main()
