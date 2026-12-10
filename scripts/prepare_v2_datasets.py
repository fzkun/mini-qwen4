#!/usr/bin/env python3
"""
High-Quality Dataset Builder for Mini-Qwen4 v2 (Official Native Unified Multimodal).

Builds:
  1. dataset_v2/pretrain_hq.jsonl  (~2.0B clean tokens: Chinese Wikipedia + Fineweb-Edu-Chinese 4_5
                                    + FineWeb-Edu EN + filtered MiniMind pretrain_t2t, globally shuffled)
  2. dataset_v2/sft_clean.jsonl    (~300K clean dialogues: filtered Belle 0.5M + concise R1-Distill-CN
                                    + MetaMathQA + filtered sft_t2t + clean arithmetic/factual/identity anchors)
  3. dataset_v2/rl_verifiable.jsonl (1,200 exact-answer math & factual prompts with `ground_truth`)
  4. Local NVMe cache of MiniMind-V `pretrain_i2t.parquet`, `sft_i2t.parquet`, and `eval_images`
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from typing import Dict, List, Optional

from datasets import load_dataset
from huggingface_hub import hf_hub_download, snapshot_download

BAD_IDENTITY_PATTERNS = re.compile(
    r"(openai|chatgpt|gpt-?3\.?5|gpt-?4|claude|anthropic|文心一言|通义千问|讯飞星火|智谱清言|minimind|李白、杜甫等人创作)",
    re.IGNORECASE,
)


def _clean_text(s: str) -> str:
    s = (s or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s


def _is_clean_text(s: str, min_chars: int = 80, max_chars: int = 12000) -> bool:
    if not s or len(s) < min_chars or len(s) > max_chars:
        return False
    if "\ufffd" in s:
        return False
    return True


def _is_clean_qa(user: str, assistant: str, max_a_chars: int = 1600) -> bool:
    u, a = _clean_text(user), _clean_text(assistant)
    if len(u) < 2 or len(a) < 2 or len(u) > 1200 or len(a) > max_a_chars:
        return False
    if "\ufffd" in u or "\ufffd" in a:
        return False
    if BAD_IDENTITY_PATTERNS.search(a):
        return False
    return True


def _est_tokens(text: str) -> int:
    # MiniMind 6400 BPE averages ~1.15 tokens per Chinese char and ~0.35 tokens per ASCII char
    zh = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    other = len(text) - zh
    return int(zh * 1.15 + other * 0.35) + 2


def build_pretrain_hq(out_dir: str, target_tokens_m: float = 2000.0, seed: int = 42) -> str:
    out_path = os.path.join(out_dir, "pretrain_hq.jsonl")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 1_000_000_000:
        print(f"✅ Found existing {out_path} ({os.path.getsize(out_path)/1e9:.2f} GB), skipping build.", flush=True)
        return out_path

    # Token budget split across 4 complementary high-quality sources:
    # 22% Chinese Wikipedia (pure factual accuracy)
    # 43% Fineweb-Edu-Chinese-V2.1 score 4_5 (top-tier Chinese educational STEM/knowledge)
    # 13% FineWeb-Edu EN (clean English STEM/code/tech literacy)
    # 22% Filtered MiniMind pretrain_t2t (broad Chinese narrative/conversational fluency)
    target_total = int(target_tokens_m * 1_000_000)
    budgets = {
        "zh_wiki": int(target_total * 0.22),
        "zh_edu": int(target_total * 0.43),
        "en_edu": int(target_total * 0.13),
        "minimind": int(target_total * 0.22),
    }

    records: List[str] = []

    # 1. Chinese Wikipedia
    print(f"📥 [1/4] Collecting Chinese Wikipedia (budget={budgets['zh_wiki']/1e6:.0f}M tok)...", flush=True)
    toks = 0
    ds_wiki = load_dataset("wikimedia/wikipedia", "20231101.zh", split="train", streaming=True)
    for row in ds_wiki:
        title = _clean_text(row.get("title", ""))
        body = _clean_text(row.get("text", ""))
        text = f"{title}\n{body}" if title else body
        if not _is_clean_text(text, min_chars=100, max_chars=10000):
            continue
        records.append(text)
        toks += _est_tokens(text)
        if toks >= budgets["zh_wiki"]:
            break
    print(f"   ✓ zh_wiki: {toks/1e6:.1f}M est tokens ({len(records):,} docs)", flush=True)

    # 2. Fineweb-Edu-Chinese-V2.1 (score 4_5)
    print(f"📥 [2/4] Collecting Fineweb-Edu-Chinese-V2.1 4_5 (budget={budgets['zh_edu']/1e6:.0f}M tok)...", flush=True)
    toks = 0
    n_before = len(records)
    ds_zh_edu = load_dataset(
        "opencsg/Fineweb-Edu-Chinese-V2.1",
        data_files="4_5/0000*.parquet",
        split="train",
        streaming=True,
    )
    for row in ds_zh_edu:
        text = _clean_text(row.get("text", ""))
        if not _is_clean_text(text, min_chars=120, max_chars=10000):
            continue
        records.append(text)
        toks += _est_tokens(text)
        if toks >= budgets["zh_edu"]:
            break
    print(f"   ✓ zh_edu: {toks/1e6:.1f}M est tokens ({len(records)-n_before:,} docs)", flush=True)

    # 3. FineWeb-Edu EN
    print(f"📥 [3/4] Collecting HuggingFaceFW/fineweb-edu (budget={budgets['en_edu']/1e6:.0f}M tok)...", flush=True)
    toks = 0
    n_before = len(records)
    ds_en_edu = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    for row in ds_en_edu:
        text = _clean_text(row.get("text", ""))
        if not _is_clean_text(text, min_chars=200, max_chars=10000):
            continue
        records.append(text)
        toks += _est_tokens(text)
        if toks >= budgets["en_edu"]:
            break
    print(f"   ✓ en_edu: {toks/1e6:.1f}M est tokens ({len(records)-n_before:,} docs)", flush=True)

    # 4. MiniMind pretrain_t2t.jsonl
    print(f"📥 [4/4] Collecting filtered MiniMind pretrain_t2t (budget={budgets['minimind']/1e6:.0f}M tok)...", flush=True)
    mm_path = hf_hub_download("jingyaogong/minimind_dataset", "pretrain_t2t.jsonl", repo_type="dataset")
    toks = 0
    n_before = len(records)
    with open(mm_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            text = _clean_text(obj.get("text", ""))
            if not _is_clean_text(text, min_chars=80, max_chars=8000):
                continue
            records.append(text)
            toks += _est_tokens(text)
            if toks >= budgets["minimind"]:
                break
    print(f"   ✓ minimind: {toks/1e6:.1f}M est tokens ({len(records)-n_before:,} docs)", flush=True)

    print(f"🔀 Shuffling {len(records):,} total high-quality pretrain documents...", flush=True)
    rng = random.Random(seed)
    rng.shuffle(records)

    tmp_path = out_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as fout:
        for text in records:
            fout.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
    os.replace(tmp_path, out_path)
    print(f"✅ Wrote {out_path} ({os.path.getsize(out_path)/1e9:.2f} GB, {len(records):,} docs)", flush=True)
    return out_path


def _generate_anchor_dialogues(seed: int = 42) -> List[List[dict]]:
    """Clean identity, exact arithmetic, factual common-sense, classical poetry, and Python anchors."""
    rng = random.Random(seed)
    anchors: List[List[dict]] = []

    identity_pairs = [
        ("你好", "你好！我是 Mini-Qwen4，一个基于 Qwen4 混合稀疏 MoE 与原生多模态架构的智能助手。请问有什么我可以帮你的？"),
        ("你好，请介绍一下你自己。", "你好！我是 Mini-Qwen4，一个原生多模态混合专家（MoE）语言模型，采用 Gated DeltaNet + 稀疏注意力架构，支持中文和英文对话、基础推理与编程，也能直接理解图片内容。有什么我可以协助你的？"),
        ("你是谁？", "我是 Mini-Qwen4，一个轻量级原生多模态 AI 助手，擅长回答问题、知识讲解、基础代码编写以及图像内容理解。"),
        ("你叫什么名字？", "我叫 Mini-Qwen4，是一个基于 Qwen4 架构训练的多模态语言模型。"),
        ("你能做什么？", "我可以帮你解答常识与科学问题、撰写和润色文章、编写和解释 Python 等代码、做基础数学计算，还可以直接识别和描述你上传的图片内容。"),
        ("是谁开发了你？", "我是基于开源 Qwen4 混合 MoE 架构训练的轻量级研究模型 Mini-Qwen4，旨在以紧凑参数实现对话与多模态识图能力。"),
    ]
    for _ in range(120):
        for u, a in identity_pairs:
            anchors.append([{"role": "user", "content": u}, {"role": "assistant", "content": a}])

    factual_pairs = [
        ("北京是哪个国家的首都？", "北京是中华人民共和国的首都，位于中国华北平原北部，是中国的政治、文化和国际交往中心。"),
        ("中国的首都是哪里？", "中国的首都是北京。"),
        ("水在标准大气压下的沸点是多少摄氏度？", "在标准大气压（101.325 kPa）下，纯水的沸点是 100 摄氏度（100℃），冰点是 0 摄氏度（0℃）。"),
        ("中国的四大发明是什么？", "中国古代的四大发明是造纸术、印刷术、指南针和火药。"),
        ("地球绕着什么公转？", "地球围绕太阳公转，公转一周大约需要 365.25 天（即一年）；同时地球自身也在自转，自转一周约为 24 小时。"),
        ("为什么天空是蓝色的？", "天空呈蓝色主要是由于瑞利散射（Rayleigh scattering）：太阳光穿过地球大气层时，波长较短的蓝光比波长较长的红光更容易被空气分子向四面八方散射，因此我们仰望天空时看到的主要是蓝色光。"),
        ("请用简单的语言解释什么是光合作用。", "光合作用是绿色植物、藻类和部分细菌利用太阳光能量，将二氧化碳和水转化为有机物（如葡萄糖），同时释放出氧气的过程。"),
        ("解释什么是机器学习。", "机器学习是人工智能的一个核心分支，它让计算机通过从大量数据中自动学习规律和模式，在无需人工逐条编写规则的情况下完成预测、分类或决策任务。"),
        ("如果明天下雨，我出门需要注意什么？", "如果明天下雨，出门时建议：1. 带好雨伞或雨衣；2. 穿防滑、防水的鞋子，避免路滑摔倒；3. 注意避开低洼积水路段和广告牌下方；4. 适当提前出发，预留交通拥堵时间。"),
        ("Python如何反转一个列表？", "在 Python 中反转列表有两种常用方法：\n1. 使用切片返回新列表（不修改原列表）：\n```python\nlst = [1, 2, 3, 4, 5]\nrev = lst[::-1]\nprint(rev)  # [5, 4, 3, 2, 1]\n```\n2. 使用 `reverse()` 原地反转：\n```python\nlst = [1, 2, 3, 4, 5]\nlst.reverse()\nprint(lst)  # [5, 4, 3, 2, 1]\n```"),
        ("写一首关于春天的五言绝句。", "春风拂柳绿，\n细雨润花红。\n燕语穿林过，\n晴光照碧空。"),
        ("写一首五言绝句。", "山青云影淡，\n水静月光清。\n夜半微风起，\n松涛入梦轻。"),
        ("李白是哪个朝代的诗人？", "李白（701年—762年）是唐代伟大的浪漫主义诗人，被后人誉为“诗仙”，代表作有《静夜思》《将进酒》《蜀道难》等。"),
        ("杜甫是哪个朝代的诗人？", "杜甫（712年—770年）是唐代伟大的现实主义诗人，被后人誉为“诗圣”，代表作有《春望》《登高》《茅屋为秋风所破歌》等。"),
    ]
    for _ in range(40):
        for u, a in factual_pairs:
            anchors.append([{"role": "user", "content": u}, {"role": "assistant", "content": a}])

    # Crisp exact arithmetic (1+1 through 3-digit arithmetic)
    for _ in range(1800):
        op = rng.choice(["+", "-", "*", "/"])
        if op == "+":
            a, b = rng.randint(0, 200), rng.randint(0, 200)
            c = a + b
            q = rng.choice([f"{a}+{b}等于几？", f"计算：{a} + {b} = ?", f"{a}加{b}是多少？"])
            ans = f"{a} + {b} = {c}。"
        elif op == "-":
            a = rng.randint(10, 300)
            b = rng.randint(0, a)
            c = a - b
            q = rng.choice([f"{a}-{b}等于几？", f"计算：{a} - {b} = ?", f"{a}减{b}是多少？"])
            ans = f"{a} - {b} = {c}。"
        elif op == "*":
            a, b = rng.randint(1, 30), rng.randint(1, 30)
            c = a * b
            q = rng.choice([f"{a}×{b}等于几？", f"计算：{a} * {b} = ?", f"{a}乘以{b}是多少？"])
            ans = f"{a} × {b} = {c}。"
        else:
            b = rng.randint(2, 20)
            c = rng.randint(1, 30)
            a = b * c
            q = rng.choice([f"{a}÷{b}等于几？", f"计算：{a} / {b} = ?", f"{a}除以{b}是多少？"])
            ans = f"{a} ÷ {b} = {c}。"
        anchors.append([{"role": "user", "content": q}, {"role": "assistant", "content": ans}])

    # Explicitly anchor 1+1, 2+2, 3*4 etc.
    for a in range(1, 10):
        for b in range(1, 10):
            anchors.append([{"role": "user", "content": f"{a}+{b}等于几？"}, {"role": "assistant", "content": f"{a} + {b} = {a + b}。"}])
            anchors.append([{"role": "user", "content": f"{a}×{b}等于多少？"}, {"role": "assistant", "content": f"{a} × {b} = {a * b}。"}])

    return anchors


def build_sft_clean(out_dir: str, seed: int = 42) -> str:
    out_path = os.path.join(out_dir, "sft_clean.jsonl")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 100_000_000:
        print(f"✅ Found existing {out_path} ({os.path.getsize(out_path)/1e6:.1f} MB), skipping build.", flush=True)
        return out_path

    dialogues: List[List[dict]] = []

    # 1. Clean Anchors (~3.5k)
    anchors = _generate_anchor_dialogues(seed=seed)
    dialogues.extend(anchors)
    print(f"   ✓ anchors: {len(anchors):,} clean dialogues", flush=True)

    # 2. BelleGroup/train_0.5M_CN (up to 130k clean)
    print("📥 [1/4] Collecting BelleGroup/train_0.5M_CN...", flush=True)
    n_added = 0
    ds_belle = load_dataset("BelleGroup/train_0.5M_CN", split="train", streaming=True)
    for row in ds_belle:
        instr = _clean_text(row.get("instruction", ""))
        inp = _clean_text(row.get("input", ""))
        u = f"{instr}\n{inp}" if inp else instr
        a = _clean_text(row.get("output", ""))
        if not _is_clean_qa(u, a, max_a_chars=1400):
            continue
        dialogues.append([{"role": "user", "content": u}, {"role": "assistant", "content": a}])
        n_added += 1
        if n_added >= 130000:
            break
    print(f"   ✓ belle: {n_added:,} clean dialogues", flush=True)

    # 3. Congliu/Chinese-DeepSeek-R1-Distill-data-110k-SFT (clean concise answers, up to 55k)
    print("📥 [2/4] Collecting Congliu/Chinese-DeepSeek-R1-Distill-data-110k-SFT...", flush=True)
    n_added = 0
    ds_r1 = load_dataset("Congliu/Chinese-DeepSeek-R1-Distill-data-110k-SFT", split="train", streaming=True)
    for row in ds_r1:
        u = _clean_text(row.get("input", "") or row.get("instruction", ""))
        raw_out = _clean_text(row.get("content", "") or row.get("output", ""))
        # Strip overly verbose <think>...</think> blocks so small 280M model learns crisp direct answers
        if "</think>" in raw_out:
            raw_out = raw_out.split("</think>", 1)[1].strip()
        if not _is_clean_qa(u, raw_out, max_a_chars=1400):
            continue
        dialogues.append([{"role": "user", "content": u}, {"role": "assistant", "content": raw_out}])
        n_added += 1
        if n_added >= 55000:
            break
    print(f"   ✓ r1_distill_cn: {n_added:,} clean dialogues", flush=True)

    # 4. MetaMathQA (up to 45k crisp math reasoning)
    print("📥 [3/4] Collecting meta-math/MetaMathQA...", flush=True)
    n_added = 0
    ds_math = load_dataset("meta-math/MetaMathQA", split="train", streaming=True)
    for row in ds_math:
        u = _clean_text(row.get("query", ""))
        a = _clean_text(row.get("response", ""))
        if not _is_clean_qa(u, a, max_a_chars=1200):
            continue
        dialogues.append([{"role": "user", "content": u}, {"role": "assistant", "content": a}])
        n_added += 1
        if n_added >= 45000:
            break
    print(f"   ✓ metamath: {n_added:,} clean dialogues", flush=True)

    # 5. Filtered MiniMind sft_t2t.jsonl (up to 75k clean multi-turn / concise dialogues)
    print("📥 [4/4] Collecting strictly filtered MiniMind sft_t2t.jsonl...", flush=True)
    sft_path = hf_hub_download("jingyaogong/minimind_dataset", "sft_t2t.jsonl", repo_type="dataset")
    n_added = 0
    with open(sft_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                convs = json.loads(line).get("conversations", [])
            except Exception:
                continue
            if len(convs) < 2 or convs[0].get("role") != "user":
                continue
            ok = True
            cleaned = []
            for m in convs:
                role = m.get("role", "")
                content = _clean_text(str(m.get("content", "")))
                if role not in {"system", "user", "assistant"} or not content or "\ufffd" in content:
                    ok = False
                    break
                if role == "assistant" and (len(content) > 1200 or BAD_IDENTITY_PATTERNS.search(content)):
                    ok = False
                    break
                cleaned.append({"role": role, "content": content})
            if not ok or len(cleaned) < 2:
                continue
            dialogues.append(cleaned)
            n_added += 1
            if n_added >= 75000:
                break
    print(f"   ✓ minimind_sft_clean: {n_added:,} clean dialogues", flush=True)

    rng = random.Random(seed)
    rng.shuffle(dialogues)

    tmp_path = out_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as fout:
        for conv in dialogues:
            fout.write(json.dumps({"conversations": conv}, ensure_ascii=False) + "\n")
    os.replace(tmp_path, out_path)
    print(f"✅ Wrote {out_path} ({os.path.getsize(out_path)/1e6:.1f} MB, {len(dialogues):,} dialogues)", flush=True)
    return out_path


def build_rl_verifiable(out_dir: str, seed: int = 42) -> str:
    out_path = os.path.join(out_dir, "rl_verifiable.jsonl")
    rng = random.Random(seed)
    items: List[Dict] = []

    # 1. Exact Chinese arithmetic (700)
    for _ in range(700):
        op = rng.choice(["+", "-", "*", "/"])
        if op == "+":
            a, b = rng.randint(1, 200), rng.randint(1, 200)
            gt = str(a + b)
            q = f"请直接计算并给出准确答案：{a} + {b} 等于多少？"
        elif op == "-":
            a = rng.randint(20, 300)
            b = rng.randint(1, a)
            gt = str(a - b)
            q = f"请直接计算并给出准确答案：{a} - {b} 等于多少？"
        elif op == "*":
            a, b = rng.randint(2, 25), rng.randint(2, 25)
            gt = str(a * b)
            q = f"请直接计算并给出准确答案：{a} × {b} 等于多少？"
        else:
            b = rng.randint(2, 15)
            c = rng.randint(2, 25)
            a = b * c
            gt = str(c)
            q = f"请直接计算并给出准确答案：{a} ÷ {b} 等于多少？"
        items.append({"conversations": [{"role": "user", "content": q}], "ground_truth": gt})

    # 2. GSM8K math word problems (400)
    ds_gsm = load_dataset("openai/gsm8k", "main", split="train")
    for row in list(ds_gsm)[:400]:
        ans_text = str(row.get("answer", ""))
        m = re.search(r"####\s*(-?\d+(?:,\d+)*(?:\.\d+)?)", ans_text)
        if not m:
            continue
        gt = m.group(1).replace(",", "")
        items.append({"conversations": [{"role": "user", "content": row["question"].strip()}], "ground_truth": gt})

    # 3. Verifiable Chinese common-sense factual questions (100)
    fact_bank = [
        ("北京是哪个国家的首都？", "中国|中华人民共和国"),
        ("水在标准大气压下的沸点是多少摄氏度？", "100"),
        ("水在标准大气压下的冰点是多少摄氏度？", "0"),
        ("中国的四大发明包括哪些？", "造纸|指南针|火药|印刷"),
        ("李白是哪个朝代的诗人？", "唐"),
        ("杜甫是哪个朝代的诗人？", "唐"),
        ("地球绕着什么天体公转？", "太阳"),
        ("一天有多少个小时？", "24"),
        ("一年平年有多少天？", "365"),
        ("Python中如何反转列表 my_list？", "reverse|[::-1]"),
    ]
    for _ in range(10):
        for q, gt in fact_bank:
            items.append({"conversations": [{"role": "user", "content": q}], "ground_truth": gt})

    rng.shuffle(items)
    with open(out_path, "w", encoding="utf-8") as fout:
        for obj in items:
            fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    print(f"✅ Wrote {out_path} ({len(items):,} verifiable RL prompts)", flush=True)
    return out_path


def download_vl_assets(out_dir: str) -> None:
    vl_dir = os.path.join(out_dir, "vl_parquet")
    os.makedirs(vl_dir, exist_ok=True)
    for fn in ["pretrain_i2t.parquet", "sft_i2t.parquet"]:
        dst = os.path.join(vl_dir, fn)
        if os.path.exists(dst) and os.path.getsize(dst) > 500_000_000:
            print(f"✅ Found local VL parquet: {dst}", flush=True)
        else:
            print(f"📥 Downloading {fn} to local SSD ({vl_dir})...", flush=True)
            hf_hub_download("jingyaogong/minimind-v_dataset", fn, repo_type="dataset", local_dir=vl_dir)
    eval_dir = "./eval_images"
    if not os.path.isdir(os.path.join(eval_dir, "dataset/eval_images")):
        print("📥 Downloading official VL eval_images...", flush=True)
        snapshot_download(
            "jingyaogong/minimind-v_dataset",
            repo_type="dataset",
            allow_patterns=["dataset/eval_images/*"],
            local_dir=eval_dir,
        )


def main():
    parser = argparse.ArgumentParser(description="Prepare Mini-Qwen4 v2 High-Quality Unified Datasets")
    parser.add_argument("--out_dir", type=str, default="./dataset_v2")
    parser.add_argument("--pretrain_tokens_m", type=float, default=2000.0, help="Target pretrain tokens in millions")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    build_pretrain_hq(args.out_dir, target_tokens_m=args.pretrain_tokens_m, seed=args.seed)
    build_sft_clean(args.out_dir, seed=args.seed)
    build_rl_verifiable(args.out_dir, seed=args.seed)
    download_vl_assets(args.out_dir)
    print("🎉 All Mini-Qwen4 v2 datasets ready!", flush=True)


if __name__ == "__main__":
    main()
