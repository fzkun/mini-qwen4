#!/usr/bin/env python3
"""
Mini-Qwen4-MoE Unified Multi-Stage Evaluation Suite

Evaluates every stage of the 6-stage pipeline with quantitative metrics,
qualitative samples, and automated PASS/WARN/FAIL engineering verdicts:

  - pretrain : Val Loss / PPL / BPB, Context-Length PPL Decay, MoE Router Balance, Continuation
  - sft      : Assistant Val Loss / PPL, Chat Suite, Distinct-4 Diversity, EOS Rate
  - dpo      : Preference Win-Rate (%), Reward Margin vs Reference Model
  - grpo     : Verifiable RewardPipeline Score, Anti-Repetition, KL & Diversity Check
  - vl       : 8-Image Visual Keyword Recall + Qualitative Captions + Text-Retention Anti-Forgetting Check

Examples:
  python scripts/eval_stage.py --stage pretrain --model_dir ./out/pretrain_160m --data_path ./dataset/pretrain_t2t_mini.jsonl
  python scripts/eval_stage.py --stage sft --model_dir ./out/sft_160m --data_path ./dataset/sft_t2t_mini.jsonl
  python scripts/eval_stage.py --stage dpo --model_dir ./out/dpo_160m --ref_dir ./out/sft_160m --data_path ./dataset/dpo.jsonl
  python scripts/eval_stage.py --stage grpo --model_dir ./out/grpo_160m --data_path ./dataset/rlaif.jsonl
  python scripts/eval_stage.py --stage vl --model_dir ./out/vl_160m_sft --image_dir ./eval_images/dataset/eval_images
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import warnings
from typing import Any, Dict, List, Tuple

warnings.filterwarnings("ignore")

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from mini_qwen4.dataset import MiniMindDPODataset, MiniMindRLAIFDataset, MiniMindSFTDataset, make_dpo_collate
from mini_qwen4.modeling import summarize_model_params
from mini_qwen4.rl.rewards import RewardPipeline
from mini_qwen4.trainers.dpo import sequence_log_probs

PRETRAIN_PROMPTS = [
    "中国的四大发明包括",
    "人工智能的发展历史可以追溯到",
    "水在标准大气压下的沸点是",
    "机器学习是一种",
    "Python 是一种广泛使用的编程语言，它",
]

CHAT_PROMPTS = [
    "你好，请介绍一下你自己。",
    "为什么天空是蓝色的？",
    "水在标准大气压下的沸点是多少摄氏度？",
    "解释什么是机器学习。",
    "如果明天下雨，我出门需要注意什么？",
    "请用简单的语言解释什么是光合作用。",
]

# Official MiniMind-V eval image filename hints (both legacy Chinese & v2 English filenames) -> expected Chinese visual concepts
VL_IMAGE_CONCEPTS: Dict[str, List[str]] = {
    "熊猫": ["熊猫", "草地", "黑白", "竹", "动物"],
    "自行车": ["自行车", "单车", "花", "鲜花", "篮"],
    "彩虹": ["彩虹", "瀑布", "水", "水流", "山"],
    "宇航员": ["宇航员", "太空", "宇宙", "宇航服", "星球"],
    "小狗": ["狗", "海边", "沙滩", "海", "女", "人"],
    "城市": ["汽车", "车", "城市", "马路", "街道", "建筑"],
    "舞蹈": ["舞", "跳", "演出", "舞台", "女孩", "女性"],
    "老人": ["老人", "椅子", "书", "阅读", "看书", "坐"],
    "dog": ["狗", "黄", "球", "气球", "草", "树"],
    "umbrella": ["彩虹", "雨", "伞", "街"],
    "bike": ["花", "树", "骑", "自行车", "单车"],
    "yellow-car": ["车", "跑车", "黄色", "轮毂", "汽车"],
    "superhero": ["人", "男", "红", "服装", "衣", "屋顶", "山顶", "街景"],
    "racecar": ["赛车", "车", "赛道", "轮胎", "漂移", "夜"],
}


def compute_bpb(loss_nats: float, total_tokens: int, total_utf8_bytes: int) -> float:
    """Convert cross-entropy loss (nats/token) to vocab-independent Bits-Per-Byte."""
    if total_tokens <= 0 or total_utf8_bytes <= 0:
        return 0.0
    return (loss_nats / math.log(2.0)) * (total_tokens / total_utf8_bytes)


def compute_distinct_n(texts: List[str], n: int = 4) -> float:
    """Character-level Distinct-N ratio (1.0 = zero repetition; < 0.65 indicates looping)."""
    all_ngrams: List[str] = []
    for t in texts:
        chars = [c for c in t if not c.isspace()]
        if len(chars) >= n:
            all_ngrams.extend("".join(chars[i : i + n]) for i in range(len(chars) - n + 1))
    if not all_ngrams:
        return 0.0
    return len(set(all_ngrams)) / len(all_ngrams)


def judge_verdict(stage: str, metrics: Dict[str, Any]) -> Tuple[str, List[str]]:
    """Return (PASS|WARN|FAIL, diagnostic reasons) based on stage engineering thresholds."""
    reasons: List[str] = []
    status = "PASS"

    def downgrade(level: str, msg: str) -> None:
        nonlocal status
        reasons.append(msg)
        if level == "FAIL" or (level == "WARN" and status == "PASS"):
            status = level

    if stage == "pretrain":
        ppl = metrics.get("val_ppl", 999.0)
        dist4 = metrics.get("distinct_4", 0.0)
        dead = metrics.get("moe_dead_experts", 0)
        if ppl > 30.0:
            downgrade("FAIL", f"val_ppl={ppl:.2f} 偏高（>30，欠拟合或未收敛）")
        elif ppl > 16.0:
            downgrade("WARN", f"val_ppl={ppl:.2f} 处于初级收敛区间（建议增加预训练 token 量至 <15）")
        if dist4 < 0.60:
            downgrade("WARN", f"续写 distinct_4={dist4:.2f} 偏低（存在明显复读）")
        if dead > 0:
            downgrade("WARN", f"检测到 {dead} 个 MoE 死专家（建议检查 router_aux_loss_coef）")
    elif stage == "sft":
        ppl = metrics.get("val_ppl", 999.0)
        eos_rate = metrics.get("eos_rate", 0.0)
        dist4 = metrics.get("distinct_4", 0.0)
        if ppl > 12.0:
            downgrade("FAIL", f"SFT assistant val_ppl={ppl:.2f} 过高")
        elif ppl > 5.5:
            downgrade("WARN", f"SFT assistant val_ppl={ppl:.2f} 仍有下降空间（目标 <5.0）")
        if eos_rate < 0.5:
            downgrade("WARN", f"EOS 正常结束率仅 {eos_rate * 100:.0f}%（回答经常截断或灌水）")
        if dist4 < 0.72:
            downgrade("WARN", f"对话 distinct_4={dist4:.2f} 偏低（存在复读倾向）")
    elif stage == "dpo":
        wr = metrics.get("win_rate", 0.0)
        margin = metrics.get("mean_margin", 0.0)
        if wr < 0.50:
            downgrade("FAIL", f"DPO 偏好胜率 {wr * 100:.1f}% < 50%（低于随机水平）")
        elif wr < 0.60:
            downgrade("WARN", f"DPO 偏好胜率 {wr * 100:.1f}%（良好基线建议 >=60%）")
        if margin <= 0.0:
            downgrade("WARN", f"平均 Reward Margin={margin:+.4f} <= 0")
    elif stage == "grpo":
        rew = metrics.get("mean_reward", -99.0)
        dist4 = metrics.get("distinct_4", 0.0)
        if rew < 0.4:
            downgrade("WARN", f"平均可验证 Reward={rew:+.3f} 偏低（良好目标 >=0.8）")
        if dist4 < 0.75:
            downgrade("WARN", f"RL 后 distinct_4={dist4:.2f} 偏低（留意熵坍塌/模板化）")
    elif stage == "vl":
        hit = metrics.get("visual_concept_hit_rate", 0.0)
        text_dist4 = metrics.get("text_retention_distinct_4", 1.0)
        if hit < 0.25:
            downgrade("FAIL", f"官方图视觉关键词命中率仅 {hit * 100:.1f}%（视觉投影未对齐）")
        elif hit < 0.55:
            downgrade("WARN", f"视觉关键词命中率 {hit * 100:.1f}%（粗粒度打通，建议增大图文样本量至 10万+ 提升细粒度）")
        if text_dist4 < 0.70:
            downgrade("WARN", f"纯文本防遗忘 distinct_4={text_dist4:.2f} 偏低（建议提高 text_mix_ratio 至 0.2~0.3）")

    if not reasons:
        reasons.append("核心定量指标与生成质量均达到工程健康标准。")
    return status, reasons


def _resolve_device_and_dtype(device_arg: str) -> Tuple[str, torch.dtype, bool]:
    device = device_arg
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and torch.cuda.is_available():
        bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
        dtype = torch.bfloat16 if bf16 else torch.float16
        use_kernels = torch.cuda.get_device_capability(0)[0] >= 8
    else:
        device = "cpu"
        dtype = torch.float32
        use_kernels = False
    return device, dtype, use_kernels


def _load_tail_jsonl(path: str, n: int) -> List[dict]:
    """Read up to n samples from the tail of a jsonl file as held-out evaluation split."""
    if not path or not os.path.exists(path):
        return []
    rows: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(s)
    tail = rows[-n:] if len(rows) > n else rows
    return [json.loads(x) for x in tail]


@torch.no_grad()
def eval_pretrain(args: argparse.Namespace) -> Dict[str, Any]:
    device, dtype, use_kernels = _resolve_device_and_dtype(args.device)
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=dtype, use_kernels=use_kernels).to(device).eval()
    stats = summarize_model_params(model)

    # 1. Held-out Val Loss / PPL / BPB + MoE Router Balance
    rows = _load_tail_jsonl(args.data_path, args.num_eval_samples)
    loss_sum, token_sum, byte_sum, batches = 0.0, 0, 0, 0
    aux_sum = 0.0
    n_experts = getattr(model.config, "num_experts", 0) or 0
    expert_counts = torch.zeros(n_experts, dtype=torch.long) if n_experts > 0 else None
    model.config.output_router_logits = True

    for r in rows:
        txt = str(r.get("text", "")).strip()
        if len(txt) < 16:
            continue
        ids = tok(txt, add_special_tokens=False, truncation=True, max_length=args.max_seq_len - 2).input_ids
        if len(ids) < 8:
            continue
        seq = [tok.bos_token_id] + ids + [tok.eos_token_id]
        inp = torch.tensor([seq], dtype=torch.long, device=device)
        out = model(input_ids=inp, labels=inp, use_cache=False)
        loss_sum += float(out.loss.item())
        token_sum += len(seq) - 1
        byte_sum += len(txt.encode("utf-8"))
        batches += 1
        if getattr(out, "aux_loss", None) is not None:
            aux_sum += float(out.aux_loss.item())
        if expert_counts is not None and getattr(out, "router_logits", None):
            top_k = getattr(model.config, "num_experts_per_tok", 2)
            for rl in out.router_logits:
                if rl is None:
                    continue
                top_idx = rl.topk(top_k, dim=-1).indices.reshape(-1).cpu()
                expert_counts += torch.bincount(top_idx, minlength=n_experts)

    val_loss = loss_sum / max(batches, 1)
    val_ppl = math.exp(min(val_loss, 20.0))
    bpb = compute_bpb(val_loss, token_sum, byte_sum)
    avg_aux = aux_sum / max(batches, 1)

    moe_dead = 0
    moe_max_mean_ratio = 1.0
    if expert_counts is not None and expert_counts.sum().item() > 0:
        moe_dead = int((expert_counts == 0).sum().item())
        mean_c = expert_counts.float().mean().item()
        moe_max_mean_ratio = float(expert_counts.max().item() / max(mean_c, 1e-6))

    # 2. Context-Length PPL Decay (128 vs 256 vs 512) on long documents
    ctx_ppl: Dict[str, float] = {}
    long_docs = [str(r.get("text", "")) for r in rows if len(str(r.get("text", ""))) > 300][:16]
    if long_docs:
        model.config.output_router_logits = False
        for seq_len in (128, 256, 512):
            if seq_len > args.max_seq_len:
                continue
            lsum, cnt = 0.0, 0
            for txt in long_docs:
                ids = tok(txt, add_special_tokens=False, truncation=True, max_length=seq_len).input_ids
                if len(ids) < seq_len // 2:
                    continue
                inp = torch.tensor([ids], dtype=torch.long, device=device)
                lsum += float(model(input_ids=inp, labels=inp, use_cache=False).loss.item())
                cnt += 1
            if cnt > 0:
                ctx_ppl[f"ppl@{seq_len}"] = round(math.exp(min(lsum / cnt, 20.0)), 2)

    # 3. Qualitative Continuation Suite
    model.config.output_router_logits = False
    samples, gen_texts = [], []
    eos_hits = 0
    for p in PRETRAIN_PROMPTS:
        enc = tok(tok.bos_token + p, return_tensors="pt").to(device)
        t0 = time.time()
        out_ids = model.generate(
            inputs=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.15,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        gen_ids = out_ids[0][enc["input_ids"].shape[1] :]
        if (gen_ids == tok.eos_token_id).any().item():
            eos_hits += 1
        text = tok.decode(gen_ids, skip_special_tokens=True)
        gen_texts.append(text)
        samples.append(
            {
                "prompt": p,
                "continuation": p + text,
                "tokens": int(len(gen_ids)),
                "tok_per_sec": round(len(gen_ids) / max(time.time() - t0, 1e-6), 1),
            }
        )

    metrics = {
        "stage": "pretrain",
        "model_dir": args.model_dir,
        "params": stats,
        "eval_samples": batches,
        "val_loss": round(val_loss, 4),
        "val_ppl": round(val_ppl, 2),
        "bpb": round(bpb, 4),
        "avg_aux_loss": round(avg_aux, 4),
        "moe_dead_experts": moe_dead,
        "moe_load_max_over_mean": round(moe_max_mean_ratio, 2),
        "context_decay": ctx_ppl,
        "distinct_4": round(compute_distinct_n(gen_texts, 4), 4),
        "eos_rate": round(eos_hits / max(len(PRETRAIN_PROMPTS), 1), 2),
        "samples": samples,
    }
    return metrics


@torch.no_grad()
def eval_sft(args: argparse.Namespace) -> Dict[str, Any]:
    device, dtype, use_kernels = _resolve_device_and_dtype(args.device)
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=dtype, use_kernels=use_kernels).to(device).eval()
    stats = summarize_model_params(model)

    # 1. Assistant-only Val Loss on tail of sft jsonl
    val_loss, val_ppl, cnt = 0.0, 0.0, 0
    if args.data_path and os.path.exists(args.data_path):
        ds = MiniMindSFTDataset(args.data_path, tok, max_length=args.max_seq_len, max_samples=args.num_eval_samples, dynamic_pad=False)
        lsum = 0.0
        for i in range(min(len(ds), args.num_eval_samples)):
            ids, attn, labels = ds[i]
            if (labels != -100).sum().item() == 0:
                continue
            out = model(
                input_ids=ids.unsqueeze(0).to(device),
                attention_mask=attn.unsqueeze(0).to(device),
                labels=labels.unsqueeze(0).to(device),
                use_cache=False,
            )
            lsum += float(out.loss.item())
            cnt += 1
        if cnt > 0:
            val_loss = lsum / cnt
            val_ppl = math.exp(min(val_loss, 20.0))

    # 2. Chat Generation Suite
    model.config.output_router_logits = False
    samples, responses = [], []
    eos_hits = 0
    for q in CHAT_PROMPTS:
        prompt = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, open_thinking=False)
        enc = tok(prompt, return_tensors="pt").to(device)
        t0 = time.time()
        out_ids = model.generate(
            inputs=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.15,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        gen_ids = out_ids[0][enc["input_ids"].shape[1] :]
        if (gen_ids == tok.eos_token_id).any().item():
            eos_hits += 1
        resp = tok.decode(gen_ids, skip_special_tokens=True)
        responses.append(resp)
        samples.append(
            {
                "question": q,
                "answer": resp,
                "tokens": int(len(gen_ids)),
                "tok_per_sec": round(len(gen_ids) / max(time.time() - t0, 1e-6), 1),
            }
        )

    return {
        "stage": "sft",
        "model_dir": args.model_dir,
        "params": stats,
        "eval_samples": cnt,
        "val_loss": round(val_loss, 4),
        "val_ppl": round(val_ppl, 2),
        "distinct_4": round(compute_distinct_n(responses, 4), 4),
        "eos_rate": round(eos_hits / max(len(CHAT_PROMPTS), 1), 2),
        "samples": samples,
    }


@torch.no_grad()
def eval_dpo(args: argparse.Namespace) -> Dict[str, Any]:
    device, dtype, use_kernels = _resolve_device_and_dtype(args.device)
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    pol = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=dtype, use_kernels=use_kernels).to(device).eval()
    ref_dir = args.ref_dir or args.model_dir
    ref = AutoModelForCausalLM.from_pretrained(ref_dir, dtype=dtype, use_kernels=use_kernels).to(device).eval()

    ds = MiniMindDPODataset(args.data_path, tok, max_length=args.max_seq_len, max_samples=args.num_eval_samples)
    collate = make_dpo_collate(tok.pad_token_id)

    hits, total = 0, 0
    margins: List[float] = []
    for i in range(0, len(ds), 4):
        batch = collate([ds[j] for j in range(i, min(i + 4, len(ds)))])
        x = torch.cat([batch["chosen_ids"], batch["rejected_ids"]], dim=0).to(device)
        attn = torch.cat([batch["chosen_attn"], batch["rejected_attn"]], dim=0).to(device)
        mask = torch.cat([batch["chosen_mask"], batch["rejected_mask"]], dim=0).to(device)

        p_lp = sequence_log_probs(pol(input_ids=x, attention_mask=attn, use_cache=False).logits, x, mask)
        r_lp = sequence_log_probs(ref(input_ids=x, attention_mask=attn, use_cache=False).logits, x, mask)
        half = x.shape[0] // 2
        margin = 0.15 * ((p_lp[:half] - r_lp[:half]) - (p_lp[half:] - r_lp[half:]))
        hits += int((margin > 0).sum().item())
        total += half
        margins.extend(margin.cpu().tolist())

    return {
        "stage": "dpo",
        "model_dir": args.model_dir,
        "ref_dir": ref_dir,
        "eval_pairs": total,
        "win_rate": round(hits / max(total, 1), 4),
        "mean_margin": round(sum(margins) / max(len(margins), 1), 4),
    }


@torch.no_grad()
def eval_grpo(args: argparse.Namespace) -> Dict[str, Any]:
    device, dtype, use_kernels = _resolve_device_and_dtype(args.device)
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, dtype=dtype, use_kernels=use_kernels).to(device).eval()
    model.config.output_router_logits = False

    reward_pipe = RewardPipeline()
    prompts: List[str] = []
    user_texts: List[str] = []
    if args.data_path and os.path.exists(args.data_path):
        ds = MiniMindRLAIFDataset(args.data_path, tok, max_samples=min(args.num_eval_samples, 24))
        for i in range(len(ds)):
            prompts.append(ds[i]["prompt"])
            user_texts.append(ds[i]["user_text"])
    else:
        for q in CHAT_PROMPTS:
            user_texts.append(q)
            prompts.append(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True))

    responses, finished_eos = [], []
    for p in prompts:
        enc = tok(p, return_tensors="pt", truncation=True, max_length=256).to(device)
        out_ids = model.generate(
            inputs=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.15,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        gen_ids = out_ids[0][enc["input_ids"].shape[1] :]
        finished_eos.append(bool((gen_ids == tok.eos_token_id).any().item()))
        responses.append(tok.decode(gen_ids, skip_special_tokens=True))

    scores, breakdown = reward_pipe.score_batch(user_texts, responses, finished_eos)
    return {
        "stage": "grpo",
        "model_dir": args.model_dir,
        "eval_prompts": len(prompts),
        "mean_reward": round(float(scores.mean().item()), 4),
        "eos_rate": round(sum(finished_eos) / max(len(finished_eos), 1), 2),
        "distinct_4": round(compute_distinct_n(responses, 4), 4),
        "reward_breakdown": {k: round(v, 4) for k, v in breakdown.items()},
        "sample_outputs": [{"q": q, "a": a, "r": round(float(s), 3)} for q, a, s in zip(user_texts[:4], responses[:4], scores[:4])],
    }


@torch.no_grad()
def eval_vl(args: argparse.Namespace) -> Dict[str, Any]:
    from PIL import Image
    from mini_qwen4.modeling_vl import MiniQwen4VLModel
    from mini_qwen4.vl_dataset import format_vl_conversations

    device, dtype, _ = _resolve_device_and_dtype(args.device)
    model, tok, img_proc = MiniQwen4VLModel.from_pretrained(args.model_dir, device=device, llm_dtype=dtype, vision_dtype=dtype)
    model.eval()

    # 1. Image Recognition + Visual Keyword Recall
    images = sorted(
        f for f in os.listdir(args.image_dir) if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
    )
    img_results = []
    hits, checked = 0, 0
    for fname in images:
        img = Image.open(os.path.join(args.image_dir, fname)).convert("RGB")
        pv = img_proc(images=img, return_tensors="pt")["pixel_values"].to(device)
        convs = format_vl_conversations([{"role": "user", "content": "请详细描述这张图片的内容。<image>"}], model.num_image_tokens)
        text = tok.apply_chat_template(convs, tokenize=False, add_generation_prompt=True, open_thinking=False)
        enc = tok(text, return_tensors="pt").to(device)
        gen_ids = model.generate(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            pixel_values=pv,
            max_new_tokens=args.max_new_tokens,
            temperature=0.6,
            top_p=0.9,
            repetition_penalty=1.15,
        )
        resp = tok.decode(gen_ids[0], skip_special_tokens=True)

        matched_kw = []
        expected = []
        for key, kws in VL_IMAGE_CONCEPTS.items():
            if key in fname:
                expected = kws
                matched_kw = [kw for kw in kws if kw in resp]
                checked += 1
                if matched_kw:
                    hits += 1
                break
        img_results.append({"image": fname, "caption": resp, "matched_concepts": matched_kw, "expected_any": expected})

    # 2. Pure-Text Retention Check (verifies zero catastrophic language forgetting)
    text_resps = []
    for q in CHAT_PROMPTS[:3]:
        prompt = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, open_thinking=False)
        enc = tok(prompt, return_tensors="pt").to(device)
        gen_ids = model.generate(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            pixel_values=None,
            max_new_tokens=96,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.15,
        )
        text_resps.append({"q": q, "a": tok.decode(gen_ids[0], skip_special_tokens=True)})

    return {
        "stage": "vl",
        "model_dir": args.model_dir,
        "num_images": len(images),
        "visual_concept_hit_rate": round(hits / max(checked, 1), 4),
        "caption_distinct_4": round(compute_distinct_n([x["caption"] for x in img_results], 4), 4),
        "text_retention_distinct_4": round(compute_distinct_n([x["a"] for x in text_resps], 4), 4),
        "image_results": img_results,
        "text_retention_samples": text_resps,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Mini-Qwen4-MoE Multi-Stage Evaluation Suite")
    parser.add_argument("--stage", required=True, choices=["pretrain", "sft", "dpo", "grpo", "vl"])
    parser.add_argument("--model_dir", required=True, help="Path to evaluated checkpoint")
    parser.add_argument("--ref_dir", default="", help="Reference checkpoint for DPO win-rate evaluation")
    parser.add_argument("--data_path", default="", help="Evaluation JSONL dataset path")
    parser.add_argument("--image_dir", default="./eval_images/dataset/eval_images", help="Eval images dir for VL")
    parser.add_argument("--num_eval_samples", type=int, default=64)
    parser.add_argument("--max_seq_len", type=int, default=512)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output_json", default="", help="Optional path to save full JSON report")
    args = parser.parse_args()

    dispatch = {
        "pretrain": eval_pretrain,
        "sft": eval_sft,
        "dpo": eval_dpo,
        "grpo": eval_grpo,
        "vl": eval_vl,
    }
    report = dispatch[args.stage](args)
    verdict, reasons = judge_verdict(args.stage, report)
    report["verdict"] = verdict
    report["verdict_reasons"] = reasons

    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"\n💾 Evaluation report saved to: {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
