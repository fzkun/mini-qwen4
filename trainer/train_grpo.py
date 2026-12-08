import argparse
import os
import re
import sys
import time
import warnings
from collections import Counter
from contextlib import nullcontext

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from mini_qwen4.dataset import MiniMindRLAIFDataset
from mini_qwen4.modeling import build_mini_qwen4_model, summarize_model_params
from mini_qwen4.trainer_utils import (
    Logger,
    get_lr,
    is_main_process,
    resolve_dtype,
    setup_seed,
    unwrap_model,
)

warnings.filterwarnings("ignore")


def save_hf_model(model, tokenizer, save_dir: str, save_dtype: str = "float16"):
    os.makedirs(save_dir, exist_ok=True)
    raw_model = unwrap_model(model)
    target_dtype = torch.bfloat16 if save_dtype == "bfloat16" else torch.float16
    state_dict = {
        k: (v.detach().to(device="cpu", dtype=target_dtype) if v.is_floating_point() else v.detach().cpu())
        for k, v in raw_model.state_dict().items()
    }
    raw_model.save_pretrained(save_dir, state_dict=state_dict)
    tokenizer.save_pretrained(save_dir)


def repetition_penalty_score(text: str, n: int = 4) -> float:
    chars = [c for c in text if not c.isspace()]
    if len(chars) < n * 2:
        return 0.0
    ngrams = ["".join(chars[i : i + n]) for i in range(len(chars) - n + 1)]
    unique_ratio = len(set(ngrams)) / max(len(ngrams), 1)
    # Penalize heavily if n-gram diversity drops below 0.75
    return max(0.0, (0.75 - unique_ratio) * 2.5)


def compute_verifiable_rewards(user_texts, responses, finished_eos) -> torch.Tensor:
    """多维度可验证启发式奖励：长度完整性 + 正常 EOS 结束 + 反复读惩罚 + 语义相关度 + 标点通顺度。"""
    scores = []
    for q, resp, has_eos in zip(user_texts, responses, finished_eos):
        text = resp.strip()
        r = 0.0
        # 1. 合理回复长度奖励（避免空回复或无限灌水）
        L = len(text)
        if 20 <= L <= 280:
            r += 0.8
        elif 10 <= L < 20 or 280 < L <= 450:
            r += 0.3
        else:
            r -= 0.6

        # 2. 正常收敛生成 EOS（学会自己收尾）
        r += 0.5 if has_eos else -0.3

        # 3. 强反重复惩罚（直接治小模型复读机毛病！）
        r -= repetition_penalty_score(text, n=4)
        r -= 0.5 * repetition_penalty_score(text, n=2)

        # 4. 乱码/非法替换符惩罚
        bad_chars = text.count("\ufffd") + len(re.findall(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", text))
        if bad_chars > 0:
            r -= min(1.0, 0.3 * bad_chars)

        # 5. 与问题主题的词/字重叠相关度（避免答非所问，但防止照抄提问）
        q_chars = set(re.findall(r"[\u4e00-\u9fff]|[a-zA-Z]{2,}", q.lower()))
        a_chars = set(re.findall(r"[\u4e00-\u9fff]|[a-zA-Z]{2,}", text.lower()))
        if q_chars and a_chars:
            overlap = len(q_chars & a_chars) / max(len(q_chars), 1)
            if 0.12 <= overlap <= 0.75:
                r += 0.5 * min(overlap / 0.35, 1.0)
            elif overlap > 0.85:
                r -= 0.4  # 惩罚照抄问题

        # 6. 句末标点完整度
        if text and text[-1] in "。！？.!?":
            r += 0.25

        scores.append(r)
    return torch.tensor(scores, dtype=torch.float32)


def get_per_token_logps(model, input_ids: torch.Tensor, attention_mask: torch.Tensor, num_gen_tokens: int):
    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    logits = out.logits[:, :-1, :].float()
    labels = input_ids[:, 1:]
    # Only slice the completion region
    gen_logits = logits[:, -num_gen_tokens:, :]
    gen_labels = labels[:, -num_gen_tokens:]
    log_probs = F.log_softmax(gen_logits, dim=-1)
    token_lp = torch.gather(log_probs, dim=-1, index=gen_labels.unsqueeze(-1)).squeeze(-1)
    aux_loss = out.aux_loss if getattr(out, "aux_loss", None) is not None else torch.tensor(0.0, device=input_ids.device)
    return token_lp, aux_loss


def main():
    parser = argparse.ArgumentParser(description="Mini-Qwen4-MoE GRPO / CISPO Online RL")
    parser.add_argument("--config_path", type=str, default="../configs/mini_qwen4_moe_80m.json")
    parser.add_argument("--tokenizer_dir", type=str, default="../tokenizer")
    parser.add_argument("--data_path", type=str, default="../dataset/rlaif.jsonl")
    parser.add_argument("--from_pretrained", type=str, default="../out/dpo")
    parser.add_argument("--save_dir", type=str, default="../out/grpo")
    parser.add_argument("--max_samples", type=int, default=300)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_generations", type=int, default=4)
    parser.add_argument("--max_prompt_len", type=int, default=192)
    parser.add_argument("--max_gen_len", type=int, default=96)
    parser.add_argument("--learning_rate", type=float, default=5e-7)
    parser.add_argument("--beta", type=float, default=0.05, help="KL 惩罚系数")
    parser.add_argument("--loss_type", type=str, default="cispo", choices=["grpo", "cispo"])
    parser.add_argument("--epsilon", type=float, default=0.2)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--save_interval", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use_swanlab", action="store_true")
    parser.add_argument("--swanlab_project", type=str, default="Mini-Qwen4-GRPO")
    args = parser.parse_args()

    setup_seed(args.seed)
    args.dtype = resolve_dtype(args.dtype, args.device)
    device_type = "cuda" if torch.device(args.device).type == "cuda" else "cpu"
    if device_type == "cuda" and args.dtype in ("bfloat16", "float16"):
        amp_dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
        autocast_ctx = torch.amp.autocast("cuda", dtype=amp_dtype)
    else:
        amp_dtype = torch.float32
        autocast_ctx = nullcontext()

    swanlab_run = None
    if args.use_swanlab and is_main_process():
        import swanlab
        swanlab_run = swanlab.init(
            project=args.swanlab_project,
            experiment_name=f"MiniQwen4-MoE-{args.loss_type.upper()}-G{args.num_generations}-lr{args.learning_rate}",
            config=vars(args),
        )

    policy_model, tokenizer = build_mini_qwen4_model(
        config_path=args.config_path,
        tokenizer_dir=args.tokenizer_dir,
        from_pretrained=args.from_pretrained,
        device=args.device,
    )
    tokenizer.padding_side = "left"

    ref_model, _ = build_mini_qwen4_model(
        config_path=args.config_path,
        tokenizer_dir=args.tokenizer_dir,
        from_pretrained=args.from_pretrained,
        device=args.device,
    )
    if device_type == "cuda" and amp_dtype != torch.float32:
        ref_model = ref_model.to(dtype=amp_dtype)
    ref_model.eval()
    ref_model.requires_grad_(False)

    stats = summarize_model_params(policy_model)
    Logger(f"Mini-Qwen4-MoE {args.loss_type.upper()} 在线 RL 就绪 ({args.from_pretrained}) | {stats['total_m']:.2f}M")

    ds = MiniMindRLAIFDataset(args.data_path, tokenizer, max_samples=args.max_samples)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    iters = len(loader)
    Logger(f"已加载 RLAIF 数据: {len(ds)} 条 prompts, 共 {iters} 步 × {args.num_generations} 组采样")

    scaler = torch.amp.GradScaler(
        "cuda", enabled=(device_type == "cuda" and args.dtype == "float16"), init_scale=1024.0, growth_interval=2000
    )
    optimizer = torch.optim.AdamW(policy_model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    aux_coef = getattr(policy_model.config, "router_aux_loss_coef", 0.001) or 0.0

    t0 = time.time()
    for epoch in range(args.epochs):
        for step, batch in enumerate(loader, start=1):
            prompts = batch["prompt"]
            user_texts = batch["user_text"]
            enc = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=args.max_prompt_len,
                add_special_tokens=False,
            ).to(args.device)
            prompt_len = enc["input_ids"].shape[1]

            # 1. On-policy Group Rollout (G completions per prompt)
            policy_model.eval()
            policy_model.config.output_router_logits = False
            rep_ids = enc["input_ids"].repeat_interleave(args.num_generations, dim=0)
            rep_attn = enc["attention_mask"].repeat_interleave(args.num_generations, dim=0)
            with torch.no_grad(), autocast_ctx:
                gen_out = policy_model.generate(
                    input_ids=rep_ids,
                    attention_mask=rep_attn,
                    max_new_tokens=args.max_gen_len,
                    do_sample=True,
                    temperature=0.9,
                    top_p=0.95,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            policy_model.config.output_router_logits = True

            comp_ids = gen_out[:, prompt_len:]
            num_gen = comp_ids.shape[1]
            if num_gen == 0:
                continue

            # Build completion mask up to first EOS
            is_eos = comp_ids == tokenizer.eos_token_id
            finished_eos = is_eos.any(dim=1).cpu().tolist()
            first_eos = torch.where(
                is_eos.any(dim=1),
                is_eos.int().argmax(dim=1),
                torch.full((comp_ids.shape[0],), num_gen - 1, device=args.device),
            )
            seq_idx = torch.arange(num_gen, device=args.device).unsqueeze(0)
            comp_mask = (seq_idx <= first_eos.unsqueeze(1)).float()
            full_attn = torch.cat([rep_attn, comp_mask.long()], dim=1)

            # Decode & score rewards
            responses = tokenizer.batch_decode(comp_ids, skip_special_tokens=True)
            rep_user_texts = [u for u in user_texts for _ in range(args.num_generations)]
            rewards = compute_verifiable_rewards(rep_user_texts, responses, finished_eos).to(args.device)

            # Group-relative advantage normalization
            B = len(prompts)
            G = args.num_generations
            grouped = rewards.view(B, G)
            adv = (grouped - grouped.mean(dim=1, keepdim=True)) / (grouped.std(dim=1, keepdim=True) + 1e-4)
            adv = adv.view(-1)  # [B*G]

            # 2. Policy & Ref log-probs + GRPO/CISPO update
            policy_model.train()
            lr = get_lr(epoch * iters + step, args.epochs * iters, args.learning_rate, warmup_ratio=0.05)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            with torch.no_grad(), autocast_ctx:
                ref_lp, _ = get_per_token_logps(ref_model, gen_out, full_attn, num_gen)

            with autocast_ctx:
                pol_lp, aux_loss = get_per_token_logps(policy_model, gen_out, full_attn, num_gen)
                old_lp = pol_lp.detach()
                ratio = torch.exp(pol_lp - old_lp)
                if args.loss_type == "cispo":
                    clipped = torch.clamp(ratio, 1.0 - args.epsilon, 1.0 + args.epsilon).detach()
                    pg_loss_tok = -(clipped * adv.unsqueeze(1) * pol_lp)
                else:
                    s1 = ratio * adv.unsqueeze(1)
                    s2 = torch.clamp(ratio, 1.0 - args.epsilon, 1.0 + args.epsilon) * adv.unsqueeze(1)
                    pg_loss_tok = -torch.min(s1, s2)

                # Per-token unbiased KL estimator: exp(ref - pol) - (ref - pol) - 1
                log_r = torch.clamp(ref_lp - pol_lp, -10.0, 10.0)
                kl_tok = torch.exp(log_r) - log_r - 1.0
                per_tok_loss = pg_loss_tok + args.beta * kl_tok
                rl_loss = ((per_tok_loss * comp_mask).sum(dim=1) / comp_mask.sum(dim=1).clamp_min(1.0)).mean()
                total_loss = rl_loss + aux_coef * aux_loss

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(policy_model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            if step % args.log_interval == 0 or step == iters:
                elapsed = max(time.time() - t0, 1e-6)
                eta_min = elapsed / step * (iters - step) / 60.0
                mean_r = rewards.mean().item()
                mean_kl = ((kl_tok * comp_mask).sum() / comp_mask.sum().clamp_min(1.0)).item()
                avg_len = comp_mask.sum(dim=1).mean().item()
                Logger(
                    f"Epoch:[{epoch+1}/{args.epochs}]({step}/{iters}) | "
                    f"loss: {total_loss.item():.4f} | reward: {mean_r:+.3f} | kl: {mean_kl:.4f} | "
                    f"avg_len: {avg_len:.1f} | lr: {lr:.8f} | eta: {eta_min:.1f}min"
                )
                if swanlab_run is not None:
                    swanlab_run.log({
                        "loss": total_loss.item(),
                        "reward": mean_r,
                        "kl_div": mean_kl,
                        "avg_gen_len": avg_len,
                        "aux_loss": aux_loss.item(),
                        "learning_rate": lr,
                    })

            if step % args.save_interval == 0 or step == iters:
                policy_model.eval()
                save_hf_model(policy_model, tokenizer, args.save_dir, save_dtype=args.dtype)
                Logger(f"💾 已保存 {args.loss_type.upper()} 模型至 {args.save_dir}")

    if swanlab_run is not None:
        swanlab_run.finish()


if __name__ == "__main__":
    main()
