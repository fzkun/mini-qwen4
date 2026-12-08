import argparse
import os
import sys
import time
import warnings
from contextlib import nullcontext

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from mini_qwen4.dataset import MiniMindDPODataset, make_dpo_collate
from mini_qwen4.modeling import build_mini_qwen4_model, summarize_model_params
from mini_qwen4.trainer_utils import (
    Logger,
    SkipBatchSampler,
    get_lr,
    is_main_process,
    load_resume_checkpoint,
    resolve_dtype,
    save_resume_checkpoint,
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


def sequence_log_probs(logits: torch.Tensor, input_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # Shift for next-token prediction
    shift_logits = logits[:, :-1, :].float()
    shift_labels = input_ids[:, 1:]
    shift_mask = mask[:, 1:]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_lp = torch.gather(log_probs, dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)
    return (token_lp * shift_mask).sum(dim=-1)


def main():
    parser = argparse.ArgumentParser(description="Mini-Qwen4-MoE DPO Preference Alignment")
    parser.add_argument("--config_path", type=str, default="../configs/mini_qwen4_moe_80m.json")
    parser.add_argument("--tokenizer_dir", type=str, default="../tokenizer")
    parser.add_argument("--data_path", type=str, default="../dataset/dpo.jsonl")
    parser.add_argument("--from_pretrained", type=str, default="../out/sft")
    parser.add_argument("--save_dir", type=str, default="../out/dpo")
    parser.add_argument("--resume_path", type=str, default="../checkpoints/dpo_resume.pth")
    parser.add_argument("--from_resume", type=int, default=0, choices=[0, 1])
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--accumulation_steps", type=int, default=4)
    parser.add_argument("--max_seq_len", type=int, default=512)
    parser.add_argument("--learning_rate", type=float, default=5e-7)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--beta", type=float, default=0.15)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--log_interval", type=int, default=50)
    parser.add_argument("--save_interval", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use_swanlab", action="store_true")
    parser.add_argument("--swanlab_project", type=str, default="Mini-Qwen4-DPO")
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

    ckp_data = load_resume_checkpoint(args.resume_path) if args.from_resume == 1 else None
    swanlab_run = None
    if args.use_swanlab and is_main_process():
        import swanlab
        swanlab_id = ckp_data.get("swanlab_id") if ckp_data else None
        swanlab_run = swanlab.init(
            project=args.swanlab_project,
            experiment_name=f"MiniQwen4-MoE-DPO-ep{args.epochs}-bs{args.batch_size}x{args.accumulation_steps}-lr{args.learning_rate}",
            config=vars(args),
            id=swanlab_id,
            resume="must" if swanlab_id else None,
        )

    policy_model, tokenizer = build_mini_qwen4_model(
        config_path=args.config_path,
        tokenizer_dir=args.tokenizer_dir,
        from_pretrained=args.from_pretrained,
        device=args.device,
    )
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
    Logger(f"Mini-Qwen4-MoE DPO 就绪 ({args.from_pretrained}) | Policy & Ref 各 {stats['total_m']:.2f}M (Active {stats['active_m']:.2f}M)")

    train_ds = MiniMindDPODataset(args.data_path, tokenizer, max_length=args.max_seq_len, max_samples=args.max_samples)
    Logger(f"已加载 DPO 数据集: {args.data_path}（{len(train_ds):,} 对偏好样本）")

    scaler = torch.amp.GradScaler(
        "cuda", enabled=(device_type == "cuda" and args.dtype == "float16"), init_scale=1024.0, growth_interval=2000
    )
    optimizer = torch.optim.AdamW(policy_model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    aux_coef = getattr(policy_model.config, "router_aux_loss_coef", 0.001) or 0.0

    start_epoch, start_step = 0, 0
    if ckp_data is not None:
        policy_model.load_state_dict(ckp_data["model"])
        optimizer.load_state_dict(ckp_data["optimizer"])
        if ckp_data.get("scaler"):
            scaler.load_state_dict(ckp_data["scaler"])
        start_epoch = ckp_data["epoch"]
        start_step = ckp_data.get("step", 0)

    collate_fn = make_dpo_collate(tokenizer.pad_token_id)

    for epoch in range(start_epoch, args.epochs):
        setup_seed(args.seed + epoch)
        indices = torch.randperm(len(train_ds)).tolist()
        skip = start_step if (epoch == start_epoch and start_step > 0) else 0
        loader = DataLoader(
            train_ds,
            batch_sampler=SkipBatchSampler(indices, args.batch_size, skip),
            num_workers=args.num_workers,
            pin_memory=(device_type == "cuda"),
            collate_fn=collate_fn,
        )
        iters = len(loader) + skip
        policy_model.train()
        t0 = time.time()
        acc_hits, acc_total = 0, 0

        for step, batch in enumerate(loader, start=skip + 1):
            x = torch.cat([batch["chosen_ids"], batch["rejected_ids"]], dim=0).to(args.device, non_blocking=True)
            attn = torch.cat([batch["chosen_attn"], batch["rejected_attn"]], dim=0).to(args.device, non_blocking=True)
            mask = torch.cat([batch["chosen_mask"], batch["rejected_mask"]], dim=0).to(args.device, non_blocking=True)

            lr = get_lr(epoch * iters + step, args.epochs * iters, args.learning_rate, args.warmup_ratio)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            with autocast_ctx:
                with torch.no_grad():
                    ref_logits = ref_model(input_ids=x, attention_mask=attn, use_cache=False).logits
                pol_out = policy_model(input_ids=x, attention_mask=attn, use_cache=False)
                ref_lp = sequence_log_probs(ref_logits, x, mask)
                pol_lp = sequence_log_probs(pol_out.logits, x, mask)

                bs_half = x.shape[0] // 2
                c_pol, r_pol = pol_lp[:bs_half], pol_lp[bs_half:]
                c_ref, r_ref = ref_lp[:bs_half], ref_lp[bs_half:]

                chosen_rewards = args.beta * (c_pol - c_ref)
                rejected_rewards = args.beta * (r_pol - r_ref)
                margin = chosen_rewards - rejected_rewards
                dpo_loss = -F.logsigmoid(margin).mean()
                aux_loss = pol_out.aux_loss if getattr(pol_out, "aux_loss", None) is not None else torch.tensor(0.0, device=args.device)
                total_loss = dpo_loss + aux_coef * aux_loss
                loss = total_loss / args.accumulation_steps

            scaler.scale(loss).backward()
            acc_hits += int((margin > 0).sum().item())
            acc_total += bs_half

            if step % args.accumulation_steps == 0 or step == iters:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(policy_model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            if step % args.log_interval == 0 or step == iters:
                elapsed = max(time.time() - t0, 1e-6)
                eta_min = elapsed / max(step - skip, 1) * (iters - step) / 60.0
                win_rate = acc_hits / max(acc_total, 1)
                mean_margin = margin.mean().item()
                Logger(
                    f"Epoch:[{epoch+1}/{args.epochs}]({step}/{iters}) | "
                    f"loss: {total_loss.item():.4f} | dpo_loss: {dpo_loss.item():.4f} | "
                    f"margin: {mean_margin:+.4f} | win_rate: {win_rate*100:.1f}% | "
                    f"aux: {aux_loss.item():.4f} | lr: {lr:.8f} | eta: {eta_min:.1f}min"
                )
                if swanlab_run is not None:
                    swanlab_run.log({
                        "loss": total_loss.item(),
                        "dpo_loss": dpo_loss.item(),
                        "reward_margin": mean_margin,
                        "win_rate": win_rate,
                        "aux_loss": aux_loss.item(),
                        "learning_rate": lr,
                    })
                acc_hits, acc_total = 0, 0

            if step % args.save_interval == 0 or step == iters:
                policy_model.eval()
                save_hf_model(policy_model, tokenizer, args.save_dir, save_dtype=args.dtype)
                save_resume_checkpoint(
                    args.resume_path, policy_model, optimizer, scaler, epoch, step,
                    swanlab_id=getattr(swanlab_run, "id", None) if swanlab_run else None,
                )
                Logger(f"💾 已保存 DPO 模型至 {args.save_dir}")
                policy_model.train()

    if swanlab_run is not None:
        swanlab_run.finish()


if __name__ == "__main__":
    main()
