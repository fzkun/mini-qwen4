import argparse
import os
import sys
import time
import warnings
from contextlib import nullcontext

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from mini_qwen4.dataset import MiniMindPretrainDataset, PackedPretrainDataset
from mini_qwen4.modeling import build_mini_qwen4_model, summarize_model_params
from mini_qwen4.trainer_utils import (
    Logger,
    SkipBatchSampler,
    get_lr,
    init_distributed_mode,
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
    # Save lightweight fp16/bf16 copy for floating weights while preserving integer buffers (e.g. PLE n-gram hash tables)
    state_dict = {
        k: (v.detach().to(device="cpu", dtype=target_dtype) if v.is_floating_point() else v.detach().cpu())
        for k, v in raw_model.state_dict().items()
    }
    raw_model.save_pretrained(save_dir, state_dict=state_dict)
    tokenizer.save_pretrained(save_dir)


def train_epoch(
    epoch: int,
    loader: DataLoader,
    iters: int,
    model,
    tokenizer,
    optimizer,
    scaler,
    autocast_ctx,
    args,
    start_step: int = 0,
    swanlab_run=None,
):
    model.train()
    start_time = time.time()
    tokens_seen = 0
    aux_coef = getattr(unwrap_model(model).config, "router_aux_loss_coef", 0.001) or 0.0

    for step, (input_ids, attention_mask, labels) in enumerate(loader, start=start_step + 1):
        input_ids = input_ids.to(args.device, non_blocking=True)
        attention_mask = attention_mask.to(args.device, non_blocking=True)
        labels = labels.to(args.device, non_blocking=True)

        lr = get_lr(epoch * iters + step, args.epochs * iters, args.learning_rate, args.warmup_ratio)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        with autocast_ctx:
            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, use_cache=False)
            loss = out.loss / args.accumulation_steps

        scaler.scale(loss).backward()
        tokens_seen += int(attention_mask.sum().item())

        if step % args.accumulation_steps == 0 or step == iters:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        if step % args.log_interval == 0 or step == iters:
            elapsed = max(time.time() - start_time, 1e-6)
            total_loss = out.loss.item()
            aux_loss = out.aux_loss.item() if getattr(out, "aux_loss", None) is not None else 0.0
            ce_loss = total_loss - aux_coef * aux_loss
            tps = tokens_seen / elapsed
            eta_min = elapsed / max(step - start_step, 1) * (iters - step) / 60.0
            Logger(
                f"Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}) | "
                f"loss: {total_loss:.4f} | ce_loss: {ce_loss:.4f} | aux_loss: {aux_loss:.4f} | "
                f"lr: {lr:.8f} | tok/s: {tps:.0f} | eta: {eta_min:.1f}min"
            )
            if swanlab_run is not None:
                swanlab_run.log(
                    {
                        "loss": total_loss,
                        "ce_loss": ce_loss,
                        "aux_loss": aux_loss,
                        "learning_rate": lr,
                        "tokens_per_sec": tps,
                        "eta_min": eta_min,
                    }
                )

        if (step % args.save_interval == 0 or step == iters) and is_main_process():
            model.eval()
            save_hf_model(model, tokenizer, args.save_dir, save_dtype=args.dtype)
            swanlab_id = getattr(swanlab_run, "id", None) if swanlab_run is not None else None
            save_resume_checkpoint(
                args.resume_path,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                epoch=epoch,
                step=step,
                swanlab_id=swanlab_id,
            )
            Logger(f"💾 已保存模型至 {args.save_dir}（断点: {args.resume_path}）")
            model.train()

        del input_ids, attention_mask, labels, out, loss


def main():
    parser = argparse.ArgumentParser(description="Mini-Qwen4-MoE Pretraining (MiniMind dataset)")
    parser.add_argument("--config_path", type=str, default="../configs/mini_qwen4_moe_80m.json")
    parser.add_argument("--tokenizer_dir", type=str, default="../tokenizer")
    parser.add_argument("--data_path", type=str, default="../dataset/pretrain_t2t_mini.jsonl")
    parser.add_argument("--from_pretrained", type=str, default="", help="可选：从已有 HF 目录继续预训练")
    parser.add_argument("--save_dir", type=str, default="../out/pretrain")
    parser.add_argument("--resume_path", type=str, default="../checkpoints/pretrain_resume.pth")
    parser.add_argument("--from_resume", type=int, default=0, choices=[0, 1])
    parser.add_argument("--max_samples", type=int, default=0, help="0=全量数据；>0=截取前N条快速试跑")
    parser.add_argument("--pack", type=int, default=1, choices=[0, 1], help="1=启用 Sequence Packing（零 padding，吞吐提升 2~3×）")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--accumulation_steps", type=int, default=16)
    parser.add_argument("--max_seq_len", type=int, default=512)
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--log_interval", type=int, default=50)
    parser.add_argument("--save_interval", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use_swanlab", action="store_true")
    parser.add_argument("--swanlab_project", type=str, default="Mini-Qwen4-Pretrain")
    parser.add_argument("--use_compile", type=int, default=0, choices=[0, 1])
    args = parser.parse_args()

    local_rank = init_distributed_mode()
    if dist.is_initialized():
        args.device = f"cuda:{local_rank}"
    setup_seed(args.seed + (dist.get_rank() if dist.is_initialized() else 0))

    args.dtype = resolve_dtype(args.dtype, args.device)
    device_type = "cuda" if torch.device(args.device).type == "cuda" else "cpu"
    if device_type == "cuda" and args.dtype in ("bfloat16", "float16"):
        amp_dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
        autocast_ctx = torch.amp.autocast("cuda", dtype=amp_dtype)
    else:
        autocast_ctx = nullcontext()

    ckp_data = load_resume_checkpoint(args.resume_path) if args.from_resume == 1 else None

    swanlab_run = None
    if args.use_swanlab and is_main_process():
        import swanlab

        swanlab_id = ckp_data.get("swanlab_id") if ckp_data else None
        run_name = f"MiniQwen4-MoE-Pretrain-ep{args.epochs}-bs{args.batch_size}x{args.accumulation_steps}-lr{args.learning_rate}"
        swanlab_run = swanlab.init(
            project=args.swanlab_project,
            experiment_name=run_name,
            config=vars(args),
            id=swanlab_id,
            resume="must" if swanlab_id else None,
        )

    model, tokenizer = build_mini_qwen4_model(
        config_path=args.config_path,
        tokenizer_dir=args.tokenizer_dir,
        from_pretrained=args.from_pretrained or None,
        device=args.device,
    )
    stats = summarize_model_params(model)
    Logger(
        f"Mini-Qwen4-MoE 参数统计 | Total: {stats['total_m']:.2f}M | "
        f"Active: {stats['active_m']:.2f}M | Routed Experts: {stats['routed_experts_m']:.2f}M | PLE: {stats['ple_m']:.2f}M"
    )

    if args.pack == 1:
        train_ds = PackedPretrainDataset(
            args.data_path, tokenizer, max_length=args.max_seq_len, max_samples=args.max_samples
        )
        Logger(
            f"已加载 Packed Pretrain 数据集: {args.data_path}（{len(train_ds):,} 个满载块 × {args.max_seq_len} = "
            f"{len(train_ds) * args.max_seq_len / 1e6:.2f}M tokens）"
        )
    else:
        train_ds = MiniMindPretrainDataset(
            args.data_path, tokenizer, max_length=args.max_seq_len, max_samples=args.max_samples
        )
        Logger(f"已加载 Pretrain 数据集: {args.data_path}（{len(train_ds):,} 条样本）")

    train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(device_type == "cuda" and args.dtype == "float16"),
        init_scale=1024.0,
        growth_interval=2000,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    start_epoch, start_step = 0, 0
    if ckp_data is not None:
        model.load_state_dict(ckp_data["model"])
        optimizer.load_state_dict(ckp_data["optimizer"])
        if ckp_data.get("scaler"):
            scaler.load_state_dict(ckp_data["scaler"])
        start_epoch = ckp_data["epoch"]
        start_step = ckp_data.get("step", 0)
        Logger(f"↩️ 已从断点恢复: epoch={start_epoch + 1}, step={start_step}")

    if args.use_compile == 1:
        model = torch.compile(model)
        Logger("torch.compile enabled")
    if dist.is_initialized():
        model = DistributedDataParallel(model, device_ids=[local_rank])

    for epoch in range(start_epoch, args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        setup_seed(args.seed + epoch)
        indices = torch.randperm(len(train_ds)).tolist()
        skip = start_step if (epoch == start_epoch and start_step > 0) else 0
        batch_sampler = SkipBatchSampler(train_sampler or indices, args.batch_size, skip)
        loader = DataLoader(
            train_ds,
            batch_sampler=batch_sampler,
            num_workers=args.num_workers,
            pin_memory=(device_type == "cuda"),
        )
        total_iters = len(loader) + skip
        if skip > 0:
            Logger(f"Epoch [{epoch + 1}/{args.epochs}]: 跳过前 {skip} 步，从 step {skip + 1} 继续")
        train_epoch(
            epoch, loader, total_iters, model, tokenizer, optimizer, scaler, autocast_ctx, args, skip, swanlab_run
        )

    if swanlab_run is not None:
        swanlab_run.finish()
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
