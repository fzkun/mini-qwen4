import argparse
import os
import sys
import time
import warnings
from contextlib import nullcontext

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
from torch.utils.data import DataLoader
from transformers import AutoImageProcessor

from mini_qwen4.modeling import build_mini_qwen4_model
from mini_qwen4.modeling_vl import MiniQwen4VLModel
from mini_qwen4.trainer_utils import Logger, get_lr, is_main_process, resolve_dtype, setup_seed
from mini_qwen4.vl_dataset import StreamingMiniMindVLDataset, make_vl_collate

warnings.filterwarnings("ignore")


def main():
    parser = argparse.ArgumentParser(description="Mini-Qwen4-VL-MoE Multimodal Training (Stage 1 Alignment / Stage 2 SFT)")
    parser.add_argument("--stage", type=str, required=True, choices=["align", "sft"])
    parser.add_argument("--config_path", type=str, default="../configs/mini_qwen4_moe_80m.json")
    parser.add_argument("--tokenizer_dir", type=str, default="../tokenizer")
    parser.add_argument("--vision_model_id", type=str, default="google/siglip-base-patch16-224")
    parser.add_argument("--from_llm", type=str, default="../out/grpo", help="Stage 1 使用的纯文本 Mini-Qwen4-MoE 目录")
    parser.add_argument("--from_vl", type=str, default="../out/vl_align", help="Stage 2 使用的 Stage 1 VL 目录")
    parser.add_argument("--save_dir", type=str, default="../out/vl_align")
    parser.add_argument("--parquet_file", type=str, default="pretrain_i2t.parquet")
    parser.add_argument("--text_sft_path", type=str, default="../dataset/sft_t2t_mini.jsonl")
    parser.add_argument("--text_mix_ratio", type=float, default=0.0, help="Stage 2 混入纯文本比例（推荐 0.2）")
    parser.add_argument("--max_samples", type=int, default=8000)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--accumulation_steps", type=int, default=4)
    parser.add_argument("--max_seq_len", type=int, default=320)
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--llm_lr", type=float, default=2e-5, help="Stage 2 解冻 LLM 的学习率")
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--log_interval", type=int, default=50)
    parser.add_argument("--save_interval", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use_swanlab", action="store_true")
    parser.add_argument("--swanlab_project", type=str, default="Mini-Qwen4-VL")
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
            experiment_name=f"MiniQwen4-VL-{args.stage}-n{args.max_samples}-bs{args.batch_size}x{args.accumulation_steps}",
            config=vars(args),
        )

    if args.stage == "align":
        llm_model, tokenizer = build_mini_qwen4_model(
            config_path=args.config_path,
            tokenizer_dir=args.tokenizer_dir,
            from_pretrained=args.from_llm,
            device=args.device,
        )
        image_processor = AutoImageProcessor.from_pretrained(args.vision_model_id)
        model = MiniQwen4VLModel(
            llm_model=llm_model,
            tokenizer=tokenizer,
            vision_model_id=args.vision_model_id,
            vision_dtype=amp_dtype if amp_dtype != torch.float32 else torch.float32,
        ).to(args.device)
        # Stage 1: 冻结 SigLIP 与 LLM，只训 3.68M Vision Projector！
        for p in model.llm.parameters():
            p.requires_grad = False
        for p in model.vision_projector.parameters():
            p.requires_grad = True
        param_groups = [{"params": list(model.vision_projector.parameters()), "lr": args.learning_rate}]
    else:
        model, tokenizer, image_processor = MiniQwen4VLModel.from_pretrained(
            args.from_vl,
            device=args.device,
            llm_dtype=torch.float32,
            vision_dtype=amp_dtype if amp_dtype != torch.float32 else torch.float32,
        )
        # Stage 2: 继续冻结 SigLIP，联合训练 Vision Projector + Mini-Qwen4-MoE！
        for p in model.vision_encoder.parameters():
            p.requires_grad = False
        for p in model.vision_projector.parameters():
            p.requires_grad = True
        for p in model.llm.parameters():
            p.requires_grad = True
        param_groups = [
            {"params": list(model.vision_projector.parameters()), "lr": args.learning_rate},
            {"params": list(model.llm.parameters()), "lr": args.llm_lr},
        ]

    total_p = sum(p.numel() for p in model.parameters()) / 1e6
    train_p = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    Logger(
        f"Mini-Qwen4-VL ({args.stage}) 就绪 | 总参数: {total_p:.2f}M (含冻结 SigLIP 92.9M) | "
        f"当前可训练参数: {train_p:.2f}M | 图像 Token 数: {model.num_image_tokens}"
    )

    ds = StreamingMiniMindVLDataset(
        parquet_file=args.parquet_file,
        tokenizer=tokenizer,
        image_processor=image_processor,
        max_length=args.max_seq_len,
        num_image_tokens=model.num_image_tokens,
        max_samples=args.max_samples,
        text_sft_path=args.text_sft_path if args.stage == "sft" else None,
        text_mix_ratio=args.text_mix_ratio if args.stage == "sft" else 0.0,
        seed=args.seed,
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        num_workers=0,
        pin_memory=(device_type == "cuda"),
        collate_fn=make_vl_collate(tokenizer.pad_token_id),
    )
    est_iters = max(1, (args.max_samples + args.batch_size - 1) // args.batch_size)

    scaler = torch.amp.GradScaler(
        "cuda", enabled=(device_type == "cuda" and args.dtype == "float16"), init_scale=1024.0, growth_interval=2000
    )
    optimizer = torch.optim.AdamW(param_groups, weight_decay=0.01)
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    model.train()
    model.vision_encoder.eval()
    if args.stage == "align":
        model.llm.eval()

    t0 = time.time()
    step = 0
    for batch in loader:
        step += 1
        input_ids = batch["input_ids"].to(args.device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(args.device, non_blocking=True)
        labels = batch["labels"].to(args.device, non_blocking=True)
        pixel_values = batch["pixel_values"].to(args.device, non_blocking=True)
        has_image = batch["has_image"].to(args.device, non_blocking=True)

        # Differential cosine LR schedule
        base_lrs = [args.learning_rate] if args.stage == "align" else [args.learning_rate, args.llm_lr]
        for pg, blr in zip(optimizer.param_groups, base_lrs):
            pg["lr"] = get_lr(step, est_iters, blr, args.warmup_ratio)

        with autocast_ctx:
            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                pixel_values=pixel_values,
                has_image=has_image,
            )
            loss = out.loss / args.accumulation_steps

        scaler.scale(loss).backward()

        if step % args.accumulation_steps == 0 or step >= est_iters:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        if step % args.log_interval == 0 or step >= est_iters:
            elapsed = max(time.time() - t0, 1e-6)
            eta_min = elapsed / step * max(0, est_iters - step) / 60.0
            cur_loss = out.loss.item()
            aux_loss = out.aux_loss.item() if getattr(out, "aux_loss", None) is not None else 0.0
            lr_show = optimizer.param_groups[0]["lr"]
            Logger(
                f"VL-{args.stage} [{step}/{est_iters}] | loss: {cur_loss:.4f} | aux: {aux_loss:.4f} | "
                f"lr: {lr_show:.6f} | speed: {step * args.batch_size / elapsed:.1f} img/s | eta: {eta_min:.1f}min"
            )
            if swanlab_run is not None:
                swanlab_run.log({
                    "loss": cur_loss,
                    "aux_loss": aux_loss,
                    "learning_rate": lr_show,
                    "images_per_sec": step * args.batch_size / elapsed,
                })

        if step % args.save_interval == 0:
            model.save_pretrained(args.save_dir, save_dtype=args.dtype)
            Logger(f"💾 已保存 VL-{args.stage} 模型至 {args.save_dir}")

    model.save_pretrained(args.save_dir, save_dtype=args.dtype)
    Logger(f"✅ VL-{args.stage} 训练完成！最终模型保存至: {args.save_dir}")
    if swanlab_run is not None:
        swanlab_run.finish()


if __name__ == "__main__":
    main()
