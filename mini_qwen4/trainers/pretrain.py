from __future__ import annotations

import math
import time
from typing import Any, Dict, Optional

import torch
from torch.utils.data import DataLoader, DistributedSampler, Subset

from mini_qwen4.dataset import MiniMindPretrainDataset, PackedPretrainDataset
from mini_qwen4.modeling import (
    build_mini_qwen4_model,
    build_qwen4_image_processor,
    get_text_config,
    is_unified_multimodal_model,
    summarize_model_params,
)
from mini_qwen4.trainer_utils import SkipBatchSampler
from mini_qwen4.trainers.base import BaseTrainer


class PretrainTrainer(BaseTrainer):
    """Stage 1: Packed or standard causal LM pretraining with optional held-out validation."""

    @torch.no_grad()
    def _evaluate(self, model: torch.nn.Module, val_loader: DataLoader) -> Dict[str, float]:
        model.eval()
        loss_sum, count = 0.0, 0
        for input_ids, attention_mask, labels in val_loader:
            input_ids = input_ids.to(self.runtime.device, non_blocking=True)
            attention_mask = attention_mask.to(self.runtime.device, non_blocking=True)
            labels = labels.to(self.runtime.device, non_blocking=True)
            with self.runtime.autocast():
                out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, use_cache=False)
            loss_sum += float(out.loss.item())
            count += 1
        model.train()
        val_loss = loss_sum / max(count, 1)
        return {"val_loss": val_loss, "val_ppl": math.exp(min(val_loss, 20.0))}

    def train(self) -> Dict[str, Any]:
        cfg = self.cfg
        ckp = self.ckpt.load_resume()
        resume_id = ckp.get("swanlab_id") if ckp else None
        run_name = (
            f"MiniQwen4-Pretrain-ep{cfg.train.epochs}-bs{cfg.train.batch_size}x{cfg.train.accumulation_steps}"
            f"-lr{cfg.optim.learning_rate}"
        )
        tracker = self.init_tracker(run_name, resume_id)

        model, tokenizer = build_mini_qwen4_model(
            config_path=cfg.model.config_path,
            tokenizer_dir=cfg.model.tokenizer_dir,
            from_pretrained=cfg.model.from_pretrained or None,
            device=self.runtime.device,
            use_kernels=self.resolve_use_kernels(),
        )
        self.maybe_enable_gradient_checkpointing(model)
        unified = is_unified_multimodal_model(model)
        image_processor = None
        if unified:
            # Pure-text Stage 1 keeps the native vision tower untouched (no weight decay drift & less optimizer VRAM)
            for p in model.model.visual.parameters():
                p.requires_grad = False
            image_processor = build_qwen4_image_processor(
                min_pixels=cfg.vl.min_pixels, max_pixels=cfg.vl.max_pixels
            )
        stats = summarize_model_params(model)
        self.runtime.log(
            f"🚀 Pretrain Model ({'Unified Omni' if unified else 'Text-Only'}) | "
            f"Total: {stats['total_m']:.2f}M | Text: {stats['text_m']:.2f}M | Vision: {stats['vision_m']:.2f}M | "
            f"Active: {stats['active_m']:.2f}M | Routed Experts: {stats['routed_experts_m']:.2f}M | PLE: {stats['ple_m']:.2f}M"
        )

        if cfg.data.pack:
            full_ds = PackedPretrainDataset(
                cfg.data.data_path,
                tokenizer,
                max_length=cfg.data.max_seq_len,
                max_samples=cfg.data.max_samples,
            )
            self.runtime.log(
                f"📦 Packed Pretrain Dataset: {len(full_ds):,} blocks × {cfg.data.max_seq_len} = "
                f"{len(full_ds) * cfg.data.max_seq_len / 1e6:.2f}M tokens"
            )
        else:
            full_ds = MiniMindPretrainDataset(
                cfg.data.data_path,
                tokenizer,
                max_length=cfg.data.max_seq_len,
                max_samples=cfg.data.max_samples,
            )
            self.runtime.log(f"📦 Pretrain Dataset: {len(full_ds):,} samples")

        val_loader: Optional[DataLoader] = None
        if cfg.data.val_split_samples > 0 and len(full_ds) > cfg.data.val_split_samples * 2:
            split = len(full_ds) - cfg.data.val_split_samples
            train_ds = Subset(full_ds, range(0, split))
            val_ds = Subset(full_ds, range(split, len(full_ds)))
            val_loader = DataLoader(val_ds, batch_size=cfg.train.batch_size, shuffle=False, num_workers=0)
        else:
            train_ds = full_ds

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = self.build_optimizer(trainable_params)
        start_epoch, start_step = 0, 0
        if ckp is not None:
            model.load_state_dict(ckp["model"])
            optimizer.load_state_dict(ckp["optimizer"])
            if ckp.get("scaler"):
                self.scaler.load_state_dict(ckp["scaler"])
            start_epoch = int(ckp.get("epoch", 0))
            start_step = int(ckp.get("step", 0))
            self.runtime.log(f"↩️ Resumed Pretrain from epoch={start_epoch + 1}, step={start_step}")

        model = self.runtime.wrap_model(model)
        tcfg = get_text_config(self.runtime.unwrap_model(model))
        aux_coef = getattr(tcfg, "router_aux_loss_coef", 0.001) or 0.0
        num_workers = self.resolve_num_workers()
        train_sampler = DistributedSampler(train_ds) if self.runtime.is_distributed else None

        last_loss = 0.0
        global_steps_done = 0

        for epoch in range(start_epoch, cfg.train.epochs):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            self.runtime.setup_seed(cfg.train.seed + epoch)
            indices = torch.randperm(len(train_ds)).tolist()
            skip = start_step if (epoch == start_epoch and start_step > 0) else 0
            batch_sampler = SkipBatchSampler(train_sampler or indices, cfg.train.batch_size, skip)
            loader = DataLoader(
                train_ds,
                batch_sampler=batch_sampler,
                num_workers=num_workers,
                pin_memory=(self.runtime.device_type == "cuda"),
            )
            iters = len(loader) + skip
            total_steps = cfg.train.epochs * iters
            if skip > 0:
                self.runtime.log(f"Epoch [{epoch + 1}/{cfg.train.epochs}]: skipping {skip} steps -> starting at {skip + 1}")

            model.train()
            t0 = time.time()
            tokens_seen = 0
            last_grad_norm = 0.0

            for step, (input_ids, attention_mask, labels) in enumerate(loader, start=skip + 1):
                input_ids = input_ids.to(self.runtime.device, non_blocking=True)
                attention_mask = attention_mask.to(self.runtime.device, non_blocking=True)
                labels = labels.to(self.runtime.device, non_blocking=True)

                lr = self.update_lr(optimizer, epoch * iters + step, total_steps)
                with self.runtime.autocast():
                    # Invariant #4: out.loss already includes router_aux_loss_coef * aux_loss
                    out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, use_cache=False)
                    loss = out.loss / cfg.train.accumulation_steps

                self.scaler.scale(loss).backward()
                tokens_seen += int(attention_mask.sum().item())
                global_steps_done += 1

                if step % cfg.train.accumulation_steps == 0 or step == iters:
                    self.scaler.unscale_(optimizer)
                    last_grad_norm = self.runtime.clip_grad_norm(model, trainable_params, cfg.optim.grad_clip)
                    self.scaler.step(optimizer)
                    self.scaler.update()
                    optimizer.zero_grad(set_to_none=True)

                last_loss = float(out.loss.item())
                hit_cap = cfg.train.max_steps > 0 and global_steps_done >= cfg.train.max_steps
                is_last = step == iters or hit_cap or self._preempt_requested

                if step % cfg.train.log_interval == 0 or is_last:
                    elapsed = max(time.time() - t0, 1e-6)
                    aux_val = float(out.aux_loss.item()) if getattr(out, "aux_loss", None) is not None else 0.0
                    ce_val = last_loss - aux_coef * aux_val
                    tps = tokens_seen / elapsed
                    eta_min = elapsed / max(step - skip, 1) * (iters - step) / 60.0
                    metrics = {
                        "loss": last_loss,
                        "ce_loss": ce_val,
                        "aux_loss": aux_val,
                        "learning_rate": lr,
                        "grad_norm": last_grad_norm,
                        "tokens_per_sec": tps,
                        "peak_vram_gb": self.runtime.peak_vram_gb(),
                        "eta_min": eta_min,
                    }
                    line = (
                        f"Epoch:[{epoch + 1}/{cfg.train.epochs}]({step}/{iters}) | "
                        f"loss: {last_loss:.4f} | ce: {ce_val:.4f} | aux: {aux_val:.4f} | "
                        f"gnorm: {last_grad_norm:.2f} | lr: {lr:.2e} | tok/s: {tps:.0f} | eta: {eta_min:.1f}m"
                    )
                    tracker.log_metrics(epoch * iters + step, metrics, console_line=line)

                if val_loader is not None and cfg.train.eval_interval > 0 and (step % cfg.train.eval_interval == 0 or is_last):
                    val_metrics = self._evaluate(model, val_loader)
                    tracker.log_metrics(
                        epoch * iters + step,
                        val_metrics,
                        console_line=f"📊 [Val] step={step} | val_loss: {val_metrics['val_loss']:.4f} | ppl: {val_metrics['val_ppl']:.2f}",
                    )

                if step % cfg.checkpoint.save_interval == 0 or is_last:
                    model.eval()
                    self.ckpt.save_hf_export(
                        model,
                        tokenizer,
                        save_dtype=self.runtime.dtype_str,
                        step=step,
                        image_processor=image_processor,
                    )
                    self.ckpt.save_resume(
                        model=model,
                        optimizer=optimizer,
                        scaler=self.scaler,
                        epoch=epoch,
                        step=step,
                        swanlab_id=tracker.swanlab_id,
                    )
                    self.ckpt.mirror_now([tracker.metrics_path])
                    self.runtime.log(f"💾 Saved Pretrain checkpoint (step={step}) -> {cfg.checkpoint.save_dir}")
                    model.train()

                del input_ids, attention_mask, labels, out, loss
                if hit_cap or self._preempt_requested:
                    break
            if self._preempt_requested or (cfg.train.max_steps > 0 and global_steps_done >= cfg.train.max_steps):
                break

        return {"stage": "pretrain", "last_loss": last_loss, "steps_executed": global_steps_done}
