from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

import torch
from torch.utils.data import DataLoader
from transformers import AutoImageProcessor

from mini_qwen4.modeling import build_mini_qwen4_model
from mini_qwen4.modeling_vl import MiniQwen4VLModel
from mini_qwen4.trainers.base import BaseTrainer
from mini_qwen4.vl_dataset import StreamingMiniMindVLDataset, make_vl_collate


class VLTrainer(BaseTrainer):
    """
    Stage 5/6: Multimodal Vision-Language Trainer (Align & Visual SFT):
      - Full deterministic resume (saves step + samples_seen + trainable weights + optimizer)
      - Differential LR for Vision Projector vs LLM (+ optional partial ViT unfreezing)
      - PLE/Engram isolation preserved inside MiniQwen4VLModel
      - Anti-forgetting pure-text SFT mixing in Stage 2
    """

    def _configure_trainable_params(self, model: MiniQwen4VLModel) -> Tuple[List[Dict[str, Any]], List[float]]:
        cfg = self.cfg
        for p in model.parameters():
            p.requires_grad = False

        if cfg.vl.vl_stage == "align":
            for p in model.vision_projector.parameters():
                p.requires_grad = True
            groups = [{"params": list(model.vision_projector.parameters()), "lr": cfg.optim.learning_rate}]
            base_lrs = [cfg.optim.learning_rate]
        else:
            for p in model.vision_projector.parameters():
                p.requires_grad = True
            for p in model.llm.parameters():
                p.requires_grad = True
            groups = [
                {"params": list(model.vision_projector.parameters()), "lr": cfg.optim.learning_rate},
                {"params": list(model.llm.parameters()), "lr": cfg.vl.llm_lr},
            ]
            base_lrs = [cfg.optim.learning_rate, cfg.vl.llm_lr]

            if not cfg.vl.freeze_vision and cfg.vl.unfreeze_vision_last_n > 0:
                enc_layers = getattr(getattr(model.vision_encoder, "vision_model", None), "encoder", None)
                layers = getattr(enc_layers, "layers", None)
                if layers is not None:
                    vit_params = []
                    for layer in layers[-cfg.vl.unfreeze_vision_last_n :]:
                        for p in layer.parameters():
                            p.requires_grad = True
                            vit_params.append(p)
                    if vit_params:
                        vit_lr = cfg.vl.llm_lr * 0.5
                        groups.append({"params": vit_params, "lr": vit_lr})
                        base_lrs.append(vit_lr)
                        self.runtime.log(f"🔓 Unfroze last {cfg.vl.unfreeze_vision_last_n} SigLIP layers (lr={vit_lr:.2e})")
        return groups, base_lrs

    def train(self) -> Dict[str, Any]:
        cfg = self.cfg
        ckp = self.ckpt.load_resume()
        resume_id = ckp.get("swanlab_id") if ckp else None
        run_name = (
            f"MiniQwen4-VL-{cfg.vl.vl_stage}-n{cfg.data.max_samples}-"
            f"bs{cfg.train.batch_size}x{cfg.train.accumulation_steps}"
        )
        tracker = self.init_tracker(run_name, resume_id)

        vis_dtype = self.runtime.amp_dtype if self.runtime.amp_dtype != torch.float32 else torch.float32
        if cfg.vl.vl_stage == "align":
            llm_model, tokenizer = build_mini_qwen4_model(
                config_path=cfg.model.config_path,
                tokenizer_dir=cfg.model.tokenizer_dir,
                from_pretrained=cfg.vl.from_llm or None,
                device=self.runtime.device,
                use_kernels=self.resolve_use_kernels(),
            )
            image_processor = AutoImageProcessor.from_pretrained(cfg.vl.vision_model_id)
            model = MiniQwen4VLModel(
                llm_model=llm_model,
                tokenizer=tokenizer,
                vision_model_id=cfg.vl.vision_model_id,
                merge_size=cfg.vl.merge_size,
                vision_dtype=vis_dtype,
            ).to(self.runtime.device)
        else:
            model, tokenizer, image_processor = MiniQwen4VLModel.from_pretrained(
                cfg.vl.from_vl,
                device=self.runtime.device,
                llm_dtype=torch.float32,
                vision_dtype=vis_dtype,
            )

        if cfg.vl.vl_stage == "sft":
            self.maybe_enable_gradient_checkpointing(model.llm)

        param_groups, base_lrs = self._configure_trainable_params(model)
        total_p = sum(p.numel() for p in model.parameters()) / 1e6
        train_p = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
        self.runtime.log(
            f"🖼️  VL-{cfg.vl.vl_stage} Ready | Total: {total_p:.2f}M | Trainable: {train_p:.2f}M | "
            f"Image Tokens: {model.num_image_tokens}"
        )

        optimizer = self.build_optimizer(param_groups)
        start_step = 0
        skip_samples = 0
        if ckp is not None:
            strict = not bool(ckp.get("trainable_only", False))
            model.load_state_dict(ckp["model"], strict=strict)
            optimizer.load_state_dict(ckp["optimizer"])
            if ckp.get("scaler"):
                self.scaler.load_state_dict(ckp["scaler"])
            start_step = int(ckp.get("step", 0))
            skip_samples = int(ckp.get("extra", {}).get("samples_seen", start_step * cfg.train.batch_size))
            self.runtime.log(f"↩️ Resumed VL-{cfg.vl.vl_stage} from step={start_step} (skip_samples={skip_samples})")

        ds = StreamingMiniMindVLDataset(
            parquet_file=cfg.vl.parquet_file,
            tokenizer=tokenizer,
            image_processor=image_processor,
            max_length=cfg.data.max_seq_len,
            num_image_tokens=model.num_image_tokens,
            max_samples=cfg.data.max_samples,
            text_sft_path=cfg.vl.text_sft_path if cfg.vl.vl_stage == "sft" else None,
            text_mix_ratio=cfg.vl.text_mix_ratio if cfg.vl.vl_stage == "sft" else 0.0,
            seed=cfg.train.seed,
            skip_samples=skip_samples,
        )
        loader = DataLoader(
            ds,
            batch_size=cfg.train.batch_size,
            num_workers=0,
            pin_memory=(self.runtime.device_type == "cuda"),
            collate_fn=make_vl_collate(tokenizer.pad_token_id),
        )
        est_iters = max(1, (cfg.data.max_samples + cfg.train.batch_size - 1) // cfg.train.batch_size)

        model = self.runtime.wrap_model(model, find_unused_parameters=True)
        raw_vl = self.runtime.unwrap_model(model)
        trainable_params = [p for p in model.parameters() if p.requires_grad]

        model.train()
        if cfg.vl.freeze_vision:
            raw_vl.vision_encoder.eval()
        if cfg.vl.vl_stage == "align":
            raw_vl.llm.eval()

        t0 = time.time()
        step = start_step
        samples_seen = skip_samples
        steps_this_run = 0
        last_loss = 0.0
        last_grad_norm = 0.0

        for batch in loader:
            step += 1
            steps_this_run += 1
            bs_cur = int(batch["input_ids"].shape[0])
            samples_seen += bs_cur

            input_ids = batch["input_ids"].to(self.runtime.device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(self.runtime.device, non_blocking=True)
            labels = batch["labels"].to(self.runtime.device, non_blocking=True)
            pixel_values = batch["pixel_values"].to(self.runtime.device, non_blocking=True)
            has_image = batch["has_image"].to(self.runtime.device, non_blocking=True)

            lr_show = self.update_lr(optimizer, step, est_iters, base_lrs=base_lrs)

            with self.runtime.autocast():
                out = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    pixel_values=pixel_values,
                    has_image=has_image,
                )
                loss = out.loss / cfg.train.accumulation_steps

            self.scaler.scale(loss).backward()

            if step % cfg.train.accumulation_steps == 0 or step >= est_iters:
                self.scaler.unscale_(optimizer)
                last_grad_norm = self.runtime.clip_grad_norm(model, trainable_params, cfg.optim.grad_clip)
                self.scaler.step(optimizer)
                self.scaler.update()
                optimizer.zero_grad(set_to_none=True)

            last_loss = float(out.loss.item())
            hit_cap = cfg.train.max_steps > 0 and steps_this_run >= cfg.train.max_steps
            is_last = step >= est_iters or hit_cap or self._preempt_requested

            if step % cfg.train.log_interval == 0 or is_last:
                elapsed = max(time.time() - t0, 1e-6)
                ips = (samples_seen - skip_samples) / elapsed
                eta_min = elapsed / max(steps_this_run, 1) * max(0, est_iters - step) / 60.0
                aux_val = float(out.aux_loss.item()) if getattr(out, "aux_loss", None) is not None else 0.0
                metrics = {
                    "loss": last_loss,
                    "aux_loss": aux_val,
                    "learning_rate": lr_show,
                    "grad_norm": last_grad_norm,
                    "images_per_sec": ips,
                    "samples_seen": float(samples_seen),
                    "peak_vram_gb": self.runtime.peak_vram_gb(),
                }
                line = (
                    f"VL-{cfg.vl.vl_stage} [{step}/{est_iters}] | loss: {last_loss:.4f} | aux: {aux_val:.4f} | "
                    f"gnorm: {last_grad_norm:.2f} | lr: {lr_show:.2e} | speed: {ips:.1f} img/s | eta: {eta_min:.1f}m"
                )
                tracker.log_metrics(step, metrics, console_line=line)

            if step % cfg.checkpoint.save_interval == 0 or is_last:
                self.ckpt.save_vl_export(model, save_dtype=self.runtime.dtype_str, step=step)
                self.ckpt.save_resume(
                    model=model,
                    optimizer=optimizer,
                    scaler=self.scaler,
                    epoch=0,
                    step=step,
                    swanlab_id=tracker.swanlab_id,
                    extra={"samples_seen": samples_seen},
                    trainable_only=True,
                )
                self.ckpt.mirror_now([tracker.metrics_path])
                self.runtime.log(f"💾 Saved VL-{cfg.vl.vl_stage} checkpoint (step={step}, samples={samples_seen}) -> {cfg.checkpoint.save_dir}")

            if hit_cap or self._preempt_requested:
                break

        return {"stage": f"vl_{cfg.vl.vl_stage}", "last_loss": last_loss, "samples_seen": samples_seen}
