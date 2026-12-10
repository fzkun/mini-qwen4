from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoImageProcessor, SiglipVisionModel

from mini_qwen4.modeling import (
    build_mini_qwen4_model,
    build_qwen4_image_processor,
    get_text_config,
    is_unified_multimodal_model,
    summarize_model_params,
)
from mini_qwen4.native_vl_dataset import (
    UnifiedMultimodalDataset,
    VisionDistillDataset,
    make_unified_vl_collate,
    make_vision_distill_collate,
)
from mini_qwen4.trainers.base import BaseTrainer


class NativeVLTrainer(BaseTrainer):
    """
    Official Qwen4-style Native Unified Multimodal Trainer (`Qwen4MoeForConditionalGeneration`):
      1. `vision_distill`: Bootstraps the native `Qwen4MoeVisionModel` tower via feature distillation
         from frozen SigLIP-Base (224x224 -> 49x768 merged spatial grid). Zero external dependency saved!
      2. `midtrain`: Joint multimodal pretraining on mixed batches of image-text pairs + pure-text
         knowledge corpus with differential LR (`vision_lr` vs `llm_lr`).
      3. `unified_sft`: Unified multimodal SFT on mixed batches of clean text dialogues + visual QA
         dialogues, exporting a single standard HF `Qwen4MoeForConditionalGeneration` checkpoint.
    """

    def _run_vision_distill(self) -> Dict[str, Any]:
        cfg = self.cfg
        ckp = self.ckpt.load_resume()
        resume_id = ckp.get("swanlab_id") if ckp else None
        run_name = f"MiniQwen4-Omni-VisionDistill-n{cfg.data.max_samples}-bs{cfg.train.batch_size}"
        tracker = self.init_tracker(run_name, resume_id)

        model, tokenizer = build_mini_qwen4_model(
            config_path=cfg.model.config_path,
            tokenizer_dir=cfg.model.tokenizer_dir,
            from_pretrained=cfg.model.from_pretrained or None,
            device=self.runtime.device,
            use_kernels=self.resolve_use_kernels(),
        )
        assert is_unified_multimodal_model(model), "vision_distill requires a unified Qwen4MoeForConditionalGeneration config"

        # Freeze language backbone; train native vision tower only
        for p in model.parameters():
            p.requires_grad = False
        for p in model.model.visual.parameters():
            p.requires_grad = True

        # Frozen teacher (used ONLY during distillation; NEVER saved into exported Qwen4 checkpoint!)
        teacher_dtype = self.runtime.amp_dtype if self.runtime.amp_dtype != torch.float32 else torch.float32
        teacher = SiglipVisionModel.from_pretrained(cfg.vl.vision_model_id, dtype=teacher_dtype).to(self.runtime.device)
        teacher.eval()
        teacher.requires_grad_(False)
        teacher_proc = AutoImageProcessor.from_pretrained(cfg.vl.vision_model_id)

        # Fixed 224x224 during distillation so student & teacher have identical 7x7 = 49 spatial grid
        distill_proc = build_qwen4_image_processor(min_pixels=224 * 224, max_pixels=224 * 224)
        export_proc = build_qwen4_image_processor(min_pixels=cfg.vl.min_pixels, max_pixels=cfg.vl.max_pixels)

        vis_params = list(model.model.visual.parameters())
        stats = summarize_model_params(model)
        self.runtime.log(
            f"👁️  Native Vision Distillation | Student Vision: {stats['vision_m']:.2f}M -> Teacher: {cfg.vl.vision_model_id}"
        )

        optimizer = self.build_optimizer(vis_params)
        start_step, skip_samples = 0, 0
        if ckp is not None:
            model.load_state_dict(ckp["model"], strict=not bool(ckp.get("trainable_only", False)))
            optimizer.load_state_dict(ckp["optimizer"])
            if ckp.get("scaler"):
                self.scaler.load_state_dict(ckp["scaler"])
            start_step = int(ckp.get("step", 0))
            skip_samples = int(ckp.get("extra", {}).get("samples_seen", start_step * cfg.train.batch_size))
            self.runtime.log(f"↩️ Resumed vision_distill from step={start_step} (skip_samples={skip_samples})")

        ds = VisionDistillDataset(
            parquet_file=cfg.vl.parquet_file,
            qwen_image_processor=distill_proc,
            teacher_image_processor=teacher_proc,
            max_samples=cfg.data.max_samples,
            image_size=224,
            skip_samples=skip_samples,
        )
        loader = DataLoader(
            ds,
            batch_size=cfg.train.batch_size,
            num_workers=0,
            pin_memory=(self.runtime.device_type == "cuda"),
            collate_fn=make_vision_distill_collate(),
        )
        est_iters = max(1, (cfg.data.max_samples + cfg.train.batch_size - 1) // cfg.train.batch_size)

        model.eval()
        model.model.visual.train()
        t0 = time.time()
        step = start_step
        samples_seen = skip_samples
        steps_this_run = 0
        last_loss = 0.0
        last_cos = 0.0
        last_grad_norm = 0.0

        for batch in loader:
            step += 1
            steps_this_run += 1
            bs_cur = batch["teacher_pixel_values"].shape[0]
            samples_seen += bs_cur

            q_pv = batch["qwen_pixel_values"].to(self.runtime.device, non_blocking=True)
            q_thw = batch["qwen_grid_thw"].to(self.runtime.device, non_blocking=True)
            t_pv = batch["teacher_pixel_values"].to(self.runtime.device, dtype=teacher_dtype, non_blocking=True)

            lr = self.update_lr(optimizer, step, est_iters)

            with torch.no_grad():
                t_feat = teacher(pixel_values=t_pv).last_hidden_state  # [B, 196, 768]
                # Pool 14x14 -> 2x2 merged -> 7x7 = 49 tokens matching Qwen4 2x2 spatial_merge_size
                t_grid = t_feat.view(bs_cur, 7, 2, 7, 2, -1).mean(dim=(2, 4)).reshape(bs_cur, 49, -1).float()
                t_norm = F.normalize(t_grid, dim=-1)
                # Pin target norm to ~1.5 (matching LLM text_embed_norm ~1.1) so visual tokens never drown out text!
                t_scaled = t_norm * 1.5
                t_pool = F.normalize(t_grid.mean(dim=1), dim=-1)  # [B, D] image-level descriptor

            with self.runtime.autocast():
                s_out = model.model.get_image_features(q_pv, image_grid_thw=q_thw, return_dict=True)
                s_feat = torch.stack(s_out.pooler_output, dim=0).float()  # [B, 49, out_hidden_size]
                s_norm = F.normalize(s_feat, dim=-1)
                cos_sim = (s_norm * t_norm).sum(dim=-1).mean()
                cos_loss = 1.0 - cos_sim
                # Direct scaled Smooth-L1 pins output L2 norm cleanly around 1.5 (prevents 150x-480x norm blowup!)
                norm_mse = F.smooth_l1_loss(s_feat, t_scaled)
                # Batch-wise InfoNCE contrastive distillation: forces distinct images apart (prevents ViT collapse!)
                s_pool = F.normalize(s_feat.mean(dim=1), dim=-1)  # [B, D]
                logits_st = (s_pool @ t_pool.T) / 0.07
                labels_st = torch.arange(bs_cur, device=s_pool.device)
                nce_loss = 0.5 * (
                    F.cross_entropy(logits_st, labels_st) + F.cross_entropy(logits_st.T, labels_st)
                )
                raw_loss = cos_loss + 2.0 * norm_mse + 0.5 * nce_loss
                loss = raw_loss / cfg.train.accumulation_steps

            self.scaler.scale(loss).backward()
            if step % cfg.train.accumulation_steps == 0 or samples_seen >= cfg.data.max_samples:
                self.scaler.unscale_(optimizer)
                last_grad_norm = self.runtime.clip_grad_norm(model, vis_params, cfg.optim.grad_clip)
                self.scaler.step(optimizer)
                self.scaler.update()
                optimizer.zero_grad(set_to_none=True)

            last_loss = float(raw_loss.item())
            last_cos = float(cos_sim.item())
            hit_cap = cfg.train.max_steps > 0 and steps_this_run >= cfg.train.max_steps
            is_last = samples_seen >= cfg.data.max_samples or hit_cap or self._preempt_requested

            if step % cfg.train.log_interval == 0 or is_last:
                elapsed = max(time.time() - t0, 1e-6)
                ips = max(samples_seen - skip_samples, 1) / elapsed
                eta_min = max(cfg.data.max_samples - samples_seen, 0) / max(ips, 1e-6) / 60.0
                metrics = {
                    "loss": last_loss,
                    "cosine_sim": last_cos,
                    "learning_rate": lr,
                    "grad_norm": last_grad_norm,
                    "images_per_sec": ips,
                    "peak_vram_gb": self.runtime.peak_vram_gb(),
                }
                line = (
                    f"[VisionDistill] Step {step}/{est_iters} ({samples_seen}/{cfg.data.max_samples}) | "
                    f"loss: {last_loss:.4f} | cos: {last_cos:.4f} | lr: {lr:.2e} | {ips:.1f} img/s | eta: {eta_min:.1f}m"
                )
                tracker.log_metrics(step, metrics, console_line=line)

            if step % cfg.checkpoint.save_interval == 0 or is_last:
                model.eval()
                self.ckpt.save_hf_export(
                    model, tokenizer, save_dtype=self.runtime.dtype_str, step=step, image_processor=export_proc
                )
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
                self.runtime.log(f"💾 Saved VisionDistill native Qwen4 checkpoint (step={step}) -> {cfg.checkpoint.save_dir}")
                model.model.visual.train()

            if is_last:
                break

        if steps_this_run == 0 and start_step == 0:
            raise RuntimeError(f"VisionDistill produced 0 steps from {cfg.vl.parquet_file} — check parquet columns!")

        return {
            "stage": "native_vl:vision_distill",
            "last_loss": last_loss,
            "last_cosine_sim": last_cos,
            "samples_seen": samples_seen,
        }

    def _configure_joint_params(self, model: torch.nn.Module, mode: str) -> Tuple[List[Dict[str, Any]], List[float]]:
        cfg = self.cfg
        vis_params = list(model.model.visual.parameters())
        vis_ids = {id(p) for p in vis_params}
        llm_params = [p for p in model.parameters() if id(p) not in vis_ids]

        groups: List[Dict[str, Any]] = []
        base_lrs: List[float] = []

        if mode == "merger_align":
            # Industrial LLaVA / Qwen-VL Stage-1 protocol:
            # 100% freeze LLM + 100% freeze pretrained ViT encoder; ONLY train `visual.merger`!
            for p in model.parameters():
                p.requires_grad = False
            merger_params = [p for n, p in model.model.visual.named_parameters() if "merger" in n]
            for p in merger_params:
                p.requires_grad = True
            groups.append({"params": merger_params, "lr": cfg.vl.vision_lr})
            base_lrs.append(cfg.vl.vision_lr)
            return groups, base_lrs

        if mode == "vision_align":
            # Freeze LLM 100% and align native Vision Tower + Merger into LLM space
            for p in llm_params:
                p.requires_grad = False
            merger_params = [p for n, p in model.model.visual.named_parameters() if "merger" in n]
            merger_ids = {id(p) for p in merger_params}
            vit_params = [p for p in vis_params if id(p) not in merger_ids]
            for p in vis_params:
                p.requires_grad = True
            if vit_params:
                groups.append({"params": vit_params, "lr": cfg.vl.vision_lr})
                base_lrs.append(cfg.vl.vision_lr)
            if merger_params:
                merger_lr = cfg.vl.vision_lr * 2.5
                groups.append({"params": merger_params, "lr": merger_lr})
                base_lrs.append(merger_lr)
            return groups, base_lrs

        if cfg.vl.freeze_vision:
            for p in vis_params:
                p.requires_grad = False
        elif cfg.vl.freeze_vision_encoder:
            # Keep pretrained ViT encoder 100% frozen (zero representation collapse!), train merger + LLM
            merger_params = [p for n, p in model.model.visual.named_parameters() if "merger" in n]
            merger_ids = {id(p) for p in merger_params}
            for p in vis_params:
                p.requires_grad = id(p) in merger_ids
            if merger_params:
                groups.append({"params": merger_params, "lr": cfg.vl.vision_lr})
                base_lrs.append(cfg.vl.vision_lr)
        else:
            for p in vis_params:
                p.requires_grad = True
            groups.append({"params": vis_params, "lr": cfg.vl.vision_lr})
            base_lrs.append(cfg.vl.vision_lr)

        for p in llm_params:
            p.requires_grad = True
        groups.append({"params": llm_params, "lr": cfg.vl.llm_lr})
        base_lrs.append(cfg.vl.llm_lr)
        return groups, base_lrs

    def _run_joint_multimodal(self, mode: str) -> Dict[str, Any]:
        cfg = self.cfg
        ckp = self.ckpt.load_resume()
        resume_id = ckp.get("swanlab_id") if ckp else None
        run_name = (
            f"MiniQwen4-Omni-{mode}-n{cfg.data.max_samples}-"
            f"bs{cfg.train.batch_size}x{cfg.train.accumulation_steps}"
        )
        tracker = self.init_tracker(run_name, resume_id)

        model, tokenizer = build_mini_qwen4_model(
            config_path=cfg.model.config_path,
            tokenizer_dir=cfg.model.tokenizer_dir,
            from_pretrained=cfg.model.from_pretrained or None,
            device=self.runtime.device,
            use_kernels=self.resolve_use_kernels(),
        )
        assert is_unified_multimodal_model(model), f"{mode} requires a unified Qwen4MoeForConditionalGeneration model"
        self.maybe_enable_gradient_checkpointing(model)

        image_processor = build_qwen4_image_processor(
            min_pixels=cfg.vl.min_pixels,
            max_pixels=cfg.vl.max_pixels,
            image_mean=cfg.vl.image_mean,
            image_std=cfg.vl.image_std,
        )

        param_groups, base_lrs = self._configure_joint_params(model, mode)
        stats = summarize_model_params(model)
        self.runtime.log(
            f"🌐 Native Omni [{mode}] | Total: {stats['total_m']:.2f}M | Text: {stats['text_m']:.2f}M | "
            f"Vision: {stats['vision_m']:.2f}M | Trainable: {stats['trainable_m']:.2f}M | "
            f"freeze_vision={cfg.vl.freeze_vision} | text_mix={cfg.vl.text_mix_ratio:.0%}"
        )

        optimizer = self.build_optimizer(param_groups)
        start_step, skip_samples = 0, 0
        if ckp is not None:
            model.load_state_dict(ckp["model"], strict=not bool(ckp.get("trainable_only", False)))
            optimizer.load_state_dict(ckp["optimizer"])
            if ckp.get("scaler"):
                self.scaler.load_state_dict(ckp["scaler"])
            start_step = int(ckp.get("step", 0))
            skip_samples = int(ckp.get("extra", {}).get("samples_seen", start_step * cfg.train.batch_size))
            self.runtime.log(f"↩️ Resumed Native Omni [{mode}] from step={start_step} (skip_samples={skip_samples})")

        text_path = cfg.vl.text_pretrain_path if mode == "midtrain" else (cfg.vl.text_sft_path if mode == "unified_sft" else None)
        ds_mode = "midtrain" if mode in {"vision_align", "merger_align"} else mode
        image_token_id = int(model.config.image_token_id)

        ds = UnifiedMultimodalDataset(
            mode=ds_mode,
            parquet_file=cfg.vl.parquet_file,
            tokenizer=tokenizer,
            image_processor=image_processor,
            image_token_id=image_token_id,
            max_length=cfg.data.max_seq_len,
            max_samples=cfg.data.max_samples,
            text_path=text_path,
            text_mix_ratio=0.0 if mode in {"vision_align", "merger_align"} else cfg.vl.text_mix_ratio,
            seed=cfg.train.seed,
            skip_samples=skip_samples,
        )
        loader = DataLoader(
            ds,
            batch_size=cfg.train.batch_size,
            num_workers=0,
            pin_memory=(self.runtime.device_type == "cuda"),
            collate_fn=make_unified_vl_collate(tokenizer.pad_token_id, image_token_id),
        )
        est_iters = max(1, (cfg.data.max_samples + cfg.train.batch_size - 1) // cfg.train.batch_size)

        model = self.runtime.wrap_model(model, find_unused_parameters=True)
        raw_model = self.runtime.unwrap_model(model)
        tcfg = get_text_config(raw_model)
        aux_coef = getattr(tcfg, "router_aux_loss_coef", 0.001) or 0.0
        trainable_params = [p for p in model.parameters() if p.requires_grad]

        def _apply_eval_modes():
            model.train()
            if mode == "merger_align":
                raw_model.model.language_model.eval()
                raw_model.model.visual.eval()
                raw_model.model.visual.merger.train()
            elif mode == "vision_align":
                raw_model.model.language_model.eval()
            elif cfg.vl.freeze_vision:
                raw_model.model.visual.eval()
            elif cfg.vl.freeze_vision_encoder:
                raw_model.model.visual.eval()
                raw_model.model.visual.merger.train()

        _apply_eval_modes()

        t0 = time.time()
        step = start_step
        samples_seen = skip_samples
        steps_this_run = 0
        tokens_seen = 0
        last_loss = 0.0
        last_grad_norm = 0.0

        for batch in loader:
            step += 1
            steps_this_run += 1
            bs_cur = batch["input_ids"].shape[0]
            samples_seen += bs_cur

            input_ids = batch["input_ids"].to(self.runtime.device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(self.runtime.device, non_blocking=True)
            labels = batch["labels"].to(self.runtime.device, non_blocking=True)
            mm_token_type_ids = batch["mm_token_type_ids"].to(self.runtime.device, non_blocking=True)
            pv = batch["pixel_values"].to(self.runtime.device, non_blocking=True) if batch["pixel_values"] is not None else None
            thw = batch["image_grid_thw"].to(self.runtime.device, non_blocking=True) if batch["image_grid_thw"] is not None else None

            lr = self.update_lr(optimizer, step, est_iters, base_lrs=base_lrs)

            with self.runtime.autocast():
                out = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    pixel_values=pv,
                    image_grid_thw=thw,
                    mm_token_type_ids=mm_token_type_ids if pv is not None else None,
                    use_cache=False,
                )
                loss = out.loss / cfg.train.accumulation_steps

            self.scaler.scale(loss).backward()
            tokens_seen += int(attention_mask.sum().item())

            if step % cfg.train.accumulation_steps == 0 or samples_seen >= cfg.data.max_samples:
                self.scaler.unscale_(optimizer)
                last_grad_norm = self.runtime.clip_grad_norm(model, trainable_params, cfg.optim.grad_clip)
                self.scaler.step(optimizer)
                self.scaler.update()
                optimizer.zero_grad(set_to_none=True)

            last_loss = float(out.loss.item())
            hit_cap = cfg.train.max_steps > 0 and steps_this_run >= cfg.train.max_steps
            is_last = samples_seen >= cfg.data.max_samples or hit_cap or self._preempt_requested

            if step % cfg.train.log_interval == 0 or is_last:
                elapsed = max(time.time() - t0, 1e-6)
                aux_val = float(out.aux_loss.item()) if getattr(out, "aux_loss", None) is not None else 0.0
                ce_val = last_loss - aux_coef * aux_val
                sps = max(samples_seen - skip_samples, 1) / elapsed
                tps = tokens_seen / elapsed
                eta_min = max(cfg.data.max_samples - samples_seen, 0) / max(sps, 1e-6) / 60.0
                metrics = {
                    "loss": last_loss,
                    "ce_loss": ce_val,
                    "aux_loss": aux_val,
                    "learning_rate": lr,
                    "grad_norm": last_grad_norm,
                    "samples_per_sec": sps,
                    "tokens_per_sec": tps,
                    "peak_vram_gb": self.runtime.peak_vram_gb(),
                }
                line = (
                    f"[Omni-{mode}] Step {step}/{est_iters} ({samples_seen}/{cfg.data.max_samples}) | "
                    f"loss: {last_loss:.4f} | ce: {ce_val:.4f} | aux: {aux_val:.4f} | "
                    f"lr: {lr:.2e} | {sps:.1f} samp/s ({tps:.0f} tok/s) | eta: {eta_min:.1f}m"
                )
                tracker.log_metrics(step, metrics, console_line=line)

            if step % cfg.checkpoint.save_interval == 0 or is_last:
                model.eval()
                self.ckpt.save_hf_export(
                    model, tokenizer, save_dtype=self.runtime.dtype_str, step=step, image_processor=image_processor
                )
                self.ckpt.save_resume(
                    model=model,
                    optimizer=optimizer,
                    scaler=self.scaler,
                    epoch=0,
                    step=step,
                    swanlab_id=tracker.swanlab_id,
                    extra={"samples_seen": samples_seen},
                )
                self.ckpt.mirror_now([tracker.metrics_path])
                self.runtime.log(f"💾 Saved Native Omni [{mode}] checkpoint (step={step}) -> {cfg.checkpoint.save_dir}")
                _apply_eval_modes()

            if is_last:
                break

        if steps_this_run == 0 and start_step == 0:
            raise RuntimeError(f"Native Omni [{mode}] produced 0 steps from {cfg.vl.parquet_file} — check data schema!")

        return {"stage": f"native_vl:{mode}", "last_loss": last_loss, "samples_seen": samples_seen}

    def train(self) -> Dict[str, Any]:
        mode = self.cfg.vl.vl_stage
        if mode == "vision_distill":
            return self._run_vision_distill()
        return self._run_joint_multimodal(mode)
