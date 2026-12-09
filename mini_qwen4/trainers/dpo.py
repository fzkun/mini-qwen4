from __future__ import annotations

import time
from typing import Any, Dict

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, DistributedSampler

from mini_qwen4.dataset import MiniMindDPODataset, make_dpo_collate
from mini_qwen4.modeling import build_mini_qwen4_model, summarize_model_params
from mini_qwen4.trainer_utils import SkipBatchSampler
from mini_qwen4.trainers.base import BaseTrainer


def sequence_log_probs(logits: torch.Tensor, input_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].float()
    shift_labels = input_ids[:, 1:]
    shift_mask = mask[:, 1:]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_lp = torch.gather(log_probs, dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)
    return (token_lp * shift_mask).sum(dim=-1)


class DPOTrainer(BaseTrainer):
    """Stage 3: Direct Preference Optimization with optional reference-model CPU offload."""

    def train(self) -> Dict[str, Any]:
        cfg = self.cfg
        ckp = self.ckpt.load_resume()
        resume_id = ckp.get("swanlab_id") if ckp else None
        run_name = f"MiniQwen4-DPO-ep{cfg.train.epochs}-bs{cfg.train.batch_size}x{cfg.train.accumulation_steps}-beta{cfg.rl.beta}"
        tracker = self.init_tracker(run_name, resume_id)

        use_kernels = self.resolve_use_kernels()
        policy_model, tokenizer = build_mini_qwen4_model(
            config_path=cfg.model.config_path,
            tokenizer_dir=cfg.model.tokenizer_dir,
            from_pretrained=cfg.model.from_pretrained or None,
            device=self.runtime.device,
            use_kernels=use_kernels,
        )
        self.maybe_enable_gradient_checkpointing(policy_model)

        ref_device = "cpu" if cfg.rl.offload_ref_to_cpu else self.runtime.device
        ref_model, _ = build_mini_qwen4_model(
            config_path=cfg.model.config_path,
            tokenizer_dir=cfg.model.tokenizer_dir,
            from_pretrained=cfg.model.from_pretrained or None,
            device=ref_device,
            use_kernels=use_kernels if ref_device != "cpu" else False,
        )
        if ref_device != "cpu" and self.runtime.amp_dtype != torch.float32:
            ref_model = ref_model.to(dtype=self.runtime.amp_dtype)
        ref_model.eval()
        ref_model.requires_grad_(False)

        stats = summarize_model_params(policy_model)
        self.runtime.log(
            f"🎯 DPO Ready ({cfg.model.from_pretrained or 'scratch'}) | "
            f"Total: {stats['total_m']:.2f}M | ref_offload={cfg.rl.offload_ref_to_cpu}"
        )

        train_ds = MiniMindDPODataset(
            cfg.data.data_path, tokenizer, max_length=cfg.data.max_seq_len, max_samples=cfg.data.max_samples
        )
        collate_fn = make_dpo_collate(tokenizer.pad_token_id)

        optimizer = self.build_optimizer(policy_model.parameters())
        start_epoch, start_step = 0, 0
        if ckp is not None:
            policy_model.load_state_dict(ckp["model"])
            optimizer.load_state_dict(ckp["optimizer"])
            if ckp.get("scaler"):
                self.scaler.load_state_dict(ckp["scaler"])
            start_epoch = int(ckp.get("epoch", 0))
            start_step = int(ckp.get("step", 0))
            self.runtime.log(f"↩️ Resumed DPO from epoch={start_epoch + 1}, step={start_step}")

        policy_model = self.runtime.wrap_model(policy_model)
        aux_coef = getattr(self.runtime.unwrap_model(policy_model).config, "router_aux_loss_coef", 0.001) or 0.0
        train_sampler = DistributedSampler(train_ds) if self.runtime.is_distributed else None

        last_loss = 0.0
        global_steps_done = 0

        for epoch in range(start_epoch, cfg.train.epochs):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            self.runtime.setup_seed(cfg.train.seed + epoch)
            indices = torch.randperm(len(train_ds)).tolist()
            skip = start_step if (epoch == start_epoch and start_step > 0) else 0
            loader = DataLoader(
                train_ds,
                batch_sampler=SkipBatchSampler(train_sampler or indices, cfg.train.batch_size, skip),
                num_workers=self.resolve_num_workers(),
                pin_memory=(self.runtime.device_type == "cuda"),
                collate_fn=collate_fn,
            )
            iters = len(loader) + skip
            total_steps = cfg.train.epochs * iters
            policy_model.train()
            t0 = time.time()
            acc_hits, acc_total = 0, 0
            last_grad_norm = 0.0

            for step, batch in enumerate(loader, start=skip + 1):
                x = torch.cat([batch["chosen_ids"], batch["rejected_ids"]], dim=0).to(self.runtime.device, non_blocking=True)
                attn = torch.cat([batch["chosen_attn"], batch["rejected_attn"]], dim=0).to(self.runtime.device, non_blocking=True)
                mask = torch.cat([batch["chosen_mask"], batch["rejected_mask"]], dim=0).to(self.runtime.device, non_blocking=True)

                lr = self.update_lr(optimizer, epoch * iters + step, total_steps)
                with torch.no_grad():
                    if cfg.rl.offload_ref_to_cpu:
                        ref_logits = ref_model(input_ids=x.cpu(), attention_mask=attn.cpu(), use_cache=False).logits.to(
                            self.runtime.device
                        )
                    else:
                        with self.runtime.autocast():
                            ref_logits = ref_model(input_ids=x, attention_mask=attn, use_cache=False).logits

                with self.runtime.autocast():
                    pol_out = policy_model(input_ids=x, attention_mask=attn, use_cache=False)
                    ref_lp = sequence_log_probs(ref_logits, x, mask)
                    pol_lp = sequence_log_probs(pol_out.logits, x, mask)

                    bs_half = x.shape[0] // 2
                    c_pol, r_pol = pol_lp[:bs_half], pol_lp[bs_half:]
                    c_ref, r_ref = ref_lp[:bs_half], ref_lp[bs_half:]

                    margin = cfg.rl.beta * ((c_pol - c_ref) - (r_pol - r_ref))
                    dpo_loss = -F.logsigmoid(margin).mean()
                    aux_loss = (
                        pol_out.aux_loss
                        if getattr(pol_out, "aux_loss", None) is not None
                        else torch.tensor(0.0, device=self.runtime.device)
                    )
                    total_loss = dpo_loss + aux_coef * aux_loss
                    loss = total_loss / cfg.train.accumulation_steps

                self.scaler.scale(loss).backward()
                acc_hits += int((margin > 0).sum().item())
                acc_total += bs_half
                global_steps_done += 1

                if step % cfg.train.accumulation_steps == 0 or step == iters:
                    self.scaler.unscale_(optimizer)
                    last_grad_norm = self.runtime.clip_grad_norm(policy_model, policy_model.parameters(), cfg.optim.grad_clip)
                    self.scaler.step(optimizer)
                    self.scaler.update()
                    optimizer.zero_grad(set_to_none=True)

                last_loss = float(total_loss.item())
                hit_cap = cfg.train.max_steps > 0 and global_steps_done >= cfg.train.max_steps
                is_last = step == iters or hit_cap or self._preempt_requested

                if step % cfg.train.log_interval == 0 or is_last:
                    elapsed = max(time.time() - t0, 1e-6)
                    eta_min = elapsed / max(step - skip, 1) * (iters - step) / 60.0
                    win_rate = acc_hits / max(acc_total, 1)
                    mean_margin = float(margin.mean().item())
                    metrics = {
                        "loss": last_loss,
                        "dpo_loss": float(dpo_loss.item()),
                        "reward_margin": mean_margin,
                        "win_rate": win_rate,
                        "aux_loss": float(aux_loss.item()),
                        "grad_norm": last_grad_norm,
                        "learning_rate": lr,
                        "peak_vram_gb": self.runtime.peak_vram_gb(),
                    }
                    line = (
                        f"Epoch:[{epoch + 1}/{cfg.train.epochs}]({step}/{iters}) | "
                        f"loss: {last_loss:.4f} | dpo: {dpo_loss.item():.4f} | "
                        f"margin: {mean_margin:+.4f} | win: {win_rate * 100:.1f}% | lr: {lr:.2e} | eta: {eta_min:.1f}m"
                    )
                    tracker.log_metrics(epoch * iters + step, metrics, console_line=line)
                    acc_hits, acc_total = 0, 0

                if step % cfg.checkpoint.save_interval == 0 or is_last:
                    policy_model.eval()
                    self.ckpt.save_hf_export(policy_model, tokenizer, save_dtype=self.runtime.dtype_str, step=step)
                    self.ckpt.save_resume(
                        model=policy_model,
                        optimizer=optimizer,
                        scaler=self.scaler,
                        epoch=epoch,
                        step=step,
                        swanlab_id=tracker.swanlab_id,
                    )
                    self.ckpt.mirror_now([tracker.metrics_path])
                    self.runtime.log(f"💾 Saved DPO checkpoint (step={step}) -> {cfg.checkpoint.save_dir}")
                    policy_model.train()

                if hit_cap or self._preempt_requested:
                    break
            if self._preempt_requested or (cfg.train.max_steps > 0 and global_steps_done >= cfg.train.max_steps):
                break

        return {"stage": "dpo", "last_loss": last_loss, "steps_executed": global_steps_done}
