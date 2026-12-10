from __future__ import annotations

import time
from typing import Any, Dict, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, DistributedSampler

from mini_qwen4.dataset import MiniMindRLAIFDataset
from mini_qwen4.modeling import (
    build_mini_qwen4_model,
    build_qwen4_image_processor,
    get_text_config,
    is_unified_multimodal_model,
    summarize_model_params,
)
from mini_qwen4.rl.rewards import RewardPipeline
from mini_qwen4.trainer_utils import SkipBatchSampler
from mini_qwen4.trainers.base import BaseTrainer


def get_per_token_logps_and_entropy(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    num_gen_tokens: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    logits = out.logits[:, :-1, :].float()
    labels = input_ids[:, 1:]
    gen_logits = logits[:, -num_gen_tokens:, :]
    gen_labels = labels[:, -num_gen_tokens:]
    log_probs = F.log_softmax(gen_logits, dim=-1)
    probs = log_probs.exp()
    entropy = -(probs * log_probs).sum(dim=-1)
    token_lp = torch.gather(log_probs, dim=-1, index=gen_labels.unsqueeze(-1)).squeeze(-1)
    aux_loss = (
        out.aux_loss
        if getattr(out, "aux_loss", None) is not None
        else torch.tensor(0.0, device=input_ids.device)
    )
    return token_lp, entropy, aux_loss


class GRPOTrainer(BaseTrainer):
    """
    Stage 4: Enterprise-style GRPO / CISPO Online RL Trainer:
      - Pluggable RewardPipeline (verl-style composable verifiable rewards)
      - Policy entropy & clip-fraction monitoring (prevents entropy collapse)
      - Multi-step inner PPO/GRPO epochs (`rl.ppo_epochs`)
      - Full checkpoint resume (unlike legacy script)
    """

    def train(self) -> Dict[str, Any]:
        cfg = self.cfg
        ckp = self.ckpt.load_resume()
        resume_id = ckp.get("swanlab_id") if ckp else None
        run_name = f"MiniQwen4-{cfg.rl.loss_type.upper()}-G{cfg.rl.num_generations}-lr{cfg.optim.learning_rate}"
        tracker = self.init_tracker(run_name, resume_id)

        use_kernels = self.resolve_use_kernels()
        policy_model, tokenizer = build_mini_qwen4_model(
            config_path=cfg.model.config_path,
            tokenizer_dir=cfg.model.tokenizer_dir,
            from_pretrained=cfg.model.from_pretrained or None,
            device=self.runtime.device,
            use_kernels=use_kernels,
        )
        tokenizer.padding_side = "left"
        unified = is_unified_multimodal_model(policy_model)
        image_processor = None
        if unified:
            # Keep native vision tower frozen during text-only verifiable RL so visual alignment is preserved 100%
            for p in policy_model.model.visual.parameters():
                p.requires_grad = False
            image_processor = build_qwen4_image_processor(
                min_pixels=cfg.vl.min_pixels, max_pixels=cfg.vl.max_pixels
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

        reward_pipeline = RewardPipeline(cfg.rl.rewards)
        stats = summarize_model_params(policy_model)
        self.runtime.log(
            f"🏆 {cfg.rl.loss_type.upper()} Online RL Ready | Total: {stats['total_m']:.2f}M | "
            f"Rewards: {[c.name for c in reward_pipeline.components]}"
        )

        ds = MiniMindRLAIFDataset(
            cfg.data.data_path,
            tokenizer,
            max_samples=cfg.data.max_samples,
            open_thinking=cfg.data.open_thinking,
        )

        trainable_params = [p for p in policy_model.parameters() if p.requires_grad]
        optimizer = self.build_optimizer(trainable_params)
        start_epoch, start_step = 0, 0
        if ckp is not None:
            policy_model.load_state_dict(ckp["model"])
            optimizer.load_state_dict(ckp["optimizer"])
            if ckp.get("scaler"):
                self.scaler.load_state_dict(ckp["scaler"])
            start_epoch = int(ckp.get("epoch", 0))
            start_step = int(ckp.get("step", 0))
            self.runtime.log(f"↩️ Resumed {cfg.rl.loss_type.upper()} from epoch={start_epoch + 1}, step={start_step}")

        policy_model = self.runtime.wrap_model(policy_model)
        raw_policy = self.runtime.unwrap_model(policy_model)
        tcfg = get_text_config(raw_policy)
        aux_coef = getattr(tcfg, "router_aux_loss_coef", 0.001) or 0.0
        train_sampler = DistributedSampler(ds) if self.runtime.is_distributed else None

        last_reward = 0.0
        global_steps_done = 0

        for epoch in range(start_epoch, cfg.train.epochs):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            self.runtime.setup_seed(cfg.train.seed + epoch)
            indices = torch.randperm(len(ds)).tolist()
            skip = start_step if (epoch == start_epoch and start_step > 0) else 0
            loader = DataLoader(
                ds,
                batch_sampler=SkipBatchSampler(train_sampler or indices, cfg.train.batch_size, skip),
            )
            iters = len(loader) + skip
            total_steps = cfg.train.epochs * iters
            t0 = time.time()

            for step, batch in enumerate(loader, start=skip + 1):
                prompts = batch["prompt"]
                user_texts = batch["user_text"]
                ground_truths = batch.get("ground_truth", [""] * len(prompts))
                enc = tokenizer(
                    prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=cfg.rl.max_prompt_len,
                    add_special_tokens=False,
                ).to(self.runtime.device)
                prompt_len = enc["input_ids"].shape[1]

                # 1. On-policy Group Rollout
                raw_policy.eval()
                prev_rl = getattr(tcfg, "output_router_logits", True)
                tcfg.output_router_logits = False
                G = cfg.rl.num_generations
                rep_ids = enc["input_ids"].repeat_interleave(G, dim=0)
                rep_attn = enc["attention_mask"].repeat_interleave(G, dim=0)
                with torch.no_grad(), self.runtime.autocast():
                    gen_out = raw_policy.generate(
                        input_ids=rep_ids,
                        attention_mask=rep_attn,
                        max_new_tokens=cfg.rl.max_gen_len,
                        do_sample=True,
                        temperature=cfg.rl.temperature,
                        top_p=cfg.rl.top_p,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                tcfg.output_router_logits = prev_rl

                comp_ids = gen_out[:, prompt_len:]
                num_gen = comp_ids.shape[1]
                if num_gen == 0:
                    continue

                is_eos = comp_ids == tokenizer.eos_token_id
                finished_eos = is_eos.any(dim=1).cpu().tolist()
                first_eos = torch.where(
                    is_eos.any(dim=1),
                    is_eos.int().argmax(dim=1),
                    torch.full((comp_ids.shape[0],), num_gen - 1, device=self.runtime.device),
                )
                seq_idx = torch.arange(num_gen, device=self.runtime.device).unsqueeze(0)
                comp_mask = (seq_idx <= first_eos.unsqueeze(1)).float()
                full_attn = torch.cat([rep_attn, comp_mask.long()], dim=1)

                responses = tokenizer.batch_decode(comp_ids, skip_special_tokens=True)
                rep_user_texts = [u for u in user_texts for _ in range(G)]
                rep_metas = [{"ground_truth": g} for g in ground_truths for _ in range(G)]
                rewards, reward_breakdown = reward_pipeline.score_batch(
                    rep_user_texts, responses, finished_eos, metas=rep_metas
                )
                rewards = rewards.to(self.runtime.device)

                B = len(prompts)
                grouped = rewards.view(B, G)
                adv = (grouped - grouped.mean(dim=1, keepdim=True)) / (grouped.std(dim=1, keepdim=True) + 1e-4)
                adv = adv.view(-1)

                # Reference & behavior policy log-probs
                with torch.no_grad():
                    if cfg.rl.offload_ref_to_cpu:
                        ref_lp, _, _ = get_per_token_logps_and_entropy(ref_model, gen_out.cpu(), full_attn.cpu(), num_gen)
                        ref_lp = ref_lp.to(self.runtime.device)
                    else:
                        with self.runtime.autocast():
                            ref_lp, _, _ = get_per_token_logps_and_entropy(ref_model, gen_out, full_attn, num_gen)

                    with self.runtime.autocast():
                        old_lp, _, _ = get_per_token_logps_and_entropy(policy_model, gen_out, full_attn, num_gen)
                        old_lp = old_lp.detach()

                # 2. Policy Update (supports ppo_epochs >= 1)
                policy_model.train()
                lr = self.update_lr(optimizer, epoch * iters + step, total_steps)
                last_grad_norm = 0.0
                for _ in range(max(1, cfg.rl.ppo_epochs)):
                    with self.runtime.autocast():
                        pol_lp, entropy, aux_loss = get_per_token_logps_and_entropy(
                            policy_model, gen_out, full_attn, num_gen
                        )
                        ratio = torch.exp(torch.clamp(pol_lp - old_lp, -10.0, 10.0))
                        clipped_ratio = torch.clamp(ratio, 1.0 - cfg.rl.epsilon, 1.0 + cfg.rl.epsilon)
                        if cfg.rl.loss_type == "cispo":
                            pg_loss_tok = -(clipped_ratio.detach() * adv.unsqueeze(1) * pol_lp)
                        else:
                            pg_loss_tok = -torch.min(ratio * adv.unsqueeze(1), clipped_ratio * adv.unsqueeze(1))

                        log_r = torch.clamp(ref_lp - pol_lp, -10.0, 10.0)
                        kl_tok = torch.exp(log_r) - log_r - 1.0
                        per_tok_loss = pg_loss_tok + cfg.rl.beta * kl_tok
                        rl_loss = ((per_tok_loss * comp_mask).sum(dim=1) / comp_mask.sum(dim=1).clamp_min(1.0)).mean()
                        total_loss = rl_loss + aux_coef * aux_loss

                    optimizer.zero_grad(set_to_none=True)
                    self.scaler.scale(total_loss).backward()
                    self.scaler.unscale_(optimizer)
                    last_grad_norm = self.runtime.clip_grad_norm(policy_model, trainable_params, cfg.optim.grad_clip)
                    self.scaler.step(optimizer)
                    self.scaler.update()

                global_steps_done += 1
                last_reward = float(rewards.mean().item())
                hit_cap = cfg.train.max_steps > 0 and global_steps_done >= cfg.train.max_steps
                is_last = step == iters or hit_cap or self._preempt_requested

                if step % cfg.train.log_interval == 0 or is_last:
                    elapsed = max(time.time() - t0, 1e-6)
                    eta_min = elapsed / max(step - skip, 1) * (iters - step) / 60.0
                    denom = comp_mask.sum().clamp_min(1.0)
                    mean_kl = float(((kl_tok * comp_mask).sum() / denom).item())
                    mean_ent = float(((entropy * comp_mask).sum() / denom).item())
                    clip_frac = float((((ratio - clipped_ratio).abs() > 1e-6).float() * comp_mask).sum().item() / denom.item())
                    avg_len = float(comp_mask.sum(dim=1).mean().item())
                    metrics = {
                        "loss": float(total_loss.item()),
                        "reward": last_reward,
                        "kl_div": mean_kl,
                        "policy_entropy": mean_ent,
                        "clip_fraction": clip_frac,
                        "avg_gen_len": avg_len,
                        "aux_loss": float(aux_loss.item()),
                        "grad_norm": last_grad_norm,
                        "learning_rate": lr,
                        "peak_vram_gb": self.runtime.peak_vram_gb(),
                        **reward_breakdown,
                    }
                    line = (
                        f"Epoch:[{epoch + 1}/{cfg.train.epochs}]({step}/{iters}) | "
                        f"loss: {total_loss.item():.4f} | reward: {last_reward:+.3f} | "
                        f"kl: {mean_kl:.4f} | ent: {mean_ent:.3f} | clip: {clip_frac * 100:.1f}% | "
                        f"len: {avg_len:.1f} | eta: {eta_min:.1f}m"
                    )
                    tracker.log_metrics(epoch * iters + step, metrics, console_line=line)

                if step % cfg.checkpoint.save_interval == 0 or is_last:
                    policy_model.eval()
                    self.ckpt.save_hf_export(
                        policy_model,
                        tokenizer,
                        save_dtype=self.runtime.dtype_str,
                        step=step,
                        image_processor=image_processor,
                    )
                    self.ckpt.save_resume(
                        model=policy_model,
                        optimizer=optimizer,
                        scaler=self.scaler,
                        epoch=epoch,
                        step=step,
                        swanlab_id=tracker.swanlab_id,
                    )
                    self.ckpt.mirror_now([tracker.metrics_path])
                    self.runtime.log(f"💾 Saved {cfg.rl.loss_type.upper()} checkpoint (step={step}) -> {cfg.checkpoint.save_dir}")

                if hit_cap or self._preempt_requested:
                    break
            if self._preempt_requested or (cfg.train.max_steps > 0 and global_steps_done >= cfg.train.max_steps):
                break

        return {"stage": "grpo", "last_reward": last_reward, "steps_executed": global_steps_done}
