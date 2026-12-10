from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from mini_qwen4.modeling import (
    build_mini_qwen4_model,
    build_qwen4_image_processor,
    get_text_config,
    is_unified_multimodal_model,
    summarize_model_params,
)
from mini_qwen4.rl.tools_sandbox import execute_tool_call, parse_tool_calls
from mini_qwen4.trainer_utils import SkipBatchSampler
from mini_qwen4.trainers.base import BaseTrainer


class AgenticRLDataset(Dataset):
    """
    Loads verifiable multi-turn Tool-Use & Agentic RL prompts:
      {"conversations": [...], "gt": ["20758280"], "expect_tool": "calculate_math"}
    `expect_tool` can be "" when the prompt should be answered directly without tool calling.
    """

    def __init__(self, file_path: str, tokenizer, max_samples: int = 0, open_thinking: bool = False):
        super().__init__()
        self.tokenizer = tokenizer
        self.open_thinking = open_thinking
        self.samples: List[Dict[str, Any]] = []
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                self.samples.append(json.loads(line))
                if max_samples > 0 and len(self.samples) >= max_samples:
                    break

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        sample = self.samples[index]
        convs = sample["conversations"]
        tools = None
        msgs = []
        for m in convs:
            msg = dict(m)
            if msg.get("role") == "system" and msg.get("tools"):
                tools = json.loads(msg["tools"]) if isinstance(msg["tools"], str) else msg["tools"]
            if msg.get("role") == "assistant" and not str(msg.get("content", "")).strip():
                continue
            msgs.append(msg)
        if msgs and msgs[-1].get("role") == "assistant":
            msgs = msgs[:-1]

        prompt = self.tokenizer.apply_chat_template(
            msgs,
            tools=tools,
            tokenize=False,
            add_generation_prompt=True,
            open_thinking=self.open_thinking,
        )
        gt = sample.get("gt", [])
        if isinstance(gt, str):
            gt = [gt] if gt else []
        return {
            "prompt": prompt,
            "gt_json": json.dumps(gt, ensure_ascii=False),
            "expect_tool": str(sample.get("expect_tool", "")),
        }


def _masked_logps_and_entropy(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    logits = out.logits[:, :-1, :].float()
    labels = input_ids[:, 1:]
    log_probs = F.log_softmax(logits, dim=-1)
    probs = log_probs.exp()
    entropy = -(probs * log_probs).sum(dim=-1)
    token_lp = torch.gather(log_probs, dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
    aux_loss = (
        out.aux_loss
        if getattr(out, "aux_loss", None) is not None
        else torch.tensor(0.0, device=input_ids.device)
    )
    return token_lp, entropy, aux_loss


def _score_agentic_trajectory(
    turn1_text: str,
    final_text: str,
    valid_calls: List[Dict[str, Any]],
    malformed_calls: int,
    exec_ok_count: int,
    gt_list: List[str],
    expect_tool: str,
    finished_eos: bool,
) -> Tuple[float, Dict[str, float]]:
    r_tool = 0.0
    r_exec = 0.0
    r_ans = 0.0
    r_fmt = 0.25 if finished_eos else -0.25

    if expect_tool:
        if valid_calls and malformed_calls == 0:
            names = [c.get("name", "") for c in valid_calls]
            all_right_tool = all(n == expect_tool for n in names)
            if all_right_tool and exec_ok_count == len(valid_calls):
                r_tool = 0.7
                r_exec = 0.5
            elif all_right_tool:
                # Right tool name but invalid/missing arguments (strict schema rejected it!)
                r_tool = 0.1
                r_exec = -0.6
            else:
                # Wrong tool name — penalize sharply to prevent reward hacking!
                r_tool = -0.8
                r_exec = -0.5
        elif malformed_calls > 0:
            r_tool = -0.6
            r_exec = -0.4
        else:
            # Did not call tool when expected
            r_tool = -0.5
    else:
        # Negative calibration: tools listed in system prompt, but no tool call needed
        if not valid_calls and malformed_calls == 0:
            r_tool = 0.6
        else:
            r_tool = -0.8
            r_exec = -0.3

    # Exact ground-truth verification on final assistant text
    target_text = (final_text or turn1_text).strip().lower()
    if gt_list:
        hits = 0
        for g in gt_list:
            alts = [a.strip().lower() for a in str(g).split("|") if a.strip()]
            if any(a in target_text for a in alts):
                hits += 1
        ratio = hits / len(gt_list)
        if ratio >= 1.0:
            r_ans = 1.6
        elif ratio > 0.0:
            r_ans = 0.4 * ratio
        else:
            r_ans = -0.6

    # Anti-repetition guard
    if len(target_text) > 30:
        ngrams = [target_text[i : i + 4] for i in range(len(target_text) - 3)]
        uniq = len(set(ngrams)) / max(len(ngrams), 1)
        if uniq < 0.65:
            r_fmt -= (0.65 - uniq) * 2.0

    total = r_tool + r_exec + r_ans + r_fmt
    return total, {
        "reward/tool_format": r_tool,
        "reward/tool_exec": r_exec,
        "reward/final_answer": r_ans,
        "reward/eos_clean": r_fmt,
    }


class AgenticRLTrainer(BaseTrainer):
    """
    Stage 5: Genuine Multi-Turn Tool-Use Agentic RL Trainer (CISPO / GRPO):
      - Turn 1: Policy generates response (including single or parallel `<tool_call>` JSON blocks)
      - Sandbox Execution: Real AST/tool execution produces `<tool_response>` observation turns
      - Turn 2: Policy reads `<tool_response>` and generates grounded final answer
      - Environment Masking: Policy gradient & KL computed STRICTLY on assistant-generated tokens
        (environment `<tool_response>` tokens are masked out with 0 — matching Qwen4 / verl Agentic RL!)
      - Preserves native Vision Tower weights frozen when operating on `Qwen4MoeForConditionalGeneration`.
    """

    def train(self) -> Dict[str, Any]:
        cfg = self.cfg
        ckp = self.ckpt.load_resume()
        resume_id = ckp.get("swanlab_id") if ckp else None
        run_name = f"MiniQwen4-AgenticRL-{cfg.rl.loss_type.upper()}-G{cfg.rl.num_generations}-lr{cfg.optim.learning_rate}"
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

        stats = summarize_model_params(policy_model)
        self.runtime.log(
            f"🤖 Agentic Tool-Use RL ({cfg.rl.loss_type.upper()}) Ready | Total: {stats['total_m']:.2f}M | "
            f"Trainable: {stats['trainable_m']:.2f}M | G={cfg.rl.num_generations}"
        )

        ds = AgenticRLDataset(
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
            self.runtime.log(f"↩️ Resumed AgenticRL from epoch={start_epoch + 1}, step={start_step}")

        policy_model = self.runtime.wrap_model(policy_model)
        raw_policy = self.runtime.unwrap_model(policy_model)
        tcfg = get_text_config(raw_policy)
        aux_coef = getattr(tcfg, "router_aux_loss_coef", 0.001) or 0.0
        train_sampler = DistributedSampler(ds) if self.runtime.is_distributed else None

        eos_ids = [tokenizer.eos_token_id]
        im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0 and im_end not in eos_ids:
            eos_ids.append(im_end)

        turn2_prefix = "<|im_start|>assistant\n" + ("<think>\n" if cfg.data.open_thinking else "<think>\n\n</think>\n\n")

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
                gt_lists = [json.loads(s) for s in batch["gt_json"]]
                expect_tools = batch["expect_tool"]
                B = len(prompts)
                G = cfg.rl.num_generations

                enc1 = tokenizer(
                    prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=cfg.rl.max_prompt_len,
                    add_special_tokens=False,
                ).to(self.runtime.device)
                p1_len = enc1["input_ids"].shape[1]

                # 1. Turn 1 Rollout
                raw_policy.eval()
                prev_rl = getattr(tcfg, "output_router_logits", True)
                tcfg.output_router_logits = False
                rep_ids1 = enc1["input_ids"].repeat_interleave(G, dim=0)
                rep_attn1 = enc1["attention_mask"].repeat_interleave(G, dim=0)
                with torch.no_grad(), self.runtime.autocast():
                    gen1 = raw_policy.generate(
                        input_ids=rep_ids1,
                        attention_mask=rep_attn1,
                        max_new_tokens=cfg.rl.max_gen_len,
                        do_sample=True,
                        temperature=cfg.rl.temperature,
                        top_p=cfg.rl.top_p,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=eos_ids,
                    )

                # 2. Sandbox Execution for any trajectory emitting `<tool_call>`
                N = B * G
                t1_ids_list: List[List[int]] = []
                t1_texts: List[str] = []
                t1_eos_flags: List[bool] = []
                parsed_calls_list: List[List[Dict[str, Any]]] = []
                malformed_list: List[int] = []
                exec_ok_list: List[int] = []
                env_obs_ids_list: List[List[int]] = []
                turn2_indices: List[int] = []
                turn2_prompts_ids: List[List[int]] = []

                for i in range(N):
                    # Strip left padding from prompt
                    p_mask = rep_attn1[i].bool()
                    p_toks = rep_ids1[i][p_mask].tolist()
                    c1_raw = gen1[i, p1_len:].tolist()
                    c1_toks: List[int] = []
                    hit_eos = False
                    for tid in c1_raw:
                        c1_toks.append(tid)
                        if tid in eos_ids:
                            hit_eos = True
                            break
                    t1_ids_list.append(c1_toks)
                    t1_eos_flags.append(hit_eos)
                    t1_txt = tokenizer.decode(c1_toks, skip_special_tokens=True)
                    t1_texts.append(t1_txt)

                    v_calls, m_cnt = parse_tool_calls(t1_txt)
                    parsed_calls_list.append(v_calls)
                    malformed_list.append(m_cnt)

                    if v_calls:
                        obs_blocks = []
                        ok_cnt = 0
                        for call in v_calls[:4]:
                            ok, res_str = execute_tool_call(call)
                            if ok:
                                ok_cnt += 1
                            obs_blocks.append(f"<tool_response>\n{res_str}\n</tool_response>")
                        exec_ok_list.append(ok_cnt)
                        obs_str = "\n<|im_start|>user\n" + "\n".join(obs_blocks) + "<|im_end|>\n" + turn2_prefix
                        obs_toks = tokenizer(obs_str, add_special_tokens=False).input_ids
                        env_obs_ids_list.append(obs_toks)
                        turn2_indices.append(i)
                        turn2_prompts_ids.append(p_toks + c1_toks + obs_toks)
                    else:
                        exec_ok_list.append(0)
                        env_obs_ids_list.append([])

                # 3. Turn 2 Rollout (batched ONLY for trajectories that executed a tool!)
                t2_ids_list: List[List[int]] = [[] for _ in range(N)]
                t2_texts: List[str] = ["" for _ in range(N)]
                final_eos_flags = list(t1_eos_flags)

                if turn2_indices:
                    max_p2 = max(len(x) for x in turn2_prompts_ids)
                    p2_ids = torch.full((len(turn2_indices), max_p2), tokenizer.pad_token_id, dtype=torch.long, device=self.runtime.device)
                    p2_attn = torch.zeros((len(turn2_indices), max_p2), dtype=torch.long, device=self.runtime.device)
                    for row_idx, seq in enumerate(turn2_prompts_ids):
                        L = len(seq)
                        p2_ids[row_idx, max_p2 - L :] = torch.tensor(seq, dtype=torch.long, device=self.runtime.device)
                        p2_attn[row_idx, max_p2 - L :] = 1
                    with torch.no_grad(), self.runtime.autocast():
                        gen2 = raw_policy.generate(
                            input_ids=p2_ids,
                            attention_mask=p2_attn,
                            max_new_tokens=min(cfg.rl.max_gen_len, 128),
                            do_sample=True,
                            temperature=cfg.rl.temperature,
                            top_p=cfg.rl.top_p,
                            pad_token_id=tokenizer.pad_token_id,
                            eos_token_id=eos_ids,
                        )
                    for row_idx, traj_i in enumerate(turn2_indices):
                        c2_raw = gen2[row_idx, max_p2:].tolist()
                        c2_toks: List[int] = []
                        hit_eos2 = False
                        for tid in c2_raw:
                            c2_toks.append(tid)
                            if tid in eos_ids:
                                hit_eos2 = True
                                break
                        t2_ids_list[traj_i] = c2_toks
                        t2_texts[traj_i] = tokenizer.decode(c2_toks, skip_special_tokens=True)
                        final_eos_flags[traj_i] = hit_eos2

                tcfg.output_router_logits = prev_rl

                # 4. Pack Full Trajectories with Strict Assistant-Only Action Mask (masking `<tool_response>`!)
                full_seqs: List[List[int]] = []
                action_masks: List[List[float]] = []
                rewards_list: List[float] = []
                bd_accum: Dict[str, float] = {}

                for i in range(N):
                    b_idx = i // G
                    p_toks = rep_ids1[i][rep_attn1[i].bool()].tolist()
                    c1 = t1_ids_list[i]
                    obs = env_obs_ids_list[i]
                    c2 = t2_ids_list[i]

                    seq = p_toks + c1 + obs + c2
                    # Mask aligned with token positions (later shifted by 1 for next-token prediction!)
                    mask = [0.0] * len(p_toks) + [1.0] * len(c1) + [0.0] * len(obs) + [1.0] * len(c2)
                    full_seqs.append(seq)
                    action_masks.append(mask)

                    rew, bd = _score_agentic_trajectory(
                        turn1_text=t1_texts[i],
                        final_text=t2_texts[i],
                        valid_calls=parsed_calls_list[i],
                        malformed_calls=malformed_list[i],
                        exec_ok_count=exec_ok_list[i],
                        gt_list=gt_lists[b_idx],
                        expect_tool=expect_tools[b_idx],
                        finished_eos=final_eos_flags[i],
                    )
                    rewards_list.append(rew)
                    for k, v in bd.items():
                        bd_accum[k] = bd_accum.get(k, 0.0) + v

                max_T = max(len(s) for s in full_seqs)
                if max_T < 4:
                    continue
                full_ids = torch.full((N, max_T), tokenizer.pad_token_id, dtype=torch.long, device=self.runtime.device)
                full_attn = torch.zeros((N, max_T), dtype=torch.long, device=self.runtime.device)
                act_mask = torch.zeros((N, max_T - 1), dtype=torch.float32, device=self.runtime.device)
                for i, (s, m) in enumerate(zip(full_seqs, action_masks)):
                    L = len(s)
                    full_ids[i, :L] = torch.tensor(s, dtype=torch.long, device=self.runtime.device)
                    full_attn[i, :L] = 1
                    # Shifted target positions 1..L-1
                    act_mask[i, : L - 1] = torch.tensor(m[1:L], dtype=torch.float32, device=self.runtime.device)

                rewards = torch.tensor(rewards_list, dtype=torch.float32, device=self.runtime.device)
                grouped = rewards.view(B, G)
                adv = (grouped - grouped.mean(dim=1, keepdim=True)) / (grouped.std(dim=1, keepdim=True) + 1e-4)
                adv = adv.view(-1)

                with torch.no_grad():
                    if cfg.rl.offload_ref_to_cpu:
                        ref_lp, _, _ = _masked_logps_and_entropy(ref_model, full_ids.cpu(), full_attn.cpu())
                        ref_lp = ref_lp.to(self.runtime.device)
                    else:
                        with self.runtime.autocast():
                            ref_lp, _, _ = _masked_logps_and_entropy(ref_model, full_ids, full_attn)
                    with self.runtime.autocast():
                        old_lp, _, _ = _masked_logps_and_entropy(policy_model, full_ids, full_attn)
                        old_lp = old_lp.detach()

                # 5. CISPO / GRPO Policy Update on Assistant-Only Action Tokens
                policy_model.train()
                if unified:
                    raw_policy.model.visual.eval()
                lr = self.update_lr(optimizer, epoch * iters + step, total_steps)
                last_grad_norm = 0.0

                for _ in range(max(1, cfg.rl.ppo_epochs)):
                    with self.runtime.autocast():
                        pol_lp, entropy, aux_loss = _masked_logps_and_entropy(policy_model, full_ids, full_attn)
                        ratio = torch.exp(torch.clamp(pol_lp - old_lp, -10.0, 10.0))
                        clipped_ratio = torch.clamp(ratio, 1.0 - cfg.rl.epsilon, 1.0 + cfg.rl.epsilon)
                        if cfg.rl.loss_type == "cispo":
                            pg_loss_tok = -(clipped_ratio.detach() * adv.unsqueeze(1) * pol_lp)
                        else:
                            pg_loss_tok = -torch.min(ratio * adv.unsqueeze(1), clipped_ratio * adv.unsqueeze(1))

                        log_r = torch.clamp(ref_lp - pol_lp, -10.0, 10.0)
                        kl_tok = torch.exp(log_r) - log_r - 1.0
                        per_tok_loss = pg_loss_tok + cfg.rl.beta * kl_tok
                        rl_loss = ((per_tok_loss * act_mask).sum(dim=1) / act_mask.sum(dim=1).clamp_min(1.0)).mean()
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
                    denom = act_mask.sum().clamp_min(1.0)
                    mean_kl = float(((kl_tok * act_mask).sum() / denom).item())
                    mean_ent = float(((entropy * act_mask).sum() / denom).item())
                    tool_rate = len(turn2_indices) / max(N, 1)
                    bd_avg = {k: v / max(N, 1) for k, v in bd_accum.items()}
                    metrics = {
                        "loss": float(total_loss.item()),
                        "reward": last_reward,
                        "tool_call_rate": tool_rate,
                        "kl_div": mean_kl,
                        "policy_entropy": mean_ent,
                        "grad_norm": last_grad_norm,
                        "learning_rate": lr,
                        "peak_vram_gb": self.runtime.peak_vram_gb(),
                        **bd_avg,
                    }
                    line = (
                        f"[AgenticRL] Step ({step}/{iters}) | loss: {total_loss.item():.4f} | "
                        f"reward: {last_reward:+.3f} (ans:{bd_avg.get('reward/final_answer', 0):+.2f}, "
                        f"tool:{bd_avg.get('reward/tool_format', 0):+.2f}) | "
                        f"tool_rate: {tool_rate * 100:.0f}% | kl: {mean_kl:.4f} | eta: {eta_min:.1f}m"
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
                    self.runtime.log(f"💾 Saved AgenticRL checkpoint (step={step}) -> {cfg.checkpoint.save_dir}")

                if hit_cap or self._preempt_requested:
                    break
            if self._preempt_requested or (cfg.train.max_steps > 0 and global_steps_done >= cfg.train.max_steps):
                break

        return {"stage": "agentic_rl", "last_reward": last_reward, "steps_executed": global_steps_done}
