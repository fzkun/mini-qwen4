from __future__ import annotations

import math
import signal
from abc import ABC, abstractmethod
from typing import Any, Dict, Iterable, List, Optional

import torch

from mini_qwen4.config.schema import ExperimentConfig
from mini_qwen4.engine.checkpoint import CheckpointManager
from mini_qwen4.engine.runtime import DistributedRuntime
from mini_qwen4.engine.tracking import MetricsTracker


def cosine_lr_with_warmup(
    current_step: int,
    total_steps: int,
    base_lr: float,
    warmup_ratio: float = 0.03,
    min_lr_ratio: float = 0.1,
) -> float:
    total_steps = max(1, total_steps)
    warmup = max(1, int(warmup_ratio * total_steps)) if warmup_ratio > 0 else 0
    if warmup > 0 and current_step <= warmup:
        return base_lr * current_step / warmup
    progress = (current_step - warmup) / max(1, total_steps - warmup)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


class BaseTrainer(ABC):
    """
    Shared industrial trainer foundation for Pretrain / SFT / DPO / GRPO / VL.
    Owns runtime, AMP/GradScaler, optimizer builder, preemption signal handling,
    checkpoint lifecycle, and observability tracking.
    """

    def __init__(self, cfg: ExperimentConfig):
        cfg.validate()
        self.cfg = cfg
        self.runtime = DistributedRuntime(cfg.dist, seed=cfg.train.seed)
        self.ckpt = CheckpointManager(cfg.checkpoint, self.runtime)
        self.scaler = self.runtime.make_grad_scaler()
        self.tracker: Optional[MetricsTracker] = None
        self._preempt_requested = False
        self._prev_handlers: Dict[int, Any] = {}

    def _install_preemption_handlers(self) -> None:
        if not self.cfg.checkpoint.save_on_preempt:
            return

        def _handler(signum, _frame):
            self._preempt_requested = True
            self.runtime.log(f"⚠️ 收到中断信号 ({signum})，将在本步完成后立即保存断点并同步镜像...")

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                self._prev_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _handler)
            except ValueError:
                # Signal handlers can only be registered from the main thread
                pass

    def _restore_preemption_handlers(self) -> None:
        for sig, prev in self._prev_handlers.items():
            try:
                signal.signal(sig, prev)
            except ValueError:
                pass
        self._prev_handlers.clear()

    def build_optimizer(self, param_groups_or_params: Iterable[Any]) -> torch.optim.Optimizer:
        use_fused = bool(
            self.cfg.optim.fused_adamw
            and self.runtime.device_type == "cuda"
            and self.runtime.hw.compute_capability[0] >= 8
        )
        kwargs: Dict[str, Any] = {
            "lr": self.cfg.optim.learning_rate,
            "betas": self.cfg.optim.betas,
            "weight_decay": self.cfg.optim.weight_decay,
        }
        if use_fused:
            kwargs["fused"] = True
        try:
            return torch.optim.AdamW(param_groups_or_params, **kwargs)
        except (TypeError, RuntimeError):
            kwargs.pop("fused", None)
            return torch.optim.AdamW(param_groups_or_params, **kwargs)

    def resolve_use_kernels(self) -> bool:
        if self.cfg.model.use_kernels is not None:
            return bool(self.cfg.model.use_kernels)
        return self.runtime.hw.use_kernels

    def resolve_num_workers(self) -> int:
        if self.cfg.data.num_workers is not None:
            return int(self.cfg.data.num_workers)
        return self.runtime.hw.recommended_num_workers

    def maybe_enable_gradient_checkpointing(self, model: torch.nn.Module) -> None:
        if not self.cfg.model.gradient_checkpointing:
            return
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
            self.runtime.log("🧠 Gradient checkpointing enabled (saves VRAM on Colab T4/L4)")

    def update_lr(
        self,
        optimizer: torch.optim.Optimizer,
        current_step: int,
        total_steps: int,
        base_lrs: Optional[List[float]] = None,
    ) -> float:
        lrs = base_lrs or [self.cfg.optim.learning_rate] * len(optimizer.param_groups)
        last_lr = 0.0
        for pg, blr in zip(optimizer.param_groups, lrs):
            lr = cosine_lr_with_warmup(
                current_step=current_step,
                total_steps=total_steps,
                base_lr=blr,
                warmup_ratio=self.cfg.optim.warmup_ratio,
                min_lr_ratio=self.cfg.optim.min_lr_ratio,
            )
            pg["lr"] = lr
            last_lr = lr
        return optimizer.param_groups[0]["lr"] if optimizer.param_groups else last_lr

    def init_tracker(self, default_name: str, resume_swanlab_id: Optional[str]) -> MetricsTracker:
        self.tracker = MetricsTracker(
            cfg=self.cfg.tracking,
            runtime=self.runtime,
            default_metrics_dir=self.cfg.checkpoint.save_dir,
            run_config={**self.cfg.to_dict(), "hardware": self.runtime.summary()},
            default_experiment_name=default_name,
            resume_swanlab_id=resume_swanlab_id,
        )
        return self.tracker

    def run(self) -> Dict[str, Any]:
        self.runtime.log(f"🖥️  Runtime Profile: {self.runtime.summary()}")
        self._install_preemption_handlers()
        try:
            summary = self.train()
            return summary
        finally:
            self._restore_preemption_handlers()
            self.ckpt.wait_for_mirrors()
            if self.tracker is not None:
                self.tracker.finish()
            self.runtime.cleanup()

    @abstractmethod
    def train(self) -> Dict[str, Any]:
        raise NotImplementedError
