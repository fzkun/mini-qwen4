from __future__ import annotations

from mini_qwen4.config.schema import ExperimentConfig
from mini_qwen4.trainers.agentic_rl import AgenticRLTrainer
from mini_qwen4.trainers.base import BaseTrainer
from mini_qwen4.trainers.dpo import DPOTrainer
from mini_qwen4.trainers.grpo import GRPOTrainer
from mini_qwen4.trainers.native_vl import NativeVLTrainer
from mini_qwen4.trainers.pretrain import PretrainTrainer
from mini_qwen4.trainers.sft import SFTTrainer
from mini_qwen4.trainers.vl import VLTrainer

_TRAINERS = {
    "pretrain": PretrainTrainer,
    "sft": SFTTrainer,
    "dpo": DPOTrainer,
    "grpo": GRPOTrainer,
    "vl": VLTrainer,
    "native_vl": NativeVLTrainer,
    "agentic_rl": AgenticRLTrainer,
}


def create_trainer(cfg: ExperimentConfig) -> BaseTrainer:
    if cfg.stage not in _TRAINERS:
        raise ValueError(f"Unsupported stage '{cfg.stage}'. Available: {sorted(_TRAINERS.keys())}")
    return _TRAINERS[cfg.stage](cfg)


__all__ = [
    "AgenticRLTrainer",
    "BaseTrainer",
    "DPOTrainer",
    "GRPOTrainer",
    "NativeVLTrainer",
    "PretrainTrainer",
    "SFTTrainer",
    "VLTrainer",
    "create_trainer",
]
