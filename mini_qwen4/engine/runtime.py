from __future__ import annotations

import functools
import os
import random
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from mini_qwen4.config.schema import DistributedConfig


@dataclass(frozen=True)
class HardwareProfile:
    device: str
    device_type: str
    gpu_name: str
    compute_capability: Tuple[int, int]
    vram_gb: float
    bf16_native: bool
    use_kernels: bool
    recommended_num_workers: int
    tier: str  # cpu | t4 | l4 | a100 | h100 | other_cuda


def detect_hardware(device_pref: str = "auto") -> HardwareProfile:
    """Detect active GPU tier and enforce Qwen4-MoE compute-capability invariants."""
    use_cuda = torch.cuda.is_available() and device_pref != "cpu"
    if not use_cuda:
        return HardwareProfile(
            device="cpu",
            device_type="cpu",
            gpu_name="CPU",
            compute_capability=(0, 0),
            vram_gb=0.0,
            bf16_native=False,
            use_kernels=False,
            recommended_num_workers=0,
            tier="cpu",
        )

    dev = "cuda:0" if device_pref == "auto" else device_pref
    idx = torch.device(dev).index or 0
    name = torch.cuda.get_device_name(idx)
    cc = torch.cuda.get_device_capability(idx)
    vram_gb = torch.cuda.get_device_properties(idx).total_memory / (1024 ** 3)
    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    # Invariant #2: gate HF `use_kernels` by compute capability sm >= 80
    use_kernels = cc[0] >= 8

    uname = name.upper()
    if "H100" in uname or "H200" in uname or "B200" in uname or cc[0] >= 9:
        tier, workers = "h100", 8
    elif "A100" in uname or vram_gb >= 35:
        tier, workers = "a100", 8
    elif "L4" in uname or vram_gb >= 20:
        tier, workers = "l4", 4
    elif "T4" in uname or cc[0] < 8:
        tier, workers = "t4", 2
    else:
        tier, workers = "other_cuda", 4

    return HardwareProfile(
        device=dev,
        device_type="cuda",
        gpu_name=name,
        compute_capability=cc,
        vram_gb=vram_gb,
        bf16_native=bf16,
        use_kernels=use_kernels,
        recommended_num_workers=workers,
        tier=tier,
    )


class DistributedRuntime:
    """
    Unified execution runtime supporting:
      - Single GPU (Colab T4 / L4 / A100 / H100) & CPU
      - Multi-GPU DDP via `torchrun`
      - Multi-GPU FSDP via PyTorch native `FullyShardedDataParallel`
    """

    def __init__(self, cfg: DistributedConfig, seed: int = 42):
        self.cfg = cfg
        self.seed = seed
        self.rank = 0
        self.local_rank = 0
        self.world_size = 1
        self.is_distributed = False
        self.strategy = "single"

        self._init_process_group()
        dev_pref = f"cuda:{self.local_rank}" if self.is_distributed else cfg.device
        self.hw = detect_hardware(dev_pref)
        self.device = self.hw.device
        self.device_type = self.hw.device_type

        if self.device_type == "cuda" and cfg.allow_tf32 and self.hw.compute_capability[0] >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.dtype_str = self._resolve_dtype(cfg.dtype)
        self.amp_dtype = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }[self.dtype_str]

        self.setup_seed(seed + self.rank)

    def _init_process_group(self) -> None:
        env_rank = int(os.environ.get("RANK", -1))
        env_world = int(os.environ.get("WORLD_SIZE", 1))
        if env_rank >= 0 and env_world > 1:
            backend = "nccl" if torch.cuda.is_available() else "gloo"
            if not dist.is_initialized():
                dist.init_process_group(backend=backend)
            self.rank = dist.get_rank()
            self.world_size = dist.get_world_size()
            self.local_rank = int(os.environ.get("LOCAL_RANK", 0))
            if torch.cuda.is_available():
                torch.cuda.set_device(self.local_rank)
            self.is_distributed = True
            self.strategy = "ddp" if self.cfg.strategy == "auto" else self.cfg.strategy
        else:
            self.strategy = "single" if self.cfg.strategy in {"auto", "single"} else self.cfg.strategy

    def _resolve_dtype(self, requested: str) -> str:
        if self.device_type != "cuda":
            return "float32"
        if requested == "auto":
            return "bfloat16" if self.hw.bf16_native else "float16"
        if requested == "bfloat16" and not self.hw.bf16_native:
            self.log(f"⚠️ {self.hw.gpu_name} 不原生支持 BF16，已自动切换为安全 FP16 (init_scale={self.cfg.fp16_init_scale})")
            return "float16"
        return requested

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    def log(self, message: str) -> None:
        if self.is_main:
            print(message, flush=True)

    def setup_seed(self, seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

    def autocast(self):
        if self.device_type == "cuda" and self.dtype_str in {"bfloat16", "float16"}:
            return torch.amp.autocast("cuda", dtype=self.amp_dtype)
        return nullcontext()

    def make_grad_scaler(self) -> torch.amp.GradScaler:
        # Invariant #3: safe FP16 GradScaler on GPUs without native BF16 (T4)
        return torch.amp.GradScaler(
            "cuda",
            enabled=(self.device_type == "cuda" and self.dtype_str == "float16"),
            init_scale=self.cfg.fp16_init_scale,
            growth_interval=self.cfg.fp16_growth_interval,
        )

    def wrap_model(self, model: torch.nn.Module, find_unused_parameters: bool = False) -> torch.nn.Module:
        model = model.to(self.device)
        if self.cfg.use_compile and self.device_type == "cuda" and self.hw.compute_capability[0] >= 8:
            model = torch.compile(model)
            self.log("⚡ torch.compile enabled")
        if not self.is_distributed:
            return model
        if self.strategy == "fsdp":
            from torch.distributed.fsdp import (
                FullyShardedDataParallel as FSDP,
                MixedPrecision,
                ShardingStrategy,
            )
            from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy

            mp = (
                MixedPrecision(param_dtype=self.amp_dtype, reduce_dtype=self.amp_dtype, buffer_dtype=torch.float32)
                if self.dtype_str in {"bfloat16", "float16"}
                else None
            )
            policy = functools.partial(size_based_auto_wrap_policy, min_num_params=1_000_000)
            self.log(f"🌐 Wrapping model with FSDP (world_size={self.world_size}, dtype={self.dtype_str})")
            return FSDP(
                model,
                auto_wrap_policy=policy,
                mixed_precision=mp,
                sharding_strategy=ShardingStrategy.FULL_SHARD,
                device_id=self.local_rank if self.device_type == "cuda" else None,
                use_orig_params=True,
            )
        self.log(f"🌐 Wrapping model with DDP (world_size={self.world_size})")
        return DistributedDataParallel(
            model,
            device_ids=[self.local_rank] if self.device_type == "cuda" else None,
            find_unused_parameters=find_unused_parameters,
        )

    def unwrap_model(self, model: torch.nn.Module) -> torch.nn.Module:
        raw = model.module if isinstance(model, DistributedDataParallel) else model
        return getattr(raw, "_orig_mod", raw)

    def clip_grad_norm(self, model: torch.nn.Module, params, max_norm: float) -> float:
        if max_norm <= 0:
            return 0.0
        if self.strategy == "fsdp" and self.is_distributed and hasattr(model, "clip_grad_norm_"):
            grad_norm = model.clip_grad_norm_(max_norm)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(params, max_norm)
        return float(grad_norm.item() if isinstance(grad_norm, torch.Tensor) else grad_norm)

    def peak_vram_gb(self) -> float:
        if self.device_type != "cuda":
            return 0.0
        return torch.cuda.max_memory_allocated(self.device) / (1024 ** 3)

    def barrier(self) -> None:
        if self.is_distributed and dist.is_initialized():
            dist.barrier()

    def cleanup(self) -> None:
        if self.is_distributed and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()

    def summary(self) -> Dict[str, Any]:
        return {
            "strategy": self.strategy,
            "world_size": self.world_size,
            "device": self.device,
            "gpu": self.hw.gpu_name,
            "tier": self.hw.tier,
            "compute_cap": f"sm_{self.hw.compute_capability[0]}{self.hw.compute_capability[1]}",
            "vram_gb": round(self.hw.vram_gb, 1),
            "dtype": self.dtype_str,
            "use_kernels": self.hw.use_kernels,
        }
