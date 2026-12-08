import math
import os
import random
from typing import Optional

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import Sampler


def is_main_process() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


def Logger(content: str) -> None:
    if is_main_process():
        print(content, flush=True)


def init_distributed_mode() -> int:
    if int(os.environ.get("RANK", -1)) == -1:
        return 0
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank


def setup_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_dtype(dtype: str, device: str) -> str:
    if dtype == "float32" or not torch.cuda.is_available() or torch.device(device).type != "cuda":
        return "float32"
    if dtype == "bfloat16":
        if torch.cuda.is_bf16_supported(including_emulation=False):
            return "bfloat16"
        Logger(f"{torch.cuda.get_device_name(device)} 不原生支持 bfloat16，已自动回退为 float16（安全 GradScaler）")
        return "float16"
    return dtype


def get_lr(current_step: int, total_steps: int, lr: float, warmup_ratio: float = 0.03) -> float:
    warmup = max(1, int(warmup_ratio * total_steps)) if warmup_ratio > 0 else 0
    if warmup > 0 and current_step <= warmup:
        return lr * current_step / warmup
    progress = (current_step - warmup) / max(1, total_steps - warmup)
    progress = min(max(progress, 0.0), 1.0)
    return lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * progress)))


class SkipBatchSampler(Sampler):
    def __init__(self, sampler, batch_size: int, skip_batches: int = 0):
        self.sampler = sampler
        self.batch_size = batch_size
        self.skip_batches = skip_batches

    def __iter__(self):
        batch = []
        skipped = 0
        for idx in self.sampler:
            batch.append(idx)
            if len(batch) == self.batch_size:
                if skipped < self.skip_batches:
                    skipped += 1
                    batch = []
                    continue
                yield batch
                batch = []
        if len(batch) > 0 and skipped >= self.skip_batches:
            yield batch

    def __len__(self) -> int:
        total_batches = (len(self.sampler) + self.batch_size - 1) // self.batch_size
        return max(0, total_batches - self.skip_batches)


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    raw = model.module if isinstance(model, DistributedDataParallel) else model
    return getattr(raw, "_orig_mod", raw)


def save_resume_checkpoint(
    resume_path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[torch.amp.GradScaler],
    epoch: int,
    step: int,
    swanlab_id: Optional[str] = None,
) -> None:
    os.makedirs(os.path.dirname(resume_path), exist_ok=True)
    raw_model = unwrap_model(model)
    payload = {
        "model": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "epoch": epoch,
        "step": step,
        "world_size": dist.get_world_size() if dist.is_initialized() else 1,
        "swanlab_id": swanlab_id,
    }
    tmp_path = resume_path + ".tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, resume_path)


def load_resume_checkpoint(resume_path: str) -> Optional[dict]:
    if not os.path.exists(resume_path):
        return None
    ckp = torch.load(resume_path, map_location="cpu", weights_only=False)
    saved_ws = ckp.get("world_size", 1)
    curr_ws = dist.get_world_size() if dist.is_initialized() else 1
    if saved_ws != curr_ws:
        ckp["step"] = ckp.get("step", 0) * saved_ws // curr_ws
    return ckp
