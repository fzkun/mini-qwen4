from __future__ import annotations

import os
import shutil
import subprocess
import threading
from typing import Any, Dict, List, Optional

import torch

from mini_qwen4.config.schema import CheckpointConfig
from mini_qwen4.engine.runtime import DistributedRuntime


def cast_state_dict_preserving_int_buffers(
    state_dict: Dict[str, torch.Tensor],
    save_dtype: str = "bfloat16",
) -> Dict[str, torch.Tensor]:
    """
    Qwen4-MoE Engineering Invariant #1:
    Preserve integer buffers (e.g., PLE Qwen4MoeTextNGramEmbedding int64 hash multipliers/offsets)
    when casting floating-point weights to fp16/bf16 for lightweight export.
    """
    if save_dtype == "bfloat16":
        target = torch.bfloat16
    elif save_dtype == "float16":
        target = torch.float16
    else:
        target = torch.float32
    return {
        k: (v.detach().to(device="cpu", dtype=target) if v.is_floating_point() else v.detach().cpu())
        for k, v in state_dict.items()
    }


def save_hf_causal_lm(
    model: torch.nn.Module,
    tokenizer: Any,
    save_dir: str,
    save_dtype: str = "bfloat16",
    image_processor: Any = None,
) -> None:
    os.makedirs(save_dir, exist_ok=True)
    sd = cast_state_dict_preserving_int_buffers(model.state_dict(), save_dtype=save_dtype)
    model.save_pretrained(save_dir, state_dict=sd)
    tokenizer.save_pretrained(save_dir)
    if image_processor is not None:
        image_processor.save_pretrained(save_dir)


class CheckpointManager:
    """
    Industrial checkpoint lifecycle manager tailored for Colab & multi-GPU clusters:
      - Atomic writes (.tmp -> os.replace)
      - Integer-buffer-safe half-precision HF/VL exports
      - Rolling archive cleanup (keep_last_k)
      - Automatic restore-from-mirror on Colab reconnect
      - Non-blocking async mirror to Google Drive / remote mount
    """

    def __init__(self, cfg: CheckpointConfig, runtime: DistributedRuntime):
        self.cfg = cfg
        self.runtime = runtime
        self._mirror_lock = threading.Lock()
        self._mirror_threads: List[threading.Thread] = []

    def _mirror_target(self, local_path: str) -> Optional[str]:
        if not self.cfg.mirror_dir:
            return None
        rel = os.path.normpath(local_path).lstrip("./")
        return os.path.join(self.cfg.mirror_dir, rel)

    def maybe_restore_from_mirror(self) -> bool:
        """If local resume checkpoint is absent but exists in mirror_dir (e.g. Google Drive), pull it back."""
        if not self.cfg.from_resume or not self.cfg.mirror_dir or not self.runtime.is_main:
            return False
        if os.path.exists(self.cfg.resume_path):
            return False
        remote_resume = self._mirror_target(self.cfg.resume_path)
        if not remote_resume or not os.path.exists(remote_resume):
            return False
        os.makedirs(os.path.dirname(os.path.abspath(self.cfg.resume_path)), exist_ok=True)
        self.runtime.log(f"☁️ 本地无断点，正在从镜像恢复: {remote_resume} -> {self.cfg.resume_path}")
        shutil.copy2(remote_resume, self.cfg.resume_path)

        remote_save = self._mirror_target(self.cfg.save_dir)
        if remote_save and os.path.isdir(remote_save) and not os.path.exists(self.cfg.save_dir):
            shutil.copytree(remote_save, self.cfg.save_dir, dirs_exist_ok=True)
        return True

    def load_resume(self) -> Optional[Dict[str, Any]]:
        if not self.cfg.from_resume:
            return None
        self.maybe_restore_from_mirror()
        self.runtime.barrier()
        if not os.path.exists(self.cfg.resume_path):
            self.runtime.log(f"ℹ️ 未找到断点文件 {self.cfg.resume_path}，将从头开始训练。")
            return None
        ckp = torch.load(self.cfg.resume_path, map_location="cpu", weights_only=False)
        saved_ws = int(ckp.get("world_size", 1))
        curr_ws = self.runtime.world_size
        if saved_ws != curr_ws and "step" in ckp:
            ckp["step"] = int(ckp["step"]) * saved_ws // max(curr_ws, 1)
        return ckp

    def save_resume(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scaler: Optional[torch.amp.GradScaler],
        epoch: int,
        step: int,
        swanlab_id: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
        trainable_only: bool = False,
    ) -> None:
        if not self.runtime.is_main:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.cfg.resume_path)), exist_ok=True)
        raw = self.runtime.unwrap_model(model)
        if trainable_only:
            trainable_names = {n for n, p in raw.named_parameters() if p.requires_grad}
            model_sd = {
                k: v.detach().cpu()
                for k, v in raw.state_dict().items()
                if k in trainable_names or not v.is_floating_point()
            }
        else:
            model_sd = {k: v.detach().cpu() for k, v in raw.state_dict().items()}

        payload: Dict[str, Any] = {
            "model": model_sd,
            "trainable_only": trainable_only,
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "epoch": epoch,
            "step": step,
            "world_size": self.runtime.world_size,
            "swanlab_id": swanlab_id,
            "extra": extra or {},
        }
        tmp_path = self.cfg.resume_path + ".tmp"
        torch.save(payload, tmp_path)
        os.replace(tmp_path, self.cfg.resume_path)

    def save_hf_export(
        self,
        model: torch.nn.Module,
        tokenizer: Any,
        save_dtype: str,
        step: Optional[int] = None,
        image_processor: Any = None,
    ) -> None:
        if not self.runtime.is_main:
            return
        raw = self.runtime.unwrap_model(model)
        save_hf_causal_lm(
            raw,
            tokenizer,
            self.cfg.save_dir,
            save_dtype=save_dtype,
            image_processor=image_processor,
        )
        self._archive_and_prune(step)

    def save_vl_export(
        self,
        model: torch.nn.Module,
        save_dtype: str,
        step: Optional[int] = None,
    ) -> None:
        if not self.runtime.is_main:
            return
        raw = self.runtime.unwrap_model(model)
        raw.save_pretrained(self.cfg.save_dir, save_dtype=save_dtype)
        self._archive_and_prune(step)

    def _archive_and_prune(self, step: Optional[int]) -> None:
        if step is None or self.cfg.keep_last_k <= 1:
            return
        # Optional step snapshot metadata in checkpoints/step_history.txt for auditability
        hist_dir = os.path.join(os.path.dirname(os.path.abspath(self.cfg.resume_path)), "snapshots")
        os.makedirs(hist_dir, exist_ok=True)
        snap = os.path.join(hist_dir, f"step_{step:08d}")
        if not os.path.exists(snap):
            shutil.copytree(self.cfg.save_dir, snap, dirs_exist_ok=True)
        snaps = sorted(
            os.path.join(hist_dir, d)
            for d in os.listdir(hist_dir)
            if d.startswith("step_") and os.path.isdir(os.path.join(hist_dir, d))
        )
        while len(snaps) > self.cfg.keep_last_k:
            oldest = snaps.pop(0)
            shutil.rmtree(oldest, ignore_errors=True)

    def _sync_path(self, src: str, dst: str) -> None:
        if not os.path.exists(src):
            return
        if os.path.isdir(src):
            os.makedirs(dst, exist_ok=True)
            if shutil.which("rsync"):
                subprocess.run(["rsync", "-a", f"{src.rstrip('/')}/", f"{dst.rstrip('/')}/"], check=False)
            else:
                shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
            tmp = dst + ".tmp"
            shutil.copy2(src, tmp)
            os.replace(tmp, dst)

    def mirror_now(self, extra_paths: Optional[List[str]] = None) -> None:
        if not self.cfg.mirror_dir or not self.runtime.is_main:
            return
        paths = [self.cfg.save_dir, self.cfg.resume_path]
        if extra_paths:
            paths.extend(extra_paths)

        def _worker():
            with self._mirror_lock:
                for p in paths:
                    dst = self._mirror_target(p)
                    if dst:
                        try:
                            self._sync_path(p, dst)
                        except Exception as exc:
                            self.runtime.log(f"⚠️ 镜像备份 {p} 失败: {exc}")

        if self.cfg.async_mirror:
            t = threading.Thread(target=_worker, daemon=True)
            t.start()
            self._mirror_threads.append(t)
        else:
            _worker()

    def wait_for_mirrors(self) -> None:
        for t in self._mirror_threads:
            if t.is_alive():
                t.join(timeout=300)
        self._mirror_threads.clear()
