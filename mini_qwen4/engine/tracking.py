from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, Optional

from mini_qwen4.config.schema import TrackingConfig
from mini_qwen4.engine.runtime import DistributedRuntime


class MetricsTracker:
    """
    Unified observability backend:
      - Structured console logs (rank-0 only)
      - Append-only local JSONL metrics (<save_dir>/metrics.jsonl)
      - Optional SwanLab live dashboard with automatic run-ID resume
    """

    def __init__(
        self,
        cfg: TrackingConfig,
        runtime: DistributedRuntime,
        default_metrics_dir: str,
        run_config: Dict[str, Any],
        default_experiment_name: str,
        resume_swanlab_id: Optional[str] = None,
    ):
        self.cfg = cfg
        self.runtime = runtime
        self.swanlab_run = None
        self.metrics_path = cfg.metrics_jsonl or os.path.join(default_metrics_dir, "metrics.jsonl")

        if self.runtime.is_main:
            os.makedirs(os.path.dirname(os.path.abspath(self.metrics_path)), exist_ok=True)
            if cfg.use_swanlab:
                self._init_swanlab(
                    run_config=run_config,
                    experiment_name=cfg.experiment_name or default_experiment_name,
                    resume_id=resume_swanlab_id,
                )

    def _init_swanlab(
        self,
        run_config: Dict[str, Any],
        experiment_name: str,
        resume_id: Optional[str],
    ) -> None:
        import swanlab

        try:
            self.swanlab_run = swanlab.init(
                project=self.cfg.swanlab_project,
                experiment_name=experiment_name,
                config=run_config,
                id=resume_id,
                resume="must" if resume_id else None,
            )
        except Exception as exc:
            # Graceful fallback if previous SwanLab run cannot be resumed strictly
            self.runtime.log(f"⚠️ SwanLab resume(id={resume_id}) 失败 ({exc})，已自动开启新 Run 继续上报。")
            self.swanlab_run = swanlab.init(
                project=self.cfg.swanlab_project,
                experiment_name=f"{experiment_name}-resumed",
                config=run_config,
            )

    @property
    def swanlab_id(self) -> Optional[str]:
        return getattr(self.swanlab_run, "id", None) if self.swanlab_run is not None else None

    def log_metrics(self, step: int, metrics: Dict[str, float], console_line: Optional[str] = None) -> None:
        if not self.runtime.is_main:
            return
        if console_line:
            self.runtime.log(console_line)
        record = {"ts": round(time.time(), 3), "step": step, **metrics}
        with open(self.metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        if self.swanlab_run is not None:
            self.swanlab_run.log(metrics)

    def finish(self) -> None:
        if self.runtime.is_main and self.swanlab_run is not None:
            self.swanlab_run.finish()
            self.swanlab_run = None
