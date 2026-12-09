from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from typing import Any, Callable, Dict, Optional

from mini_qwen4.config.schema import (
    ExperimentConfig,
    PipelineConfig,
    load_experiment_config,
)


class PipelineRunner:
    """
    Stateful DAG pipeline orchestrator designed for preemptible Colab & cluster runs:
      - Tracks per-stage status (`pending` / `running` / `completed` / `failed`) in `pipeline_state.json`
      - Mirrors `pipeline_state.json` to `mirror_dir` (e.g. Google Drive)
      - On restart after disconnect: automatically skips `completed` stages and sets `from_resume=true`
        for any `running`/`failed` stage!
    """

    def __init__(
        self,
        cfg: PipelineConfig,
        stage_executor: Callable[[ExperimentConfig], Dict[str, Any]],
        base_dir: str = ".",
    ):
        self.cfg = cfg
        self.stage_executor = stage_executor
        self.base_dir = os.path.abspath(base_dir)
        self.state_path = self._resolve_path(cfg.state_file)
        self.state: Dict[str, Any] = self._load_state()

    def _resolve_path(self, p: str) -> str:
        return p if os.path.isabs(p) else os.path.join(self.base_dir, p)

    def _mirror_state_path(self) -> Optional[str]:
        if not self.cfg.mirror_dir:
            return None
        return os.path.join(self.cfg.mirror_dir, os.path.basename(self.state_path))

    def _load_state(self) -> Dict[str, Any]:
        mirror_p = self._mirror_state_path()
        if not os.path.exists(self.state_path) and mirror_p and os.path.exists(mirror_p):
            os.makedirs(os.path.dirname(os.path.abspath(self.state_path)), exist_ok=True)
            shutil.copy2(mirror_p, self.state_path)
        if os.path.exists(self.state_path):
            with open(self.state_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {"pipeline": self.cfg.name, "stages": {}}

    def _save_state(self) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(self.state_path)), exist_ok=True)
        tmp = self.state_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.state, f, indent=2, ensure_ascii=False)
        os.replace(tmp, self.state_path)
        mirror_p = self._mirror_state_path()
        if mirror_p:
            os.makedirs(os.path.dirname(os.path.abspath(mirror_p)), exist_ok=True)
            mtmp = mirror_p + ".tmp"
            shutil.copy2(self.state_path, mtmp)
            os.replace(mtmp, mirror_p)

    def run(self) -> Dict[str, Any]:
        for spec in self.cfg.stages:
            if not spec.enabled:
                continue
            prev = self.state["stages"].get(spec.name, {})
            if prev.get("status") == "completed":
                print(f"⏭️  [Pipeline] 跳过已完成阶段: {spec.name}", flush=True)
                continue

            overrides = list(spec.overrides)
            if self.cfg.mirror_dir:
                overrides.append(f"checkpoint.mirror_dir={self.cfg.mirror_dir}")
            if self.cfg.auto_resume and prev.get("status") in {"running", "failed"}:
                overrides.append("checkpoint.from_resume=true")

            recipe_path = self._resolve_path(spec.recipe)
            exp_cfg = load_experiment_config(recipe_path, overrides=overrides)

            print(f"\n{'=' * 64}\n🚀 [Pipeline] 启动阶段: {spec.name} ({exp_cfg.stage})\n{'=' * 64}", flush=True)
            self.state["stages"][spec.name] = {
                "status": "running",
                "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "recipe": spec.recipe,
            }
            self._save_state()

            try:
                summary = self.stage_executor(exp_cfg) or {}
                if spec.eval_command:
                    print(f"🔍 [Pipeline] 执行阶段评测: {spec.eval_command}", flush=True)
                    subprocess.run(spec.eval_command, shell=True, check=True, cwd=self.base_dir)
                self.state["stages"][spec.name].update(
                    {
                        "status": "completed",
                        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "summary": summary,
                    }
                )
                self._save_state()
                print(f"✅ [Pipeline] 阶段完成: {spec.name}", flush=True)
            except Exception as exc:
                self.state["stages"][spec.name].update(
                    {
                        "status": "failed",
                        "failed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "error": repr(exc),
                    }
                )
                self._save_state()
                raise

        return self.state
