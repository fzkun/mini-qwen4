#!/usr/bin/env python3
"""
Mini-Qwen4-MoE Unified Industrial Training CLI

Examples:
  # 1. Inspect hardware, Qwen4-MoE kernel support, SwanLab & Drive mount
  python train.py doctor

  # 2. Run a single stage from a YAML recipe (with optional dot-path overrides)
  python train.py run --recipe recipes/pretrain_160m_l4.yaml \
      --override checkpoint.mirror_dir=/content/drive/MyDrive/mini_qwen4_160m_backup \
      --override tracking.use_swanlab=true

  # 3. Same recipe seamlessly scales to multi-GPU via torchrun (DDP or FSDP)
  torchrun --nproc_per_node=4 train.py run --recipe recipes/pretrain_160m_l4.yaml \
      --override dist.strategy=fsdp

  # 4. Run end-to-end resumable DAG pipeline (Pretrain -> SFT -> DPO -> GRPO -> VL Align -> VL SFT)
  python train.py pipeline --recipe recipes/pipeline_colab_160m_full_vl.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from mini_qwen4.config import load_experiment_config, load_pipeline_config
from mini_qwen4.engine import PipelineRunner, detect_hardware
from mini_qwen4.rl import RewardRegistry
from mini_qwen4.trainers import create_trainer


def cmd_doctor(_args: argparse.Namespace) -> int:
    import shutil
    import torch

    hw = detect_hardware("auto")
    try:
        import transformers

        tf_ver = transformers.__version__
        has_qwen4 = hasattr(transformers, "Qwen4MoeForCausalLM")
    except ImportError:
        tf_ver = "NOT_INSTALLED"
        has_qwen4 = False

    _, _, free = shutil.disk_usage(ROOT_DIR)
    report = {
        "python": sys.version.split()[0],
        "pytorch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "transformers": tf_ver,
        "qwen4_moe_native": has_qwen4,
        "hardware": {
            "gpu": hw.gpu_name,
            "tier": hw.tier,
            "compute_cap": f"sm_{hw.compute_capability[0]}{hw.compute_capability[1]}",
            "vram_gb": round(hw.vram_gb, 1),
            "bf16_native": hw.bf16_native,
            "use_kernels_auto": hw.use_kernels,
            "recommended_workers": hw.recommended_num_workers,
        },
        "disk_free_gb": round(free / (1024 ** 3), 1),
        "swanlab_netrc": os.path.exists(os.path.expanduser("~/.swanlab/.netrc")),
        "swanlab_env": bool(os.environ.get("SWANLAB_API_KEY", "").strip()),
        "google_drive_mounted": os.path.isdir("/content/drive/MyDrive"),
        "registered_rewards": RewardRegistry.available(),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    if args.pipeline:
        cfg = load_pipeline_config(args.recipe, overrides=args.override)
        print(json.dumps({"pipeline": cfg.name, "stages": [s.__dict__ for s in cfg.stages]}, indent=2, ensure_ascii=False))
    else:
        cfg = load_experiment_config(args.recipe, overrides=args.override)
        print(json.dumps(cfg.to_dict(), indent=2, ensure_ascii=False))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    cfg = load_experiment_config(args.recipe, overrides=args.override)
    trainer = create_trainer(cfg)
    summary = trainer.run()
    print(f"✅ Stage completed: {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return 0


def cmd_pipeline(args: argparse.Namespace) -> int:
    pipe_cfg = load_pipeline_config(args.recipe, overrides=args.override)
    runner = PipelineRunner(
        cfg=pipe_cfg,
        stage_executor=lambda exp_cfg: create_trainer(exp_cfg).run(),
        base_dir=ROOT_DIR,
    )
    final_state = runner.run()
    print(f"🎉 Pipeline finished: {json.dumps(final_state, indent=2, ensure_ascii=False)}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Mini-Qwen4-MoE Industrial Training CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Inspect GPU tier, Qwen4-MoE support, SwanLab & Drive status")
    p_doc.set_defaults(func=cmd_doctor)

    p_val = sub.add_parser("validate", help="Validate and print resolved YAML recipe")
    p_val.add_argument("--recipe", required=True, help="Path to YAML/JSON recipe")
    p_val.add_argument("--pipeline", action="store_true", help="Validate as a pipeline recipe")
    p_val.add_argument("--override", "-o", action="append", default=[], help="Dot-path override (key=value)")
    p_val.set_defaults(func=cmd_validate)

    p_run = sub.add_parser("run", help="Run a single training stage from a recipe")
    p_run.add_argument("--recipe", required=True, help="Path to stage YAML/JSON recipe")
    p_run.add_argument("--override", "-o", action="append", default=[], help="Dot-path override (key=value)")
    p_run.set_defaults(func=cmd_run)

    p_pipe = sub.add_parser("pipeline", help="Run a stateful, resumable multi-stage DAG pipeline")
    p_pipe.add_argument("--recipe", required=True, help="Path to pipeline YAML recipe")
    p_pipe.add_argument("--override", "-o", action="append", default=[], help="Dot-path override (key=value)")
    p_pipe.set_defaults(func=cmd_pipeline)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
