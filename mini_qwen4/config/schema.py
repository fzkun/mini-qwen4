from __future__ import annotations

import copy
import json
import os
from dataclasses import MISSING, asdict, dataclass, field, fields, is_dataclass
from typing import Any, Dict, List, Optional, Tuple, Type, TypeVar

try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover
    yaml = None

T = TypeVar("T")


@dataclass
class ModelConfig:
    config_path: str = "configs/mini_qwen4_moe_160m.json"
    tokenizer_dir: str = "tokenizer"
    from_pretrained: str = ""
    use_kernels: Optional[bool] = None  # None => auto-gate by compute capability (sm >= 80)
    gradient_checkpointing: bool = False


@dataclass
class DataConfig:
    data_path: str = "dataset/pretrain_t2t_mini.jsonl"
    max_samples: int = 0
    max_seq_len: int = 512
    pack: bool = True
    dynamic_pad: bool = True
    num_workers: Optional[int] = None  # None => auto-select from GPU tier
    val_split_samples: int = 0  # Optional held-out validation samples from tail
    open_thinking: bool = False


@dataclass
class OptimConfig:
    learning_rate: float = 5e-4
    min_lr_ratio: float = 0.1
    warmup_ratio: float = 0.03
    weight_decay: float = 0.01
    betas: Tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    fused_adamw: bool = True


@dataclass
class DistributedConfig:
    strategy: str = "auto"  # auto | single | ddp | fsdp
    dtype: str = "auto"  # auto | bfloat16 | float16 | float32
    device: str = "auto"  # auto | cuda:0 | cpu
    allow_tf32: bool = True
    use_compile: bool = False
    fp16_init_scale: float = 1024.0  # Safe default for Gated DeltaNet on T4 (sm_75)
    fp16_growth_interval: int = 2000


@dataclass
class TrainConfig:
    epochs: int = 1
    batch_size: int = 16
    accumulation_steps: int = 8
    log_interval: int = 50
    eval_interval: int = 0
    seed: int = 42
    max_steps: int = 0  # 0 => run full epochs; >0 => cap steps (great for Colab time-slicing)


@dataclass
class CheckpointConfig:
    save_dir: str = "out/pretrain_160m"
    resume_path: str = "checkpoints/pretrain_160m_resume.pth"
    from_resume: bool = False
    save_interval: int = 500
    keep_last_k: int = 2
    mirror_dir: str = ""  # Optional Google Drive / remote mount path (e.g. /content/drive/MyDrive/...)
    async_mirror: bool = True
    save_on_preempt: bool = True  # Catch SIGINT/SIGTERM (Colab/Spot preemption) and save immediately


@dataclass
class TrackingConfig:
    use_swanlab: bool = False
    swanlab_project: str = "Mini-Qwen4"
    experiment_name: str = ""
    metrics_jsonl: str = ""  # Defaults to <save_dir>/metrics.jsonl


@dataclass
class RLConfig:
    # DPO & GRPO/CISPO parameters
    beta: float = 0.15
    loss_type: str = "cispo"  # grpo | cispo
    epsilon: float = 0.2
    num_generations: int = 4
    ppo_epochs: int = 1
    max_prompt_len: int = 192
    max_gen_len: int = 96
    temperature: float = 0.9
    top_p: float = 0.95
    offload_ref_to_cpu: bool = False  # Save VRAM on T4/L4 when running 160M DPO/GRPO
    rewards: List[Dict[str, Any]] = field(
        default_factory=lambda: [
            {"name": "length_integrity", "weight": 1.0},
            {"name": "eos_completion", "weight": 1.0},
            {"name": "anti_repetition", "weight": 1.0},
            {"name": "clean_unicode", "weight": 1.0},
            {"name": "topic_relevance", "weight": 1.0},
            {"name": "punctuation", "weight": 1.0},
        ]
    )


@dataclass
class VLConfig:
    vl_stage: str = "align"  # legacy: align | sft ; native_vl: vision_distill | midtrain | unified_sft
    vision_model_id: str = "google/siglip-base-patch16-224"
    from_llm: str = "out/sft_160m"
    from_vl: str = "out/vl_160m_align"
    parquet_file: str = "pretrain_i2t.parquet"
    text_sft_path: str = "dataset/sft_t2t_mini.jsonl"
    text_pretrain_path: str = ""
    text_mix_ratio: float = 0.2
    llm_lr: float = 1.5e-5
    vision_lr: float = 5e-5
    merge_size: int = 2
    min_pixels: int = 128 * 128
    max_pixels: int = 256 * 256
    freeze_vision: bool = True
    freeze_vision_encoder: bool = False  # Freeze ViT blocks/patch/pos while keeping visual.merger trainable
    unfreeze_vision_last_n: int = 0  # Optional partial ViT unfreezing in Stage 2
    image_mean: Optional[List[float]] = None  # Optional override (e.g. [0.5, 0.5, 0.5] for Qwen3.5 ViT)
    image_std: Optional[List[float]] = None


@dataclass
class ExperimentConfig:
    stage: str = "pretrain"  # pretrain | sft | dpo | grpo | vl | native_vl
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    dist: DistributedConfig = field(default_factory=DistributedConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    rl: RLConfig = field(default_factory=RLConfig)
    vl: VLConfig = field(default_factory=VLConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def validate(self) -> None:
        valid_stages = {"pretrain", "sft", "dpo", "grpo", "vl", "native_vl", "agentic_rl"}
        if self.stage not in valid_stages:
            raise ValueError(f"Unsupported stage '{self.stage}', expected one of {sorted(valid_stages)}")
        if self.train.batch_size <= 0 or self.train.accumulation_steps <= 0:
            raise ValueError("train.batch_size and train.accumulation_steps must be positive integers")
        if self.optim.learning_rate <= 0:
            raise ValueError("optim.learning_rate must be positive")
        if self.dist.strategy not in {"auto", "single", "ddp", "fsdp"}:
            raise ValueError(f"Unsupported dist.strategy '{self.dist.strategy}'")
        if self.dist.dtype not in {"auto", "bfloat16", "float16", "float32"}:
            raise ValueError(f"Unsupported dist.dtype '{self.dist.dtype}'")
        if self.stage == "vl" and self.vl.vl_stage not in {"align", "sft"}:
            raise ValueError(f"Unsupported vl.vl_stage '{self.vl.vl_stage}'")
        if self.stage == "native_vl" and self.vl.vl_stage not in {
            "vision_distill",
            "vision_align",
            "merger_align",
            "midtrain",
            "unified_sft",
        }:
            raise ValueError(f"Unsupported native_vl vl.vl_stage '{self.vl.vl_stage}'")
        if self.stage in {"grpo", "agentic_rl"} and self.rl.loss_type not in {"grpo", "cispo"}:
            raise ValueError(f"Unsupported rl.loss_type '{self.rl.loss_type}'")


@dataclass
class PipelineStageSpec:
    name: str
    recipe: str
    overrides: List[str] = field(default_factory=list)
    enabled: bool = True
    eval_command: str = ""  # Optional post-stage shell/python eval command


@dataclass
class PipelineConfig:
    name: str = "mini-qwen4-pipeline"
    mirror_dir: str = ""  # Shared Google Drive / remote directory for state + all stages
    state_file: str = "checkpoints/pipeline_state.json"
    auto_resume: bool = True
    stages: List[PipelineStageSpec] = field(default_factory=list)


def _read_mapping_file(path: str) -> Dict[str, Any]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        raw_text = f.read()
    ext = os.path.splitext(path)[1].lower()
    if ext == ".json":
        data = json.loads(raw_text)
    else:
        if yaml is None:
            raise ImportError("PyYAML is required to load .yaml recipes: pip install pyyaml")
        data = yaml.safe_load(raw_text)
    if not isinstance(data, dict):
        raise ValueError(f"Config file {path} must deserialize to a mapping, got {type(data).__name__}")
    return data


def _coerce_value(raw: str) -> Any:
    text = raw.strip()
    lower = text.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    if lower in {"none", "null"}:
        return None
    if (text.startswith("[") and text.endswith("]")) or (text.startswith("{") and text.endswith("}")):
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        pass
    if (text.startswith('"') and text.endswith('"')) or (text.startswith("'") and text.endswith("'")):
        return text[1:-1]
    return text


def _deep_merge(base: Dict[str, Any], patch: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _from_dict(cls: Type[T], data: Dict[str, Any]) -> T:
    if not is_dataclass(cls):
        return data  # type: ignore[return-value]
    valid_fields = {f.name: f for f in fields(cls)}
    unknown = sorted(set(data.keys()) - set(valid_fields.keys()))
    if unknown:
        raise ValueError(f"Unknown config fields for {cls.__name__}: {unknown}")
    kwargs: Dict[str, Any] = {}
    for name, fobj in valid_fields.items():
        if name not in data:
            continue
        val = data[name]
        default_val = None
        if fobj.default_factory is not MISSING:
            default_val = fobj.default_factory()
        elif fobj.default is not MISSING:
            default_val = fobj.default
        if default_val is not None and is_dataclass(default_val) and isinstance(val, dict):
            kwargs[name] = _from_dict(type(default_val), val)
        elif name == "betas" and isinstance(val, list):
            kwargs[name] = (float(val[0]), float(val[1]))
        else:
            kwargs[name] = val
    return cls(**kwargs)


def apply_overrides(raw: Dict[str, Any], overrides: Optional[List[str]]) -> Dict[str, Any]:
    """Apply OmegaConf/Hydra-style dot-path CLI overrides (e.g. `train.batch_size=8`)."""
    if not overrides:
        return raw
    out = copy.deepcopy(raw)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid override '{item}', expected key=value format")
        key_path, raw_val = item.split("=", 1)
        keys = [k.strip() for k in key_path.split(".") if k.strip()]
        if not keys:
            raise ValueError(f"Empty key in override '{item}'")
        cur = out
        for k in keys[:-1]:
            if k not in cur or not isinstance(cur[k], dict):
                cur[k] = {}
            cur = cur[k]
        cur[keys[-1]] = _coerce_value(raw_val)
    return out


def load_experiment_config(
    path: str,
    overrides: Optional[List[str]] = None,
) -> ExperimentConfig:
    raw = _read_mapping_file(path)
    # Optional recipe inheritance via `extends: base_recipe.yaml`
    if "extends" in raw:
        parent_rel = raw.pop("extends")
        parent_path = os.path.join(os.path.dirname(os.path.abspath(path)), parent_rel)
        parent_raw = _read_mapping_file(parent_path)
        raw = _deep_merge(parent_raw, raw)
    raw = apply_overrides(raw, overrides)
    cfg = _from_dict(ExperimentConfig, raw)
    cfg.validate()
    return cfg


def load_pipeline_config(
    path: str,
    overrides: Optional[List[str]] = None,
) -> PipelineConfig:
    raw = _read_mapping_file(path)
    raw = apply_overrides(raw, overrides)
    stages_raw = raw.pop("stages", [])
    cfg = _from_dict(PipelineConfig, raw)
    cfg.stages = [_from_dict(PipelineStageSpec, s) for s in stages_raw]
    return cfg
