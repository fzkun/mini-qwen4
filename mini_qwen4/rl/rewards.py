from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

RewardFn = Callable[[str, str, bool, Dict[str, Any]], float]


class RewardRegistry:
    """verl-style pluggable reward function registry for GRPO/CISPO."""

    _REGISTRY: Dict[str, RewardFn] = {}

    @classmethod
    def register(cls, name: str):
        def decorator(fn: RewardFn) -> RewardFn:
            cls._REGISTRY[name] = fn
            return fn

        return decorator

    @classmethod
    def get(cls, name: str) -> RewardFn:
        if name not in cls._REGISTRY:
            raise KeyError(f"Unknown reward '{name}'. Available: {sorted(cls._REGISTRY.keys())}")
        return cls._REGISTRY[name]

    @classmethod
    def available(cls) -> List[str]:
        return sorted(cls._REGISTRY.keys())


def _repetition_penalty(text: str, n: int = 4) -> float:
    chars = [c for c in text if not c.isspace()]
    if len(chars) < n * 2:
        return 0.0
    ngrams = ["".join(chars[i : i + n]) for i in range(len(chars) - n + 1)]
    unique_ratio = len(set(ngrams)) / max(len(ngrams), 1)
    return max(0.0, (0.75 - unique_ratio) * 2.5)


@RewardRegistry.register("length_integrity")
def reward_length_integrity(prompt: str, response: str, has_eos: bool, meta: Dict[str, Any]) -> float:
    length = len(response.strip())
    if 20 <= length <= 280:
        return 0.8
    if 10 <= length < 20 or 280 < length <= 450:
        return 0.3
    return -0.6


@RewardRegistry.register("eos_completion")
def reward_eos_completion(prompt: str, response: str, has_eos: bool, meta: Dict[str, Any]) -> float:
    return 0.5 if has_eos else -0.3


@RewardRegistry.register("anti_repetition")
def reward_anti_repetition(prompt: str, response: str, has_eos: bool, meta: Dict[str, Any]) -> float:
    text = response.strip()
    return -(_repetition_penalty(text, n=4) + 0.5 * _repetition_penalty(text, n=2))


@RewardRegistry.register("clean_unicode")
def reward_clean_unicode(prompt: str, response: str, has_eos: bool, meta: Dict[str, Any]) -> float:
    bad = response.count("\ufffd") + len(re.findall(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", response))
    return -min(1.0, 0.3 * bad) if bad > 0 else 0.0


@RewardRegistry.register("topic_relevance")
def reward_topic_relevance(prompt: str, response: str, has_eos: bool, meta: Dict[str, Any]) -> float:
    q_chars = set(re.findall(r"[\u4e00-\u9fff]|[a-zA-Z]{2,}", prompt.lower()))
    a_chars = set(re.findall(r"[\u4e00-\u9fff]|[a-zA-Z]{2,}", response.lower()))
    if not q_chars or not a_chars:
        return 0.0
    overlap = len(q_chars & a_chars) / max(len(q_chars), 1)
    if 0.12 <= overlap <= 0.75:
        return 0.5 * min(overlap / 0.35, 1.0)
    if overlap > 0.85:
        return -0.4
    return 0.0


@RewardRegistry.register("punctuation")
def reward_punctuation(prompt: str, response: str, has_eos: bool, meta: Dict[str, Any]) -> float:
    text = response.strip()
    return 0.25 if (text and text[-1] in "。！？.!?") else 0.0


@RewardRegistry.register("format_think_tags")
def reward_format_think_tags(prompt: str, response: str, has_eos: bool, meta: Dict[str, Any]) -> float:
    """Verifiable reasoning format reward: expects `<think>...</think>` followed by non-empty answer."""
    m = re.match(r"^\s*<think>(.+?)</think>\s*(.+)$", response, flags=re.S)
    return 0.5 if (m and len(m.group(1).strip()) >= 8 and len(m.group(2).strip()) >= 2) else -0.25


@RewardRegistry.register("exact_math_verifier")
def reward_exact_math_verifier(prompt: str, response: str, has_eos: bool, meta: Dict[str, Any]) -> float:
    """Verifiable math answer reward when `meta['ground_truth']` is provided (e.g. \\boxed{...} or numeric match)."""
    gt = str(meta.get("ground_truth", "")).strip()
    if not gt:
        return 0.0
    boxed = re.findall(r"\\boxed\{([^}]+)\}", response)
    pred = boxed[-1].strip() if boxed else ""
    if pred == gt:
        return 1.2
    # Check exact numeric or substring ground-truth match (handles Chinese factual & simple arithmetic)
    if re.fullmatch(r"-?\d+(?:\.\d+)?", gt):
        nums = re.findall(r"-?\d+(?:\.\d+)?", response)
        if nums and (nums[-1] == gt or (len(nums) <= 4 and gt in nums)):
            return 1.0
        return -0.5
    # Factual keyword / alias list separated by '|'
    alts = [a.strip().lower() for a in gt.split("|") if a.strip()]
    low = response.lower()
    if any(a in low for a in alts):
        return 1.0
    return -0.4


@dataclass
class WeightedReward:
    name: str
    fn: RewardFn
    weight: float = 1.0


class RewardPipeline:
    """Composable weighted multi-signal reward scorer with per-component diagnostics."""

    def __init__(self, specs: Optional[List[Dict[str, Any]]] = None):
        specs = specs or [
            {"name": "length_integrity", "weight": 1.0},
            {"name": "eos_completion", "weight": 1.0},
            {"name": "anti_repetition", "weight": 1.0},
            {"name": "clean_unicode", "weight": 1.0},
            {"name": "topic_relevance", "weight": 1.0},
            {"name": "punctuation", "weight": 1.0},
        ]
        self.components = [
            WeightedReward(
                name=s["name"],
                fn=RewardRegistry.get(s["name"]),
                weight=float(s.get("weight", 1.0)),
            )
            for s in specs
        ]

    def score_batch(
        self,
        prompts: List[str],
        responses: List[str],
        finished_eos: List[bool],
        metas: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        metas = metas or [{} for _ in prompts]
        totals: List[float] = []
        breakdown_sums: Dict[str, float] = {c.name: 0.0 for c in self.components}

        for p, r, eos, m in zip(prompts, responses, finished_eos, metas):
            total = 0.0
            for comp in self.components:
                val = float(comp.fn(p, r, eos, m)) * comp.weight
                breakdown_sums[comp.name] += val
                total += val
            totals.append(total)

        n = max(len(prompts), 1)
        breakdown_avg = {f"reward/{k}": v / n for k, v in breakdown_sums.items()}
        return torch.tensor(totals, dtype=torch.float32), breakdown_avg
