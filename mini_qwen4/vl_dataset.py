import io
import json
import os
import random
from typing import List, Optional

import torch
from datasets import load_dataset
from PIL import Image
from torch.utils.data import Dataset, IterableDataset

os.environ["TOKENIZERS_PARALLELISM"] = "false"


def format_vl_conversations(conversations: List[dict], num_image_tokens: int = 49) -> List[dict]:
    """将 MiniMind-V 数据中的 <image> 占位符替换为 <|vision_start|><|image_pad|>×N<|vision_end|>。"""
    img_placeholder = "<|vision_start|>" + ("<|image_pad|>" * num_image_tokens) + "<|vision_end|>"
    formatted = []
    replaced = False
    for msg in conversations:
        m = dict(msg)
        content = str(m.get("content", ""))
        if "<image>" in content:
            if not replaced:
                content = content.replace("<image>", img_placeholder, 1)
                replaced = True
            content = content.replace("<image>", "")
        m["content"] = content
        formatted.append(m)
    if not replaced and formatted and formatted[0].get("role") == "user":
        formatted[0]["content"] = img_placeholder + "\n" + formatted[0]["content"]
    return formatted


def build_assistant_labels(input_ids: List[int], bos_id: List[int], eos_id: List[int]) -> List[int]:
    labels = [-100] * len(input_ids)
    i, n = 0, len(input_ids)
    bl, el = len(bos_id), len(eos_id)
    while i < n:
        if input_ids[i : i + bl] == bos_id:
            start = i + bl
            end = start
            while end < n and input_ids[end : end + el] != eos_id:
                end += 1
            for j in range(start, min(end + el, n)):
                labels[j] = input_ids[j]
            i = end + el if end < n else n
        else:
            i += 1
    return labels


class StreamingMiniMindVLDataset(IterableDataset):
    """
    直接流式读取 Hugging Face `jingyaogong/minimind-v_dataset` (`pretrain_i2t.parquet` / `sft_i2t.parquet`)，
    无需预先下载 9 GB 全量 parquet；并支持在 Stage 2 按比例混入纯文本 SFT 数据防语言遗忘！
    """

    def __init__(
        self,
        parquet_file: str,
        tokenizer,
        image_processor,
        max_length: int = 320,
        num_image_tokens: int = 49,
        max_samples: int = 10000,
        text_sft_path: Optional[str] = None,
        text_mix_ratio: float = 0.0,
        seed: int = 42,
        skip_samples: int = 0,
    ):
        super().__init__()
        self.parquet_file = parquet_file
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.max_length = max_length
        self.num_image_tokens = num_image_tokens
        self.max_samples = max_samples
        self.text_mix_ratio = text_mix_ratio
        self.seed = seed
        self.skip_samples = max(0, int(skip_samples))

        self.bos_id = tokenizer(f"{tokenizer.bos_token}assistant\n", add_special_tokens=False).input_ids
        self.eos_id = tokenizer(f"{tokenizer.eos_token}\n", add_special_tokens=False).input_ids

        # 可选加载一批纯文本 SFT 样本用于 Stage 2 混合防遗忘
        self.text_samples = []
        if text_sft_path and text_mix_ratio > 0 and os.path.exists(text_sft_path):
            with open(text_sft_path, "r", encoding="utf-8") as f:
                for idx, line in enumerate(f):
                    if idx >= max(2000, int(max_samples * text_mix_ratio * 2)):
                        break
                    line = line.strip()
                    if line:
                        self.text_samples.append(json.loads(line)["conversations"])

    def _encode_chat(self, conversations: List[dict]):
        prompt = self.tokenizer.apply_chat_template(
            conversations, tokenize=False, add_generation_prompt=False
        )
        if "<think>\n\n</think>\n\n" in prompt:
            prompt = prompt.replace("<think>\n\n</think>\n\n", "")
        tokens = self.tokenizer(prompt).input_ids[: self.max_length]
        labels = build_assistant_labels(tokens, self.bos_id, self.eos_id)
        return tokens, labels

    def __iter__(self):
        rng = random.Random(self.seed)
        stream = load_dataset(
            "jingyaogong/minimind-v_dataset",
            data_files=self.parquet_file,
            split="train",
            streaming=True,
        )
        dummy_pv = torch.zeros((3, 224, 224), dtype=torch.float32)
        seen = 0
        yielded = 0

        for row in stream:
            if seen >= self.max_samples:
                break

            # 按比例穿插纯文本 SFT 样本，保护原有中文对话能力
            if self.text_samples and rng.random() < self.text_mix_ratio:
                t_convs = rng.choice(self.text_samples)
                if seen < self.skip_samples:
                    seen += 1
                    continue
                toks, labs = self._encode_chat(t_convs)
                if any(l != -100 for l in labs):
                    yield toks, labs, dummy_pv, False
                    seen += 1
                    yielded += 1
                    if seen >= self.max_samples:
                        break

            if seen < self.skip_samples:
                seen += 1
                continue

            try:
                raw_convs = row["conversations"]
                convs = json.loads(raw_convs) if isinstance(raw_convs, str) else raw_convs
                convs = format_vl_conversations(convs, self.num_image_tokens)
                img = Image.open(io.BytesIO(row["image_bytes"])).convert("RGB")
                pv = self.image_processor(images=img, return_tensors="pt")["pixel_values"].squeeze(0)
                toks, labs = self._encode_chat(convs)
                if not any(l != -100 for l in labs):
                    continue
                yield toks, labs, pv, True
                seen += 1
                yielded += 1
            except Exception:
                continue


def make_vl_collate(pad_token_id: int, pad_to_multiple_of: int = 8):
    def collate_fn(batch):
        max_len = max(len(x[0]) for x in batch)
        if pad_to_multiple_of > 1:
            max_len = ((max_len + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of
        bs = len(batch)
        input_ids = torch.full((bs, max_len), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bs, max_len), dtype=torch.long)
        labels = torch.full((bs, max_len), -100, dtype=torch.long)
        pixel_values = torch.stack([x[2] for x in batch], dim=0)
        has_image = torch.tensor([x[3] for x in batch], dtype=torch.bool)
        for i, (toks, labs, _, _) in enumerate(batch):
            L = len(toks)
            input_ids[i, :L] = torch.tensor(toks, dtype=torch.long)
            attention_mask[i, :L] = 1
            labels[i, :L] = torch.tensor(labs, dtype=torch.long)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "pixel_values": pixel_values,
            "has_image": has_image,
        }
    return collate_fn
