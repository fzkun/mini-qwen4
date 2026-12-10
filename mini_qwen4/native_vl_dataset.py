from __future__ import annotations

import io
import json
import os
import random
from typing import Any, Dict, List, Optional

import torch
from datasets import load_dataset
from PIL import Image
from torch.utils.data import IterableDataset

from mini_qwen4.dataset import post_processing_chat


def _decode_pil_image(raw_img: Any) -> Optional[Image.Image]:
    try:
        if isinstance(raw_img, Image.Image):
            return raw_img.convert("RGB")
        if isinstance(raw_img, dict) and raw_img.get("bytes") is not None:
            return Image.open(io.BytesIO(raw_img["bytes"])).convert("RGB")
        if isinstance(raw_img, (bytes, bytearray)):
            return Image.open(io.BytesIO(raw_img)).convert("RGB")
        if isinstance(raw_img, str) and os.path.exists(raw_img):
            return Image.open(raw_img).convert("RGB")
    except Exception:
        return None
    return None


def format_native_vl_conversations(
    conversations: List[dict],
    num_image_tokens: int,
    vision_start: str = "<|vision_start|>",
    vision_end: str = "<|vision_end|>",
    image_pad: str = "<|image_pad|>",
) -> List[dict]:
    """Replace `<image>` placeholder with official Qwen4 `<|vision_start|><|image_pad|>*N<|vision_end|>`."""
    image_block = f"{vision_start}{image_pad * num_image_tokens}{vision_end}"
    formatted = []
    replaced_any = False
    for msg in conversations:
        role = msg.get("role", "user")
        content = str(msg.get("content", ""))
        if "<image>" in content:
            content = content.replace("<image>", image_block, 1).replace("<image>", "")
            replaced_any = True
        formatted.append({"role": role, "content": content})
    if not replaced_any and formatted:
        formatted[0]["content"] = image_block + "\n" + formatted[0]["content"]
    return formatted


class VisionDistillDataset(IterableDataset):
    """
    Streams real images from MiniMind-V parquet (`pretrain_i2t.parquet`) and prepares paired
    inputs for distilling the native `Qwen4MoeVisionModel` student from a frozen SigLIP teacher.
    """

    def __init__(
        self,
        parquet_file: str,
        qwen_image_processor,
        teacher_image_processor,
        max_samples: int = 150000,
        image_size: int = 224,
        skip_samples: int = 0,
    ):
        super().__init__()
        self.parquet_file = parquet_file
        self.qwen_proc = qwen_image_processor
        self.teacher_proc = teacher_image_processor
        self.max_samples = max_samples
        self.image_size = image_size
        self.skip_samples = max(0, int(skip_samples))

    def __iter__(self):
        if os.path.isfile(self.parquet_file):
            stream = load_dataset("parquet", data_files=self.parquet_file, split="train", streaming=True)
        else:
            stream = load_dataset(
                "jingyaogong/minimind-v_dataset",
                data_files=self.parquet_file,
                split="train",
                streaming=True,
            )

        yielded = 0
        skipped = 0
        for row in stream:
            if yielded + skipped >= self.max_samples:
                break
            if skipped < self.skip_samples:
                skipped += 1
                continue

            raw_img = row.get("image_bytes") if row.get("image_bytes") is not None else row.get("image")
            img = _decode_pil_image(raw_img)
            if img is None:
                continue
            img_sq = img.resize((self.image_size, self.image_size), Image.BICUBIC)
            q_in = self.qwen_proc(images=[img_sq], return_tensors="pt")
            t_in = self.teacher_proc(images=img_sq, return_tensors="pt")
            yield {
                "qwen_pixel_values": q_in["pixel_values"],  # [196, 1536]
                "qwen_grid_thw": q_in["image_grid_thw"],    # [1, 3]
                "teacher_pixel_values": t_in["pixel_values"][0],  # [3, 224, 224]
            }
            yielded += 1


def make_vision_distill_collate():
    def collate_fn(batch: List[Dict[str, torch.Tensor]]):
        return {
            "qwen_pixel_values": torch.cat([b["qwen_pixel_values"] for b in batch], dim=0),
            "qwen_grid_thw": torch.cat([b["qwen_grid_thw"] for b in batch], dim=0),
            "teacher_pixel_values": torch.stack([b["teacher_pixel_values"] for b in batch], dim=0),
        }

    return collate_fn


class UnifiedMultimodalDataset(IterableDataset):
    """
    Official Qwen4-style unified multimodal streaming dataset for:
      - `midtrain`: mixes image-text pairs (parquet) + pure-text pretraining documents (jsonl)
      - `unified_sft`: mixes visual QA dialogues (parquet) + clean pure-text SFT dialogues (jsonl)
    Every yielded sample is natively compatible with `Qwen4MoeForConditionalGeneration`.
    """

    def __init__(
        self,
        mode: str,
        parquet_file: str,
        tokenizer,
        image_processor,
        image_token_id: int,
        max_length: int = 768,
        max_samples: int = 200000,
        text_path: Optional[str] = None,
        text_mix_ratio: float = 0.5,
        seed: int = 42,
        skip_samples: int = 0,
    ):
        super().__init__()
        assert mode in {"midtrain", "unified_sft"}
        self.mode = mode
        self.parquet_file = parquet_file
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.image_token_id = int(image_token_id)
        self.max_length = max_length
        self.max_samples = max_samples
        self.text_path = text_path
        self.text_mix_ratio = float(text_mix_ratio) if (text_path and os.path.exists(text_path)) else 0.0
        self.seed = seed
        self.skip_samples = max(0, int(skip_samples))

        self.bos_id = tokenizer(f"{tokenizer.bos_token}assistant\n", add_special_tokens=False).input_ids
        self.eos_id = tokenizer(f"{tokenizer.eos_token}\n", add_special_tokens=False).input_ids

    def _assistant_labels(self, input_ids: List[int]) -> List[int]:
        labels = [-100] * len(input_ids)
        i, n = 0, len(input_ids)
        bl, el = len(self.bos_id), len(self.eos_id)
        while i < n:
            if input_ids[i : i + bl] == self.bos_id:
                start = i + bl
                end = start
                while end < n and input_ids[end : end + el] != self.eos_id:
                    end += 1
                for j in range(start, min(end + el, n)):
                    labels[j] = input_ids[j]
                i = end + el if end < n else n
            else:
                i += 1
        return labels

    def _iter_text_file(self):
        if not self.text_path or not os.path.exists(self.text_path):
            return
        while True:
            with open(self.text_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        yield json.loads(line)
                    except Exception:
                        continue

    def _encode_text_record(self, rec: dict) -> Optional[Dict[str, Any]]:
        if self.mode == "midtrain" and "text" in rec and "conversations" not in rec:
            text = str(rec["text"]).strip()
            if len(text) < 20:
                return None
            ids = self.tokenizer(text, add_special_tokens=False).input_ids
            ids = ids[: self.max_length - 1] + [self.tokenizer.eos_token_id]
            if len(ids) < 8:
                return None
            labels = list(ids)
            return {"input_ids": ids, "labels": labels, "pixel_values": None, "image_grid_thw": None}

        convs = rec.get("conversations")
        if not convs:
            return None
        messages = []
        tools = None
        for m in convs:
            msg = dict(m)
            if msg.get("role") == "system" and msg.get("tools"):
                tools = json.loads(msg["tools"]) if isinstance(msg["tools"], str) else msg["tools"]
            if msg.get("tool_calls") and isinstance(msg["tool_calls"], str):
                msg["tool_calls"] = json.loads(msg["tool_calls"])
            messages.append(msg)
        prompt = self.tokenizer.apply_chat_template(
            messages, tools=tools, tokenize=False, add_generation_prompt=False, open_thinking=False
        )
        prompt = post_processing_chat(prompt)
        ids = self.tokenizer(prompt, add_special_tokens=False).input_ids[: self.max_length]
        if len(ids) < 6:
            return None
        labels = self._assistant_labels(ids)
        if not any(x != -100 for x in labels):
            return None
        return {"input_ids": ids, "labels": labels, "pixel_values": None, "image_grid_thw": None}

    def _encode_vl_record(self, row: dict) -> Optional[Dict[str, Any]]:
        raw_img = row.get("image_bytes") if row.get("image_bytes") is not None else row.get("image")
        img = _decode_pil_image(raw_img)
        convs = row.get("conversations")
        if isinstance(convs, str):
            try:
                convs = json.loads(convs)
            except Exception:
                return None
        if img is None or not convs:
            return None
        try:
            vis = self.image_processor(images=[img], return_tensors="pt")
        except Exception:
            return None
        pv = vis["pixel_values"]          # [N_patches, C*t*p*p]
        thw = vis["image_grid_thw"]       # [1, 3]
        merge = getattr(self.image_processor, "merge_size", 2)
        n_img_tok = int(thw[0, 0] * (thw[0, 1] // merge) * (thw[0, 2] // merge))
        if n_img_tok <= 0 or n_img_tok >= self.max_length - 16:
            return None

        fmt_convs = format_native_vl_conversations(convs, num_image_tokens=n_img_tok)
        prompt = self.tokenizer.apply_chat_template(
            fmt_convs, tokenize=False, add_generation_prompt=False, open_thinking=False
        )
        prompt = post_processing_chat(prompt)
        ids = self.tokenizer(prompt, add_special_tokens=False).input_ids[: self.max_length]
        # Crucial invariant: image token count in input_ids MUST exactly equal vision merger output count!
        if sum(1 for t in ids if t == self.image_token_id) != n_img_tok:
            return None
        labels = self._assistant_labels(ids)
        if not any(x != -100 for x in labels):
            return None
        return {
            "input_ids": ids,
            "labels": labels,
            "pixel_values": pv,
            "image_grid_thw": thw,
        }

    def __iter__(self):
        rng = random.Random(self.seed)
        if os.path.isfile(self.parquet_file):
            vl_stream = load_dataset("parquet", data_files=self.parquet_file, split="train", streaming=True)
        else:
            vl_stream = load_dataset(
                "jingyaogong/minimind-v_dataset",
                data_files=self.parquet_file,
                split="train",
                streaming=True,
            )
        vl_iter = iter(vl_stream)
        text_iter = iter(self._iter_text_file()) if self.text_mix_ratio > 0 else None

        yielded = 0
        skipped = 0
        vl_exhausted = False

        while yielded + skipped < self.max_samples:
            use_text = (text_iter is not None) and (vl_exhausted or rng.random() < self.text_mix_ratio)

            if skipped < self.skip_samples:
                # Advance underlying iterators deterministically without expensive image encoding
                try:
                    if use_text:
                        next(text_iter)
                    else:
                        next(vl_iter)
                except StopIteration:
                    if not use_text:
                        vl_exhausted = True
                        if text_iter is None:
                            break
                    else:
                        break
                skipped += 1
                continue

            item = None
            if use_text:
                try:
                    rec = next(text_iter)
                    item = self._encode_text_record(rec)
                except StopIteration:
                    text_iter = None
            else:
                try:
                    row = next(vl_iter)
                    item = self._encode_vl_record(row)
                except StopIteration:
                    vl_exhausted = True
                    if text_iter is None:
                        break
                    continue

            if item is not None:
                yield item
                yielded += 1


def make_unified_vl_collate(pad_token_id: int, image_token_id: int, pad_to_multiple_of: int = 8):
    """
    Collate mixed batches of image+text and pure-text samples for `Qwen4MoeForConditionalGeneration`.
    Returns `pixel_values=None, image_grid_thw=None` when all samples in the batch are pure text.
    """

    def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        max_len = max(len(b["input_ids"]) for b in batch)
        if pad_to_multiple_of > 1:
            max_len = ((max_len + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of
        bs = len(batch)
        input_ids = torch.full((bs, max_len), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bs, max_len), dtype=torch.long)
        labels = torch.full((bs, max_len), -100, dtype=torch.long)
        mm_token_type_ids = torch.zeros((bs, max_len), dtype=torch.int32)

        pvs = []
        thws = []
        for i, b in enumerate(batch):
            ids = b["input_ids"]
            labs = b["labels"]
            L = len(ids)
            ids_t = torch.tensor(ids, dtype=torch.long)
            input_ids[i, :L] = ids_t
            attention_mask[i, :L] = 1
            labels[i, :L] = torch.tensor(labs, dtype=torch.long)
            if b["pixel_values"] is not None:
                mm_token_type_ids[i, :L] = (ids_t == image_token_id).to(torch.int32)
                pvs.append(b["pixel_values"])
                thws.append(b["image_grid_thw"])

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "mm_token_type_ids": mm_token_type_ids,
            "pixel_values": torch.cat(pvs, dim=0) if pvs else None,
            "image_grid_thw": torch.cat(thws, dim=0) if thws else None,
        }

    return collate_fn
