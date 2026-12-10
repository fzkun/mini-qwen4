import json
import os
import random
from typing import List

import numpy as np
import torch
from datasets import Features, Value, load_dataset
from torch.utils.data import Dataset

os.environ["TOKENIZERS_PARALLELISM"] = "false"

SYSTEM_PROMPTS = [
    "你是一个知识丰富的AI，尽力为用户提供准确的信息。",
    "你是 Mini-Qwen4，一个小巧但高效的开源语言模型。",
    "你是一个专业的AI助手，请提供有价值的回答。",
    "You are a helpful AI assistant.",
    "You are Mini-Qwen4, a lightweight MoE language model.",
]


def _read_first_n_jsonl(path: str, max_samples: int) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if len(rows) >= max_samples:
                break
    return rows


def pre_processing_chat(conversations: List[dict], add_system_ratio: float = 0.2) -> List[dict]:
    if any(conv.get("tools") for conv in conversations):
        return conversations
    if conversations and conversations[0].get("role") != "system":
        if random.random() < add_system_ratio:
            return [{"role": "system", "content": random.choice(SYSTEM_PROMPTS)}] + conversations
    return conversations


def post_processing_chat(prompt_content: str, empty_think_ratio: float = 0.2) -> str:
    if "<think>\n\n</think>\n\n" in prompt_content:
        if random.random() > empty_think_ratio:
            prompt_content = prompt_content.replace("<think>\n\n</think>\n\n", "")
    return prompt_content


class MiniMindPretrainDataset(Dataset):
    """兼容 MiniMind pretrain_t2t(_mini).jsonl 格式: {"text": "..."}"""

    def __init__(
        self,
        data_path: str,
        tokenizer,
        max_length: int = 512,
        max_samples: int = 0,
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        if max_samples > 0:
            self.samples = _read_first_n_jsonl(data_path, max_samples)
        else:
            self.samples = load_dataset("json", data_files=data_path, split="train")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        tokens = self.tokenizer(
            str(sample["text"]),
            add_special_tokens=False,
            max_length=self.max_length - 2,
            truncation=True,
        ).input_ids
        tokens = [self.tokenizer.bos_token_id] + tokens + [self.tokenizer.eos_token_id]
        pad_len = self.max_length - len(tokens)
        input_ids = tokens + [self.tokenizer.pad_token_id] * pad_len
        attention_mask = [1] * len(tokens) + [0] * pad_len

        input_ids_t = torch.tensor(input_ids, dtype=torch.long)
        attention_mask_t = torch.tensor(attention_mask, dtype=torch.long)
        labels_t = input_ids_t.clone()
        labels_t[attention_mask_t == 0] = -100
        return input_ids_t, attention_mask_t, labels_t


class PackedPretrainDataset(Dataset):
    """Sequence Packing 预训练数据集：将多条文档拼接成零 padding 固定长度块，消除短文本算力浪费。"""

    def __init__(
        self,
        data_path: str,
        tokenizer,
        max_length: int = 256,
        max_samples: int = 0,
        cache_dir: str = None,
    ):
        super().__init__()
        self.max_length = max_length
        base_name = os.path.splitext(os.path.basename(data_path))[0]
        tag = f"{base_name}_n{max_samples}_v{len(tokenizer)}.uint16.bin"
        cache_root = cache_dir or os.path.dirname(os.path.abspath(data_path))
        os.makedirs(cache_root, exist_ok=True)
        bin_path = os.path.join(cache_root, f".packed_{tag}")

        if not os.path.exists(bin_path):
            bos = tokenizer.bos_token_id
            eos = tokenizer.eos_token_id
            tmp_path = bin_path + ".tmp"
            total_tokens = 0
            batch_texts = []
            BATCH_TOK = 4096

            with open(data_path, "r", encoding="utf-8") as fin, open(tmp_path, "wb") as fout:
                def flush_batch():
                    nonlocal total_tokens
                    if not batch_texts:
                        return
                    enc = tokenizer(batch_texts, add_special_tokens=False).input_ids
                    buf = []
                    for ids in enc:
                        if ids:
                            buf.append(bos)
                            buf.extend(ids)
                            buf.append(eos)
                    if buf:
                        arr = np.asarray(buf, dtype=np.uint16)
                        fout.write(arr.tobytes())
                        total_tokens += len(arr)
                    batch_texts.clear()

                for idx, line in enumerate(fin, 1):
                    if max_samples > 0 and idx > max_samples:
                        break
                    line = line.strip()
                    if not line:
                        continue
                    batch_texts.append(str(json.loads(line)["text"]))
                    if len(batch_texts) >= BATCH_TOK:
                        flush_batch()
                    if idx % 500000 == 0:
                        print(
                            f"   [Pack] processed {idx:,} docs -> {total_tokens / 1e6:.1f}M tokens...",
                            flush=True,
                        )
                flush_batch()
            os.replace(tmp_path, bin_path)

        self.tokens = np.memmap(bin_path, dtype=np.uint16, mode="r")
        self.num_blocks = len(self.tokens) // self.max_length

    def __len__(self) -> int:
        return self.num_blocks

    def __getitem__(self, index: int):
        start = index * self.max_length
        chunk = np.array(self.tokens[start : start + self.max_length], dtype=np.int64)
        input_ids = torch.from_numpy(chunk)
        attention_mask = torch.ones(self.max_length, dtype=torch.long)
        labels = input_ids.clone()
        return input_ids, attention_mask, labels


class MiniMindSFTDataset(Dataset):
    """兼容 MiniMind sft_t2t(_mini).jsonl 格式（多轮对话 / <think> / Tool Call）"""

    def __init__(
        self,
        jsonl_path: str,
        tokenizer,
        max_length: int = 768,
        max_samples: int = 0,
        dynamic_pad: bool = False,
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.dynamic_pad = dynamic_pad
        if max_samples > 0:
            self.samples = _read_first_n_jsonl(jsonl_path, max_samples)
        else:
            features = Features(
                {
                    "conversations": [
                        {
                            "role": Value("string"),
                            "content": Value("string"),
                            "reasoning_content": Value("string"),
                            "tools": Value("string"),
                            "tool_calls": Value("string"),
                        }
                    ]
                }
            )
            self.samples = load_dataset("json", data_files=jsonl_path, split="train", features=features)

        self.bos_id = tokenizer(f"{tokenizer.bos_token}assistant\n", add_special_tokens=False).input_ids
        self.eos_id = tokenizer(f"{tokenizer.eos_token}\n", add_special_tokens=False).input_ids

    def __len__(self) -> int:
        return len(self.samples)

    def _create_chat_prompt(self, conversations: List[dict]) -> str:
        messages = []
        tools = None
        for message in conversations:
            msg = dict(message)
            if msg.get("role") == "system" and msg.get("tools"):
                tools = json.loads(msg["tools"]) if isinstance(msg["tools"], str) else msg["tools"]
            if msg.get("tool_calls") and isinstance(msg["tool_calls"], str):
                msg["tool_calls"] = json.loads(msg["tool_calls"])
            messages.append(msg)
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            tools=tools,
        )

    def _generate_labels(self, input_ids: List[int]) -> List[int]:
        labels = [-100] * len(input_ids)
        i = 0
        bos_len = len(self.bos_id)
        eos_len = len(self.eos_id)
        n = len(input_ids)
        while i < n:
            if input_ids[i : i + bos_len] == self.bos_id:
                start = i + bos_len
                end = start
                while end < n:
                    if input_ids[end : end + eos_len] == self.eos_id:
                        break
                    end += 1
                for j in range(start, min(end + eos_len, n)):
                    labels[j] = input_ids[j]
                i = end + eos_len if end < n else n
            else:
                i += 1
        return labels

    def __getitem__(self, index: int):
        sample = self.samples[index]
        conversations = pre_processing_chat(sample["conversations"])
        prompt = self._create_chat_prompt(conversations)
        prompt = post_processing_chat(prompt)

        tokens = self.tokenizer(prompt).input_ids[: self.max_length]
        if self.dynamic_pad:
            labels = self._generate_labels(tokens)
            return tokens, labels

        pad_len = self.max_length - len(tokens)
        input_ids = tokens + [self.tokenizer.pad_token_id] * pad_len
        attention_mask = [1] * len(tokens) + [0] * pad_len
        labels = self._generate_labels(input_ids)

        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(attention_mask, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
        )


def make_dynamic_sft_collate(pad_token_id: int, pad_to_multiple_of: int = 8):
    """按 batch 内最长序列动态 padding（对齐到 8 的倍数以利用 Tensor Core）。"""

    def collate_fn(batch):
        max_len = max(len(x[0]) for x in batch)
        if pad_to_multiple_of > 1:
            max_len = ((max_len + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of
        bs = len(batch)
        input_ids = torch.full((bs, max_len), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bs, max_len), dtype=torch.long)
        labels = torch.full((bs, max_len), -100, dtype=torch.long)
        for i, (toks, labs) in enumerate(batch):
            L = len(toks)
            input_ids[i, :L] = torch.tensor(toks, dtype=torch.long)
            attention_mask[i, :L] = 1
            labels[i, :L] = torch.tensor(labs, dtype=torch.long)
        return input_ids, attention_mask, labels

    return collate_fn


class MiniMindDPODataset(Dataset):
    """兼容 MiniMind dpo.jsonl 格式: {"chosen": [...], "rejected": [...]}"""

    def __init__(self, file_path: str, tokenizer, max_length: int = 512, max_samples: int = 0):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        self.bos_id = tokenizer(f"{tokenizer.bos_token}assistant\n", add_special_tokens=False).input_ids
        self.eos_id = tokenizer(f"{tokenizer.eos_token}\n", add_special_tokens=False).input_ids
        if max_samples > 0:
            self.samples = _read_first_n_jsonl(file_path, max_samples)
        else:
            self.samples = load_dataset("json", data_files=file_path, split="train")

    def __len__(self) -> int:
        return len(self.samples)

    def _assistant_mask(self, input_ids: List[int]) -> List[int]:
        mask = [0] * len(input_ids)
        i, n = 0, len(input_ids)
        bl, el = len(self.bos_id), len(self.eos_id)
        while i < n:
            if input_ids[i : i + bl] == self.bos_id:
                start = i + bl
                end = start
                while end < n and input_ids[end : end + el] != self.eos_id:
                    end += 1
                for j in range(start, min(end + el, n)):
                    mask[j] = 1
                i = end + el if end < n else n
            else:
                i += 1
        return mask

    def _encode_side(self, conv: List[dict]):
        prompt = self.tokenizer.apply_chat_template(conv, tokenize=False, add_generation_prompt=False)
        prompt = post_processing_chat(prompt)
        ids = self.tokenizer(prompt, truncation=True, max_length=self.max_length).input_ids
        if len(ids) < 2:
            ids = [self.tokenizer.bos_token_id, self.tokenizer.eos_token_id]
        mask = self._assistant_mask(ids)
        return ids, mask

    def __getitem__(self, index: int):
        sample = self.samples[index]
        c_ids, c_mask = self._encode_side(sample["chosen"])
        r_ids, r_mask = self._encode_side(sample["rejected"])
        return c_ids, c_mask, r_ids, r_mask


def make_dpo_collate(pad_token_id: int, pad_to_multiple_of: int = 8):
    def collate_fn(batch):
        max_len = max(max(len(x[0]), len(x[2])) for x in batch)
        if pad_to_multiple_of > 1:
            max_len = ((max_len + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of
        bs = len(batch)
        def pack(side_idx):
            ids_t = torch.full((bs, max_len), pad_token_id, dtype=torch.long)
            attn_t = torch.zeros((bs, max_len), dtype=torch.long)
            mask_t = torch.zeros((bs, max_len), dtype=torch.float32)
            for i, item in enumerate(batch):
                ids, m = item[side_idx], item[side_idx + 1]
                L = len(ids)
                ids_t[i, :L] = torch.tensor(ids, dtype=torch.long)
                attn_t[i, :L] = 1
                mask_t[i, :L] = torch.tensor(m, dtype=torch.float32)
            return ids_t, attn_t, mask_t

        c_ids, c_attn, c_mask = pack(0)
        r_ids, r_attn, r_mask = pack(2)
        return {
            "chosen_ids": c_ids, "chosen_attn": c_attn, "chosen_mask": c_mask,
            "rejected_ids": r_ids, "rejected_attn": r_attn, "rejected_mask": r_mask,
        }
    return collate_fn


class MiniMindRLAIFDataset(Dataset):
    """兼容 MiniMind rlaif.jsonl 格式（用于 GRPO / CISPO 在线强化学习）"""

    def __init__(self, file_path: str, tokenizer, max_samples: int = 0, open_thinking: bool = False):
        super().__init__()
        self.tokenizer = tokenizer
        self.open_thinking = open_thinking
        if max_samples > 0:
            self.samples = _read_first_n_jsonl(file_path, max_samples)
        else:
            self.samples = load_dataset("json", data_files=file_path, split="train")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        convs = sample["conversations"]
        # 去掉末尾空 assistant，保留提问上下文
        prompt_msgs = [m for m in convs if not (m.get("role") == "assistant" and not str(m.get("content", "")).strip())]
        if prompt_msgs and prompt_msgs[-1].get("role") == "assistant":
            prompt_msgs = prompt_msgs[:-1]
        user_text = prompt_msgs[-1].get("content", "") if prompt_msgs else ""
        prompt = self.tokenizer.apply_chat_template(
            prompt_msgs,
            tokenize=False,
            add_generation_prompt=True,
            open_thinking=self.open_thinking,
        )
        gt = str(sample.get("ground_truth", sample.get("answer", "")) or "").strip()
        return {"prompt": prompt, "user_text": user_text, "ground_truth": gt}
