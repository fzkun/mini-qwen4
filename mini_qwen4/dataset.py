import json
import os
import random
from typing import List, Optional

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


class MiniMindSFTDataset(Dataset):
    """兼容 MiniMind sft_t2t(_mini).jsonl 格式（多轮对话 / <think> / Tool Call）"""

    def __init__(
        self,
        jsonl_path: str,
        tokenizer,
        max_length: int = 768,
        max_samples: int = 0,
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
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
                for j in range(start, min(end + eos_len, self.max_length)):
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
        pad_len = self.max_length - len(tokens)
        input_ids = tokens + [self.tokenizer.pad_token_id] * pad_len
        attention_mask = [1] * len(tokens) + [0] * pad_len
        labels = self._generate_labels(input_ids)

        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(attention_mask, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
        )
