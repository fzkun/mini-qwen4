import json
import os
from typing import Optional

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file
from transformers import AutoImageProcessor, AutoModelForCausalLM, AutoTokenizer, SiglipVisionModel


class VisionProjector(nn.Module):
    """2x2 PixelShuffle 空间压缩 (196->49 tokens) + 2层 GELU MLP 投影到 Mini-Qwen4 隐藏维。"""

    def __init__(self, vision_hidden_size: int = 768, llm_hidden_size: int = 512, merge_size: int = 2):
        super().__init__()
        self.merge_size = merge_size
        in_dim = vision_hidden_size * (merge_size * merge_size)
        mid_dim = max(llm_hidden_size * 2, 1024)
        self.norm = nn.LayerNorm(in_dim)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, mid_dim, bias=True),
            nn.GELU(),
            nn.Linear(mid_dim, llm_hidden_size, bias=True),
        )

    def forward(self, vision_tokens: torch.Tensor) -> torch.Tensor:
        # vision_tokens: [B, H*W, C], e.g. [B, 196, 768] for 224x224 patch16
        B, N, C = vision_tokens.shape
        g = int(N ** 0.5)
        m = self.merge_size
        assert g * g == N and g % m == 0, f"Vision grid {N} not divisible by merge_size={m}"
        x = vision_tokens.view(B, g // m, m, g // m, m, C)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, (g // m) * (g // m), m * m * C)
        return self.mlp(self.norm(x))


class MiniQwen4VLModel(nn.Module):
    """
    路线 A 多模态 Mini-Qwen4-VL-MoE：
    - 冻结开源预训练 SigLIP-ViT (`google/siglip-base-patch16-224`, 92.9M)
    - 2x2 PixelShuffle + 2 层 MLP Projector (3.68M, 将 196 patches 压缩为 49 个视觉 token)
    - Mini-Qwen4-MoE-80M (79.7M / A35.7M) 语言基座（完整保留 PLE/Engram 隔离保护）
    """

    def __init__(
        self,
        llm_model,
        tokenizer,
        vision_model_id: str = "google/siglip-base-patch16-224",
        merge_size: int = 2,
        vision_dtype: torch.dtype = torch.float16,
    ):
        super().__init__()
        self.llm = llm_model
        self.tokenizer = tokenizer
        self.vision_model_id = vision_model_id
        self.merge_size = merge_size

        self.vision_encoder = SiglipVisionModel.from_pretrained(vision_model_id, dtype=vision_dtype)
        self.vision_encoder.eval()
        for p in self.vision_encoder.parameters():
            p.requires_grad = False

        grid = self.vision_encoder.config.image_size // self.vision_encoder.config.patch_size
        self.num_image_tokens = (grid // merge_size) ** 2  # 49 for 224/16/2
        self.vision_projector = VisionProjector(
            vision_hidden_size=self.vision_encoder.config.hidden_size,
            llm_hidden_size=self.llm.config.hidden_size,
            merge_size=merge_size,
        )

        self.vision_start_id = tokenizer.convert_tokens_to_ids("<|vision_start|>")
        self.vision_end_id = tokenizer.convert_tokens_to_ids("<|vision_end|>")
        self.image_pad_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
        self.eos_token_id = tokenizer.eos_token_id

    def encode_images(self, pixel_values: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            vis_dtype = next(self.vision_encoder.parameters()).dtype
            vis_out = self.vision_encoder(pixel_values=pixel_values.to(dtype=vis_dtype))
            feats = vis_out.last_hidden_state  # [N_img, 196, 768]
        proj_dtype = next(self.vision_projector.parameters()).dtype
        return self.vision_projector(feats.to(dtype=proj_dtype))  # [N_img, 49, 512]

    def _merge_vision_embeddings(
        self,
        input_ids: torch.Tensor,
        pixel_values: Optional[torch.Tensor] = None,
        has_image: Optional[torch.Tensor] = None,
    ):
        embed_layer = self.llm.get_input_embeddings()
        inputs_embeds = embed_layer(input_ids)

        # PLE/Engram 隔离：将 <|image_pad|> 位置替换为 eos_token_id，避免无意义 N-gram 查表
        ple_input_ids = torch.where(
            input_ids == self.image_pad_id,
            torch.full_like(input_ids, self.eos_token_id),
            input_ids,
        )

        if pixel_values is not None and pixel_values.shape[0] > 0:
            # 支持纯文本与图文混合 batch（has_image 标明哪些样本带图）
            if has_image is not None:
                img_indices = has_image.nonzero(as_tuple=False).squeeze(-1)
                if img_indices.numel() > 0:
                    img_embeds = self.encode_images(pixel_values[img_indices]).to(inputs_embeds.dtype)
                    inputs_embeds = inputs_embeds.clone()
                    for k, b_idx in enumerate(img_indices.tolist()):
                        pos = (input_ids[b_idx] == self.image_pad_id).nonzero(as_tuple=False).squeeze(-1)
                        n_fill = min(pos.numel(), img_embeds.shape[1])
                        if n_fill > 0:
                            inputs_embeds[b_idx, pos[:n_fill]] = img_embeds[k, :n_fill]
            else:
                img_embeds = self.encode_images(pixel_values).to(inputs_embeds.dtype)
                inputs_embeds = inputs_embeds.clone()
                for b_idx in range(min(input_ids.shape[0], img_embeds.shape[0])):
                    pos = (input_ids[b_idx] == self.image_pad_id).nonzero(as_tuple=False).squeeze(-1)
                    n_fill = min(pos.numel(), img_embeds.shape[1])
                    if n_fill > 0:
                        inputs_embeds[b_idx, pos[:n_fill]] = img_embeds[b_idx, :n_fill]

        return inputs_embeds, ple_input_ids

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        has_image: Optional[torch.Tensor] = None,
    ):
        inputs_embeds, ple_input_ids = self._merge_vision_embeddings(input_ids, pixel_values, has_image)
        return self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
            ple_input_ids=ple_input_ids,
            use_cache=False,
        )

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: Optional[torch.Tensor] = None,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repetition_penalty: float = 1.15,
    ) -> torch.Tensor:
        inputs_embeds, ple_input_ids = self._merge_vision_embeddings(input_ids, pixel_values)
        prev_rl = getattr(self.llm.config, "output_router_logits", False)
        self.llm.config.output_router_logits = False
        try:
            # Prefill with merged vision+text embeddings and clean PLE isolation
            out = self.llm(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                ple_input_ids=ple_input_ids,
                use_cache=True,
            )
            cache = out.past_key_values
            logits = out.logits[:, -1, :].float()
            generated = []
            cur_attn = attention_mask

            for _ in range(max_new_tokens):
                # Apply repetition penalty on generated tokens
                if repetition_penalty != 1.0 and generated:
                    prev_ids = torch.cat(generated, dim=1)
                    for b in range(logits.shape[0]):
                        uniq = prev_ids[b].unique()
                        vals = logits[b, uniq]
                        logits[b, uniq] = torch.where(vals < 0, vals * repetition_penalty, vals / repetition_penalty)

                if temperature > 0:
                    probs = torch.softmax(logits / temperature, dim=-1)
                    sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                    cum_probs = torch.cumsum(sorted_probs, dim=-1)
                    remove = cum_probs > top_p
                    remove[..., 1:] = remove[..., :-1].clone()
                    remove[..., 0] = False
                    sorted_probs[remove] = 0.0
                    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                    next_pos = torch.multinomial(sorted_probs, num_samples=1)
                    next_token = sorted_idx.gather(-1, next_pos)
                else:
                    next_token = logits.argmax(dim=-1, keepdim=True)

                generated.append(next_token)
                if (next_token == self.eos_token_id).all():
                    break

                cur_attn = torch.cat(
                    [cur_attn, torch.ones((cur_attn.shape[0], 1), dtype=cur_attn.dtype, device=cur_attn.device)], dim=1
                )
                out = self.llm(
                    input_ids=next_token,
                    attention_mask=cur_attn,
                    past_key_values=cache,
                    use_cache=True,
                )
                cache = out.past_key_values
                logits = out.logits[:, -1, :].float()

            return torch.cat(generated, dim=1) if generated else input_ids.new_empty((input_ids.shape[0], 0))
        finally:
            self.llm.config.output_router_logits = prev_rl

    def save_pretrained(self, save_dir: str, save_dtype: str = "float16"):
        os.makedirs(save_dir, exist_ok=True)
        llm_dir = os.path.join(save_dir, "llm")
        os.makedirs(llm_dir, exist_ok=True)
        target_dtype = torch.bfloat16 if save_dtype == "bfloat16" else torch.float16

        # 保留 PLE 整型 buffer，仅对浮点权重转半精度
        llm_sd = {
            k: (v.detach().to(device="cpu", dtype=target_dtype) if v.is_floating_point() else v.detach().cpu())
            for k, v in self.llm.state_dict().items()
        }
        self.llm.save_pretrained(llm_dir, state_dict=llm_sd)
        self.tokenizer.save_pretrained(llm_dir)
        self.tokenizer.save_pretrained(save_dir)

        proj_sd = {k: v.detach().to(device="cpu", dtype=target_dtype) for k, v in self.vision_projector.state_dict().items()}
        save_file(proj_sd, os.path.join(save_dir, "vision_projector.safetensors"))

        vl_cfg = {
            "architecture": "MiniQwen4VLModel",
            "vision_model_id": self.vision_model_id,
            "merge_size": self.merge_size,
            "num_image_tokens": self.num_image_tokens,
            "vision_start_id": self.vision_start_id,
            "vision_end_id": self.vision_end_id,
            "image_pad_id": self.image_pad_id,
            "llm_subdir": "llm",
        }
        with open(os.path.join(save_dir, "vl_config.json"), "w", encoding="utf-8") as f:
            json.dump(vl_cfg, f, indent=2, ensure_ascii=False)

    @classmethod
    def from_pretrained(
        cls,
        load_dir: str,
        device: str = "cuda:0",
        llm_dtype: torch.dtype = torch.float32,
        vision_dtype: torch.dtype = torch.float16,
    ):
        with open(os.path.join(load_dir, "vl_config.json"), "r", encoding="utf-8") as f:
            vl_cfg = json.load(f)
        llm_dir = os.path.join(load_dir, vl_cfg.get("llm_subdir", "llm"))
        tokenizer = AutoTokenizer.from_pretrained(llm_dir)
        use_kernels = bool(torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8)
        llm = AutoModelForCausalLM.from_pretrained(llm_dir, dtype=llm_dtype, use_kernels=use_kernels)
        model = cls(
            llm_model=llm,
            tokenizer=tokenizer,
            vision_model_id=vl_cfg["vision_model_id"],
            merge_size=vl_cfg.get("merge_size", 2),
            vision_dtype=vision_dtype,
        )
        proj_sd = load_file(os.path.join(load_dir, "vision_projector.safetensors"))
        model.vision_projector.load_state_dict({k: v.to(dtype=llm_dtype) for k, v in proj_sd.items()}, strict=True)
        return model.to(device), tokenizer, AutoImageProcessor.from_pretrained(vl_cfg["vision_model_id"])
