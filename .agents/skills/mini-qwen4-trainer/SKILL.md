---
name: mini-qwen4-trainer
description: >-
  End-to-end runbook for configuring, training, resuming, evaluating, and
  tuning Mini-Qwen4-MoE (shrunken Qwen/Qwen4-35B-A3B architecture) on MiniMind
  datasets with SwanLab tracking across Colab T4, L4, A100, and H100 GPUs.
  Use this skill when setting up Mini-Qwen4-MoE training, diagnosing Qwen4-MoE
  CUDA/precision issues, choosing GPU-specific hyperparameters, or running
  Pretrain, SFT, and inference verification.
---

# Mini-Qwen4-MoE Training Runbook

This skill guides the complete workflow for training **Mini-Qwen4-MoE** (`Qwen4MoeForCausalLM`: 3:1 Gated DeltaNet + Qwen Sparse Attention + GatedResidual + Per-Layer N-gram Embedding + Routed/Shared Experts MoE) on **MiniMind** datasets (`jingyaogong/minimind_dataset`).

## Prerequisites & Hard Guardrails

Always enforce these four Qwen4-MoE engineering invariants when editing or running code:

1. **Preserve integer buffers when saving half-precision weights**: `Qwen4MoeTextNGramEmbedding` (PLE) stores `int64` hash multipliers/offsets as buffers. Only cast `v.is_floating_point()` tensors to `fp16`/`bf16`; casting integer buffers causes `vectorized_gather_kernel index out of bounds` on reload.
2. **Gate HF `use_kernels` by compute capability (`sm >= 80`)**: On T4 (`sm_75`), `AutoModelForCausalLM.from_pretrained(..., use_kernels=True)` downloads and stalls compiling Triton `kernels-community/fla`. Pass `use_kernels=False` when `torch.cuda.get_device_capability(0)[0] < 8`, and `use_kernels=True` on L4 / A100 / H100.
3. **Keep FP32 master weights & safe FP16 `GradScaler` on T4**: When loading checkpoints for training (`train_sft.py` / continued pretrain), pass `dtype=torch.float32`. On GPUs without native BF16, use `GradScaler("cuda", init_scale=1024.0, growth_interval=2000)` because default `init_scale=65536` overflows Gated DeltaNet (`dt_bias` / `A_log`) on step 0.
4. **Do not double-count MoE `aux_loss`**: With `output_router_logits=True`, `Qwen4MoeForCausalLM` already folds `router_aux_loss_coef * aux_loss` into `out.loss`. Optimize `out.loss` directly; read `out.aux_loss` for logging only.

## Workflow Steps

### 1. Inspect Hardware & Runtime Environment

Run the environment diagnostic script first to determine the GPU tier, compute capability, `transformers >= 5.27.0` availability, and SwanLab login state:

```bash
bash .agents/skills/mini-qwen4-trainer/scripts/check_env.sh
```

If `transformers < 5.27.0`, upgrade via `pip install -U "transformers>=5.27.0"` (required for native `Qwen4MoeForCausalLM`).

### 2. Prepare Datasets & SwanLab Credentials

1. Download official MiniMind datasets (skips existing real files > 5 KB):
   ```bash
   python scripts/download_dataset.py --output_dir ./dataset --files pretrain_t2t_mini.jsonl sft_t2t_mini.jsonl
   ```
   If replacing stale/dummy `.jsonl` files, clear `~/.cache/huggingface/datasets` to avoid Arrow schema conflicts.
2. Authenticate SwanLab without hardcoding keys in code or notebooks:
   - Prefer `SWANLAB_API_KEY` env var / Colab Secrets, or run `swanlab.login(api_key=..., relogin=True, save=True)` once so `~/.swanlab/.netrc` persists for subprocess trainers.

### 3. Smoke-Test Before Full Training

Always verify the pipeline end-to-end (~60s on T4) before launching multi-hour runs:

```bash
cd trainer
python train_pretrain.py \
  --config_path ../configs/mini_qwen4_moe_80m.json \
  --max_samples 160 --epochs 1 --batch_size 8 --accumulation_steps 4 \
  --max_seq_len 512 --learning_rate 5e-4 --log_interval 5 --save_interval 100 \
  --num_workers 2 --use_swanlab --swanlab_project Mini-Qwen4-Pretrain

python train_sft.py \
  --from_pretrained ../out/pretrain \
  --max_samples 100 --epochs 1 --batch_size 4 --accumulation_steps 4 \
  --max_seq_len 768 --learning_rate 2e-5 --log_interval 5 --save_interval 100 \
  --num_workers 2 --use_swanlab --swanlab_project Mini-Qwen4-SFT
```

**Validation criteria**:
- Pretrain and SFT loss decrease monotonically with zero `NaN`s and finite `aux_loss` (~2.0).
- Both runs print `Upload complete` from SwanLab.
- Standard HF reload and generation succeed:
  ```bash
  cd .. && python scripts/eval_chat.py --model_dir ./out/sft --max_new_tokens 48
  ```

### 4. Launch Full Training (GPU-Tuned)

Consult [GPU Tuning & ETA Reference](./references/gpu_tuning.md) to pick `config_path`, `batch_size`, `accumulation_steps`, `num_workers`, and `--use_compile` for the active GPU (`T4` / `L4` / `A100` / `H100`).

- Set `--max_samples 0` for full `pretrain_t2t_mini.jsonl` (1.27M rows) and `sft_t2t_mini.jsonl` (905k rows).
- On Colab, back up `out/` and `checkpoints/` to Google Drive; after any disconnect, restore them and pass `--from_resume 1` to resume exact step, optimizer state, and the same SwanLab run ID.
