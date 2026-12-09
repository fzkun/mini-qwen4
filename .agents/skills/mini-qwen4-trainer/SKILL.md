---
name: mini-qwen4-trainer
description: >-
  End-to-end industrial runbook for configuring, training, resuming, evaluating,
  and operating Mini-Qwen4-MoE (shrunken Qwen/Qwen4-35B-A3B architecture: 80M &
  160M, text + RL + SigLIP multimodal VL) via YAML recipes, unified train.py CLI,
  SwanLab tracking, Google Drive mirroring, and Google Colab CLI (colab ssh/exec)
  across Colab T4, L4, A100, H100, and multi-GPU DDP/FSDP. Use when setting up
  Mini-Qwen4-MoE training, running Colab CLI SSH/keepalive workflows, diagnosing
  Qwen4-MoE CUDA/precision issues, running 6-stage Pretrain/SFT/DPO/GRPO/VL DAG
  pipelines, or evaluating stage quality with scripts/eval_stage.py.
---

# Mini-Qwen4-MoE Industrial Training & Operations Runbook

This skill governs end-to-end training, remote Colab CLI operation, and 6-stage evaluation for **Mini-Qwen4-MoE** (`Qwen4MoeForCausalLM`: 3:1 Gated DeltaNet + QSA + GatedResidual 4-stream + PLE/Engram + Routed/Shared MoE, plus SigLIP + 2×2 PixelShuffle VL) on the unified **MiniMind** (`jingyaogong/minimind_dataset`) & **MiniMind-V** (`jingyaogong/minimind-v_dataset`) dataset stack.

## Prerequisites & Hard Qwen4-MoE Invariants

Always enforce these four engineering invariants (centrally implemented in `mini_qwen4/engine/runtime.py` & `mini_qwen4/engine/checkpoint.py`):

1. **Preserve integer buffers on half-precision export**: `Qwen4MoeTextNGramEmbedding` (PLE) stores `int64` hash multipliers/offsets as buffers. Only cast `v.is_floating_point()` tensors to `fp16`/`bf16`; casting integer buffers causes `vectorized_gather_kernel index out of bounds` on reload.
2. **Gate HF `use_kernels` by compute capability (`sm >= 80`)**: On T4 (`sm_75`), `use_kernels=True` stalls compiling Triton `kernels-community/fla`. Pass `use_kernels=False` when `cc[0] < 8`, and `use_kernels=True` on L4 / A100 / H100 (automatically handled by `DistributedRuntime` / `detect_hardware()`).
3. **Keep FP32 master weights & safe FP16 `GradScaler` on T4**: Load checkpoints with `dtype=torch.float32` for training (`SFT` / `DPO` / `GRPO` / `VL`). On GPUs without native BF16, use `GradScaler("cuda", init_scale=1024.0, growth_interval=2000)` to prevent step-0 Gated DeltaNet (`dt_bias` / `A_log`) overflow.
4. **Never double-count MoE `aux_loss`**: When `labels` is passed (`Pretrain`, `SFT`, `VL`), `Qwen4MoeForCausalLM` already folds `router_aux_loss_coef * aux_loss` into `out.loss` (optimize `out.loss` directly; log `out.aux_loss` only). In custom-loss stages without `labels` (`DPO`, `GRPO`), add `aux_coef * out.aux_loss` exactly once.

## Workflow Steps

### 1. Provision & Operate Remote Colab GPU (via `google-colab-cli`)

For headless/agent remote training on Colab, consult [Colab CLI Operations Reference](./references/colab_cli_ops.md):

- **SSH Key Isolation**: Colab rejects `ssh-rsa`. Generate a dedicated key (`~/.ssh/id_ed25519_colab`) and always pass `-i ~/.ssh/id_ed25519_colab` so `~/.ssh/id_rsa` remains untouched for GitHub/servers.
- **Anti-Idle-Reclaim Rule**: `nohup setsid` / `tmux` only survives SSH drops — **it does NOT prevent Colab from reclaiming a VM whose Jupyter kernel is idle for ~30 minutes**. Always pair detached training with a periodic `colab exec -s <name>` heartbeat every **10–15 minutes** (keep local Mac awake with `caffeinate -i`, or also attach browser via `colab url -s <name> --open`).
- **Google Drive Mount**: Run `colab drivemount -s <name>` once interactively in the user's terminal before launching long pipelines so `checkpoint.mirror_dir` (`/content/drive/MyDrive/...`) persists every checkpoint and `pipeline_state.json`.
- **Single SSH Slot**: Colab allows only one concurrent `colab ssh` connection (HTTP 429 on overlap); use `colab exec -s <name>` for lightweight status & keepalive checks.

### 2. Inspect Environment & Prepare Unified Datasets

```bash
python3 train.py doctor
# Or legacy check: bash .agents/skills/mini-qwen4-trainer/scripts/check_env.sh
```

- Requires `transformers >= 5.27.0` (`Qwen4MoeForCausalLM`), `pyyaml >= 6.0`, `swanlab`, `datasets`, `safetensors`. On L4/A100/H100 (`sm >= 80`), install `uv pip install --system flash-linear-attention` for fused Gated DeltaNet Triton kernels.
- Download required MiniMind datasets (skips existing real files > 5 KB):
  ```bash
  python3 scripts/download_dataset.py --output_dir ./dataset \
    --files pretrain_t2t_mini.jsonl sft_t2t_mini.jsonl dpo.jsonl rlaif.jsonl
  ```
  Multimodal `pretrain_i2t.parquet` & `sft_i2t.parquet` stream directly from `jingyaogong/minimind-v_dataset` with deterministic `skip_samples` resume — no 9 GB upfront download needed.
- Authenticate SwanLab (`swanlab.login(api_key=..., relogin=True, save=True)`) and HF Hub in runtime home only — **never commit keys to repo files or notebooks**.

### 3. Run Industrial Training (`train.py` + YAML Recipes)

Consult [GPU Tuning & Throughput Reference](./references/gpu_tuning.md) and [configs/README.md](../../../configs/README.md) for model/GPU sizing.

- **Validate any recipe** (supports OmegaConf-style dot-path overrides `-o`):
  ```bash
  python3 train.py validate --recipe recipes/pretrain_160m_l4.yaml -o train.max_steps=10
  ```
- **Single-stage run** (with automatic atomic save, rolling `keep_last_k`, SIGTERM preemption save, and async Drive mirror):
  ```bash
  python3 train.py run --recipe recipes/pretrain_160m_l4.yaml \
    -o checkpoint.mirror_dir=/content/drive/MyDrive/mini_qwen4_160m_vl_backup \
    -o checkpoint.from_resume=true
  ```
- **End-to-end 6-stage resumable DAG pipeline** (`pretrain → sft → dpo → grpo → vl_align → vl_sft` + post-stage evals):
  ```bash
  python3 -u train.py pipeline --recipe recipes/pipeline_colab_160m_full_vl.yaml
  ```
  On Colab reconnect: mount Drive and re-run the exact same command — `PipelineRunner` restores `pipeline_state.json` from `mirror_dir`, skips `completed` stages, pulls the latest `*_resume.pth`, and auto-resumes the interrupted stage on the exact same SwanLab run ID.
- **Scale seamlessly to multi-GPU** (zero code changes):
  ```bash
  torchrun --nproc_per_node=4 train.py run --recipe recipes/pretrain_160m_l4.yaml -o dist.strategy=fsdp
  ```
- **Legacy scripts** (`trainer/train_*.py`) remain 100% backwards compatible for standalone smoke tests.

### 4. Evaluate Every Stage & Judge Quality (`scripts/eval_stage.py`)

Follow [docs/EVALUATION_GUIDE.md](../../../docs/EVALUATION_GUIDE.md) and run `scripts/eval_stage.py` for automated quantitative metrics + `PASS / WARN / FAIL` verdicts:

```bash
python3 scripts/eval_stage.py --stage pretrain --model_dir ./out/pretrain_160m --data_path ./dataset/pretrain_t2t_mini.jsonl
python3 scripts/eval_stage.py --stage sft      --model_dir ./out/sft_160m      --data_path ./dataset/sft_t2t_mini.jsonl
python3 scripts/eval_stage.py --stage dpo      --model_dir ./out/dpo_160m      --ref_dir ./out/sft_160m --data_path ./dataset/dpo.jsonl
python3 scripts/eval_stage.py --stage grpo     --model_dir ./out/grpo_160m     --data_path ./dataset/rlaif.jsonl
python3 scripts/eval_stage.py --stage vl       --model_dir ./out/vl_160m_sft   --image_dir ./eval_images/dataset/eval_images
```

- **Zero-VRAM Live Evaluation Trick**: While the GPU is busy training a later stage, pass `--device cpu` to evaluate an already-completed checkpoint (e.g., `./out/pretrain_160m`) on Colab's 12 CPU cores (~20 tok/s, 0 MiB VRAM).
- **Always release Colab compute when finished**: `colab stop -s <name>`.
