# GPU Tuning, Measured Benchmarks & Resume Reference

## Recommended Hyperparameters by GPU

Model configs (see [configs/README.md](../../../../configs/README.md) for official `Qwen4-35B-A3B` comparison):
- **80M**: `configs/mini_qwen4_moe_80m.json` (`79.72M` total / `35.68M` active, 8 layers, 16 experts top-2 + shared, 9.75M PLE)
- **160M**: `configs/mini_qwen4_moe_160m.json` (`179.89M` total / `76.67M` active, 12 layers, 16 experts top-2 + shared, 23.06M PLE)

| GPU | Compute Cap | Precision & Kernels | 80M Pretrain (`bs×accum`, `seq=512`) | 160M Pretrain (`bs×accum`, `seq=512`) | 160M SFT (`bs×accum`, `seq=512`) | `num_workers` |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **Colab T4 (14.6 GB)** | `sm_75` | FP16 (`init_scale=1024`), `use_kernels=False` | `8×16` (or `24×4 @ seq=256`) | `4×32` + `gradient_checkpointing=true` | `4×8` + `gradient_checkpointing=true` | `2` |
| **Colab L4 (22.0 GB)** | `sm_89` | Native BF16, `use_kernels=True`, `fused AdamW`, TF32 | `24×4` | **`16×8`** (peak `19.4 GB`, measured **`8,250 tok/s`**) | **`8×4`** (peak `19.7 GB`, measured **`~7,000 tok/s`**) | `4` |
| **Colab A100 (40/80 GB)** | `sm_80` | Native BF16, `use_kernels=True`, `use_compile=true` | `32×4` | `32×4` | `16×2` | `8` |
| **Colab H100 (80 GB)** | `sm_90` | Native BF16, `use_kernels=True`, `use_compile=true` | `64×2` | `64×2` | `32×1` | `8` |

## Real Measured L4 160M Benchmarks (`NVIDIA L4`, `22 GB`, `BF16`, `fla 0.6.1`, `fused AdamW + TF32`)

- **Stage 1 Pretrain** (`recipes/pretrain_160m_l4.yaml`, 500k docs packed = `79.88M` real tokens, `9,735` steps):
  - Throughput: **`8,150–8,330 tok/s`**, peak VRAM **`19.4 GB / 22.0 GB`**, GPU util `99%`, wall time **~2.7 h** (~`7.4 CU`).
  - Convergence: train `loss 8.21 → 2.2148`, held-out `val_loss 2.72 → 2.4188` (`val_ppl 11.23`), `aux_loss 2.011–2.018` (zero NaN).
- **Stage 2 Full SFT** (`recipes/sft_160m_l4.yaml`, 250k dialogues, `dynamic_pad=true`, `31,218` steps):
  - Throughput: **`~7,000 tok/s`**, peak VRAM **`18.5–19.7 GB`**, wall time **~4.2–4.5 h** (step 7,000 already hits `loss 1.61`, `val_loss 2.29 / ppl 9.88`).
- **Stage 3–4 RL (`dpo_160m` + `grpo_160m`)**: ~`25 min` (DPO 8k pairs) + ~`18 min` (GRPO/CISPO 320×4 rollouts).
- **Stage 5–6 Multimodal VL (`vl_align_160m` 100k + `vl_sft_160m` 80k)**: ~`45 min` + ~`60 min`.
- **CPU Eval Speed (`160M` on Colab 12-core CPU)**: ~`20 tok/s` (0 MiB GPU VRAM — safe to run while another stage trains on GPU).

## Optional Fused Kernels (`sm >= 80` Only)

On L4 / A100 / H100, install Triton `flash-linear-attention` (fast wheel via `uv`):
```bash
uv pip install --system flash-linear-attention
```
Note: `causal-conv1d` may lack prebuilt wheels on Python 3.13; skip source builds and rely on `flash-linear-attention` + HF `kernels` (`use_kernels=True`). Never force `use_kernels=True` on T4 (`sm_75`).

## Colab Disconnect & Zero-Loss Resume Checklist

1. Mount Google Drive once (`colab drivemount -s <name>`) and set `checkpoint.mirror_dir: /content/drive/MyDrive/<backup_dir>`.
2. `CheckpointManager` writes atomic `.tmp → os.replace` checkpoints and mirrors `out/`, `checkpoints/*_resume.pth`, `metrics.jsonl`, and `pipeline_state.json` asynchronously to Drive after every `save_interval` and on `SIGINT`/`SIGTERM`.
3. After any disconnect: provision a new GPU, mount Drive, restore `out/` + `checkpoints/` (or let `PipelineRunner` + `CheckpointManager` pull automatically from `mirror_dir`), and run `python3 -u train.py pipeline --recipe recipes/pipeline_colab_160m_full_vl.yaml` to skip completed stages and resume exact step + SwanLab run ID.
