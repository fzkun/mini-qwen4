# GPU Tuning, Throughput & Resume Reference

## Recommended Hyperparameters by GPU

Default target: `configs/mini_qwen4_moe_80m.json` (`79.72M` total / `35.68M` active, 16 experts top-2 + shared expert, 3:1 Gated DeltaNet + QSA, GatedResidual, PLE).

| GPU | Compute Cap | Precision & Kernels | Pretrain (`bs × accum`, `seq=512`) | SFT (`bs × accum`, `seq=768`) | `num_workers` | `use_compile` | Est. 1-Epoch Pretrain (`pretrain_t2t_mini`) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Colab T4 (16 GB)** | `sm_75` | FP16 (`init_scale=1024`), `use_kernels=False` | `8 × 16` | `4 × 4` | `2` | `0` | ~25–27 h (measured ~2,780 tok/s) |
| **Colab L4 (24 GB)** | `sm_89` | Native BF16, `use_kernels=True` | `16 × 8` | `8 × 2` | `4` | `0` or `1` | ~3–5 h |
| **Colab A100 (40/80 GB)** | `sm_80` | Native BF16, `use_kernels=True` | `32 × 4` | `16 × 1` | `8` | `1` | ~1–2 h |
| **Colab H100 (80 GB)** | `sm_90` | Native BF16, `use_kernels=True` | `64 × 2` | `16 × 1` | `8` | `1` | < 0.5 h |

> For `configs/mini_qwen4_moe_160m.json` (~158M total / ~72M active), use L4 / A100 / H100 and halve micro-batch size while doubling `accumulation_steps` if VRAM approaches 85%.

## Quick T4 Demo Budget (2–3 Hours)

Because `pretrain_t2t_mini.jsonl` averages ~213 tokens/sample, padding to `512` wastes >50% compute on T4. For a fast end-to-end T4 demo that still learns coherent Chinese/English:

- **Pretrain**: `--max_seq_len 256 --max_samples 200000 --epochs 1 --batch_size 16 --accumulation_steps 8` (~42M tokens, ~2–2.5 h on T4)
- **SFT**: `--max_seq_len 512 --max_samples 100000 --epochs 1 --batch_size 4 --accumulation_steps 4` (~2.5–3 h on T4)

## Optional Fused Kernels (L4 / A100 / H100 Only)

On Ampere/Ada/Hopper GPUs (`sm >= 80`), installing optional kernels gives major speedups for Gated DeltaNet:

```bash
pip install causal-conv1d flash-linear-attention
```

Do **not** force `use_kernels=True` on T4 (`sm_75`).

## Colab Disconnect & Resume Checklist

1. Mount Google Drive before long training runs (`DRIVE_BACKUP_DIR="/content/drive/MyDrive/mini_qwen4_backup"`).
2. Periodically sync `out/` and `checkpoints/` to Drive (`--save_interval 500` saves both HF weights and `*_resume.pth` with optimizer, scaler, epoch, step, and `swanlab_id`).
3. After reconnecting, copy `out/` and `checkpoints/` back and launch with `--from_resume 1` to resume seamlessly on the same SwanLab curve.
