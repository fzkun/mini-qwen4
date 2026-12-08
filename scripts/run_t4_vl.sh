#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR/trainer"

echo "============================================================"
echo "🖼️  VL Stage 1/3: Vision-Language Alignment (Freeze SigLIP + LLM, Train 3.68M Projector)"
echo "============================================================"
python3 train_vl.py \
  --stage align \
  --from_llm ../out/grpo \
  --save_dir ../out/vl_align \
  --parquet_file pretrain_i2t.parquet \
  --max_samples 12000 \
  --batch_size 16 \
  --accumulation_steps 2 \
  --max_seq_len 256 \
  --learning_rate 8e-4 \
  --log_interval 50 \
  --save_interval 300 \
  --use_swanlab \
  --swanlab_project Mini-Qwen4-VL

echo "============================================================"
echo "🎨 VL Stage 2/3: Visual Instruction SFT (Unfreeze Projector + Mini-Qwen4-MoE + 20% Text Mix)"
echo "============================================================"
python3 train_vl.py \
  --stage sft \
  --from_vl ../out/vl_align \
  --save_dir ../out/vl_sft \
  --parquet_file sft_i2t.parquet \
  --text_sft_path ../dataset/sft_t2t_mini.jsonl \
  --text_mix_ratio 0.2 \
  --max_samples 10000 \
  --batch_size 8 \
  --accumulation_steps 4 \
  --max_seq_len 320 \
  --learning_rate 8e-5 \
  --llm_lr 2e-5 \
  --log_interval 50 \
  --save_interval 300 \
  --use_swanlab \
  --swanlab_project Mini-Qwen4-VL

echo "============================================================"
echo "🔍 VL Stage 3/3: Image Recognition Evaluation (8 Official Eval Images)"
echo "============================================================"
cd "$ROOT_DIR"
python3 scripts/eval_vl.py --model_dir ./out/vl_sft --max_new_tokens 128
