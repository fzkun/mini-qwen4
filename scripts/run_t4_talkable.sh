#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR/trainer"

echo "============================================================"
echo "🚀 Stage 1/3: Mini-Qwen4-MoE Packed Pretrain (~54M tokens)"
echo "============================================================"
python3 train_pretrain.py \
  --config_path ../configs/mini_qwen4_moe_80m.json \
  --data_path ../dataset/pretrain_t2t_mini.jsonl \
  --pack 1 \
  --max_samples 250000 \
  --epochs 1 \
  --batch_size 24 \
  --accumulation_steps 4 \
  --max_seq_len 256 \
  --learning_rate 8e-4 \
  --warmup_ratio 0.03 \
  --log_interval 100 \
  --save_interval 1000 \
  --num_workers 2 \
  --use_swanlab \
  --swanlab_project Mini-Qwen4-Pretrain

echo "============================================================"
echo "💬 Stage 2/3: Mini-Qwen4-MoE Dynamic-Pad SFT (80k dialogues)"
echo "============================================================"
python3 train_sft.py \
  --config_path ../configs/mini_qwen4_moe_80m.json \
  --data_path ../dataset/sft_t2t_mini.jsonl \
  --from_pretrained ../out/pretrain \
  --dynamic_pad 1 \
  --max_samples 80000 \
  --epochs 1 \
  --batch_size 8 \
  --accumulation_steps 4 \
  --max_seq_len 384 \
  --learning_rate 5e-5 \
  --warmup_ratio 0.03 \
  --log_interval 100 \
  --save_interval 1000 \
  --num_workers 2 \
  --use_swanlab \
  --swanlab_project Mini-Qwen4-SFT

echo "============================================================"
echo "🧠 Stage 3/3: Mini-Qwen4-MoE Chat Evaluation"
echo "============================================================"
cd "$ROOT_DIR"
python3 scripts/eval_chat.py --model_dir ./out/sft --max_new_tokens 128
