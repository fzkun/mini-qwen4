#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR/trainer"

echo "============================================================"
echo "🎯 RL Stage 1/3: Mini-Qwen4-MoE DPO Preference Alignment"
echo "============================================================"
python3 train_dpo.py \
  --config_path ../configs/mini_qwen4_moe_80m.json \
  --data_path ../dataset/dpo.jsonl \
  --from_pretrained ../out/sft \
  --save_dir ../out/dpo \
  --max_samples 4000 \
  --epochs 1 \
  --batch_size 2 \
  --accumulation_steps 4 \
  --max_seq_len 384 \
  --learning_rate 5e-7 \
  --beta 0.15 \
  --log_interval 100 \
  --save_interval 500 \
  --num_workers 2 \
  --use_swanlab \
  --swanlab_project Mini-Qwen4-DPO

echo "============================================================"
echo "🏆 RL Stage 2/3: Mini-Qwen4-MoE GRPO/CISPO Online RL"
echo "============================================================"
python3 train_grpo.py \
  --config_path ../configs/mini_qwen4_moe_80m.json \
  --data_path ../dataset/rlaif.jsonl \
  --from_pretrained ../out/dpo \
  --save_dir ../out/grpo \
  --max_samples 160 \
  --epochs 1 \
  --batch_size 2 \
  --num_generations 4 \
  --max_prompt_len 160 \
  --max_gen_len 96 \
  --learning_rate 5e-7 \
  --beta 0.05 \
  --loss_type cispo \
  --log_interval 10 \
  --save_interval 40 \
  --use_swanlab \
  --swanlab_project Mini-Qwen4-GRPO

echo "============================================================"
echo "🧠 RL Stage 3/3: Post-RL Chat Evaluation"
echo "============================================================"
cd "$ROOT_DIR"
python3 scripts/eval_chat.py --model_dir ./out/grpo --max_new_tokens 160 --temperature 0.7 --top_p 0.9 --repetition_penalty 1.15
