#!/usr/bin/env bash
# 全参 DPO 训练脚本（Qwen2-7B-Instruct，selection_30k_qwen_2_7b_instruct_DPO.jsonl）
# 论文参数：beta=1.0, lr=5e-6, epochs=3, effective batch size=256, warmup_ratio=0.1, max_length=1024

set -e

export HF_HOME=/root/autodl-tmp/cache/hf
export HF_ENDPOINT=https://hf-mirror.com

cd /root/autodl-tmp/course_correction/syn

mkdir -p logs/train_qwen7_30K_data

LOG_FILE="logs/train_qwen7_30K_data/train_qwen7_30K_data_$(date +%Y%m%d_%H%M%S).log"

nohup python3 demo_train.py \
  --model_name "Qwen/Qwen2-7B-Instruct" \
  --data_path "data/source/selection_30k_qwen_2_7b_instruct_DPO.jsonl" \
  --output_dir "../deliverables/checkpoints/qwen7_dpo_30K_7b_full" \
  --beta 1.0 \
  --learning_rate 5e-6 \
  --num_epochs 3 \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 128 \
  --max_length 1024 \
  --warmup_ratio 0.1 \
  --gradient_checkpointing \
  --resume_from_checkpoint \
  > "$LOG_FILE" 2>&1 &

echo "DPO 训练已在后台启动，PID: $!"
echo "日志文件: $LOG_FILE"
