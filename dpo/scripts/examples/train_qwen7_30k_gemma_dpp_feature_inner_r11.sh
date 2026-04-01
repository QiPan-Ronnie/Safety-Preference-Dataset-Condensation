#!/usr/bin/env bash
set -e

export HF_HOME=/root/autodl-tmp/cache/hf
export HF_ENDPOINT=https://hf-mirror.com

RUN_NAME="train_qwen7_30k_gemma_dpp_feature_inner_r11"
MODEL_NAME="Qwen/Qwen2-7B-Instruct"
DATA_FILE="selection_30k_gemma_dpp_feature_inner_r11_dpo.jsonl"

PROJECT_DIR="/root/autodl-tmp/course_correction/syn"
DATA_PATH="${PROJECT_DIR}/data/source/${DATA_FILE}"
OUTPUT_DIR="/root/autodl-tmp/course_correction/deliverables/checkpoints/${RUN_NAME}"
LOG_DIR="${PROJECT_DIR}/logs/${RUN_NAME}"

mkdir -p "${OUTPUT_DIR}"
mkdir -p "${LOG_DIR}"

LOG_FILE="${LOG_DIR}/train_${RUN_NAME}_$(date +%Y%m%d_%H%M%S).log"

cd "${PROJECT_DIR}"

nohup python3 demo_train.py \
  --model_name "${MODEL_NAME}" \
  --data_path "data/source/${DATA_FILE}" \
  --output_dir "../deliverables/checkpoints/${RUN_NAME}" \
  --beta 1.0 \
  --learning_rate 5e-6 \
  --num_epochs 3 \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 128 \
  --max_length 1024 \
  --warmup_ratio 0.1 \
  --gradient_checkpointing \
  --resume_from_checkpoint \
  > "${LOG_FILE}" 2>&1 &

echo "DPO training started"
echo "RUN_NAME: ${RUN_NAME}"
echo "PID: $!"
echo "CHECKPOINT_DIR: ${OUTPUT_DIR}"
echo "LOG_FILE: ${LOG_FILE}"
