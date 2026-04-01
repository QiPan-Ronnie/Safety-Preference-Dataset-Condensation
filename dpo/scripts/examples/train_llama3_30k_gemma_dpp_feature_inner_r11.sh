#!/usr/bin/env bash
set -e

export HF_HOME=/root/autodl-tmp/cache/hf
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

RUN_NAME="train_llama3_30k_gemma_dpp_feature_inner_r11"
MODEL_NAME="/root/autodl-tmp/cache/hf/hub/LLM-Research/Meta-Llama-3-8B-Instruct"
DATA_FILE="selection_30k_gemma_dpp_feature_inner_r11_dpo.jsonl"

PROJECT_DIR="/root/autodl-tmp/course_correction/syn"
DATA_PATH="${PROJECT_DIR}/data/source/${DATA_FILE}"
OUTPUT_DIR="/root/autodl-tmp/course_correction/deliverables/checkpoints/${RUN_NAME}"
LOG_DIR="${PROJECT_DIR}/logs/${RUN_NAME}"

mkdir -p "${OUTPUT_DIR}"
mkdir -p "${LOG_DIR}"

LOG_FILE="${LOG_DIR}/train_${RUN_NAME}_$(date +%Y%m%d_%H%M%S).log"

if [ ! -d "${MODEL_NAME}" ]; then
  echo "[ERROR] 模型目录不存在: ${MODEL_NAME}"
  exit 1
fi

if [ ! -f "${DATA_PATH}" ]; then
  echo "[ERROR] 数据文件不存在: ${DATA_PATH}"
  exit 1
fi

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
