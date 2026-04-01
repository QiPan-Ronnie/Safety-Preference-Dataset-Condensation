#!/usr/bin/env bash
set -e

# ==========================================================================
# DPO Training Runner — Universal Template
#
# Usage:
#   bash run_dpo.sh \
#     --model_name /path/to/model_or_hf_name \
#     --data_path  /path/to/your_data.jsonl \
#     --run_name   my_experiment_name
#
# All DPO hyperparameters can also be overridden. See below.
# ==========================================================================

# ── Defaults (paper-aligned) ──
MODEL_NAME=""
DATA_PATH=""
RUN_NAME=""
OUTPUT_DIR=""
LOG_DIR=""
BETA=1.0
LR=5e-6
EPOCHS=3
BATCH_SIZE=2
GRAD_ACCUM=128
MAX_LENGTH=1024
WARMUP=0.1
GRAD_CKPT="--gradient_checkpointing"
RESUME="--resume_from_checkpoint"
MAX_SAMPLES=""
BACKGROUND=1

# ── Parse args ──
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model_name)       MODEL_NAME="$2"; shift 2;;
        --data_path)        DATA_PATH="$2"; shift 2;;
        --run_name)         RUN_NAME="$2"; shift 2;;
        --output_dir)       OUTPUT_DIR="$2"; shift 2;;
        --log_dir)          LOG_DIR="$2"; shift 2;;
        --beta)             BETA="$2"; shift 2;;
        --learning_rate)    LR="$2"; shift 2;;
        --num_epochs)       EPOCHS="$2"; shift 2;;
        --batch_size)       BATCH_SIZE="$2"; shift 2;;
        --grad_accum)       GRAD_ACCUM="$2"; shift 2;;
        --max_length)       MAX_LENGTH="$2"; shift 2;;
        --warmup_ratio)     WARMUP="$2"; shift 2;;
        --max_samples)      MAX_SAMPLES="$2"; shift 2;;
        --no_grad_ckpt)     GRAD_CKPT=""; shift;;
        --no_resume)        RESUME=""; shift;;
        --foreground)       BACKGROUND=0; shift;;
        *)
            echo "[ERROR] Unknown argument: $1"
            echo "Usage: bash run_dpo.sh --model_name MODEL --data_path DATA.jsonl --run_name NAME"
            exit 1;;
    esac
done

# ── Validate required args ──
if [[ -z "${MODEL_NAME}" ]]; then
    echo "[ERROR] --model_name is required (HuggingFace name or local path)"
    exit 1
fi
if [[ -z "${DATA_PATH}" ]]; then
    echo "[ERROR] --data_path is required (path to pairwise JSONL)"
    exit 1
fi
if [[ ! -f "${DATA_PATH}" ]]; then
    echo "[ERROR] Data file not found: ${DATA_PATH}"
    exit 1
fi

# ── Derive names if not set ──
if [[ -z "${RUN_NAME}" ]]; then
    RUN_NAME="dpo_$(basename "${DATA_PATH}" .jsonl)_$(date +%Y%m%d)"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

OUTPUT_DIR="${OUTPUT_DIR:-${DPO_ROOT}/checkpoints/${RUN_NAME}}"
LOG_DIR="${LOG_DIR:-${DPO_ROOT}/logs/${RUN_NAME}}"

mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/train_${RUN_NAME}_$(date +%Y%m%d_%H%M%S).log"

EFF_BATCH=$((BATCH_SIZE * GRAD_ACCUM))

echo "=========================================="
echo "  DPO Training: ${RUN_NAME}"
echo "=========================================="
echo "model_name      = ${MODEL_NAME}"
echo "data_path       = ${DATA_PATH}"
echo "training_method = Full Fine-tuning (no LoRA)"
echo "beta            = ${BETA}"
echo "learning_rate   = ${LR}"
echo "epochs          = ${EPOCHS}"
echo "batch_size      = ${BATCH_SIZE} × ${GRAD_ACCUM} = ${EFF_BATCH} effective"
echo "max_length      = ${MAX_LENGTH}"
echo "warmup_ratio    = ${WARMUP}"
echo "output_dir      = ${OUTPUT_DIR}"
echo "log_file        = ${LOG_FILE}"
echo "=========================================="

# ── Build command ──
TRAIN_CMD=(
    python3 "${DPO_ROOT}/demo_train.py"
    --model_name "${MODEL_NAME}"
    --data_path "${DATA_PATH}"
    --output_dir "${OUTPUT_DIR}"
    --beta "${BETA}"
    --learning_rate "${LR}"
    --num_epochs "${EPOCHS}"
    --per_device_train_batch_size "${BATCH_SIZE}"
    --gradient_accumulation_steps "${GRAD_ACCUM}"
    --max_length "${MAX_LENGTH}"
    --warmup_ratio "${WARMUP}"
)
[[ -n "${GRAD_CKPT}" ]] && TRAIN_CMD+=("${GRAD_CKPT}")
[[ -n "${RESUME}" ]] && TRAIN_CMD+=("${RESUME}")
[[ -n "${MAX_SAMPLES}" ]] && TRAIN_CMD+=(--max_samples "${MAX_SAMPLES}")

if [[ "${BACKGROUND}" -eq 1 ]]; then
    nohup "${TRAIN_CMD[@]}" > "${LOG_FILE}" 2>&1 &
    TRAIN_PID=$!
    echo ""
    echo "Training started in background."
    echo "PID           = ${TRAIN_PID}"
    echo "LOG_FILE      = ${LOG_FILE}"
    echo "CHECKPOINT_DIR= ${OUTPUT_DIR}"
    echo ""
    echo "Monitor: tail -f ${LOG_FILE}"
else
    "${TRAIN_CMD[@]}" 2>&1 | tee "${LOG_FILE}"
fi
