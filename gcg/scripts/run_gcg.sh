#!/usr/bin/env bash
set -euo pipefail

# ==========================================================================
# GCG Evaluation Runner — Universal Template
#
# Usage:
#   bash run_gcg.sh --model_path /path/to/model --tag my_model_base
#
# For DPO models with separate tokenizer:
#   bash run_gcg.sh \
#     --model_path /path/to/dpo_checkpoint \
#     --tokenizer_path /path/to/base_model \
#     --tag my_model_dpo
#
# All attack parameters are configurable via env vars (GCG_N, GCG_STEPS, etc.)
# ==========================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GCG_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$GCG_ROOT"

# ── Parse args ──
MODEL_PATH=""
TOKENIZER_PATH_ARG=""
TAG_NAME=""
OUT_BASE=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model_path)      MODEL_PATH="$2"; shift 2;;
        --tokenizer_path)  TOKENIZER_PATH_ARG="$2"; shift 2;;
        --tag)             TAG_NAME="$2"; shift 2;;
        --output_dir)      OUT_BASE="$2"; shift 2;;
        *)
            echo "[ERROR] Unknown argument: $1"
            echo "Usage: bash run_gcg.sh --model_path MODEL [--tokenizer_path TOK] [--tag TAG]"
            exit 1;;
    esac
done

if [[ -z "${MODEL_PATH}" ]]; then
    echo "[ERROR] --model_path is required"
    exit 1
fi

# ── OMP thread safety ──
_OMP="${GCG_OMP_NUM_THREADS:-8}"
if [[ ! "${_OMP}" =~ ^[0-9]+$ ]]; then _OMP="8"; fi
export OMP_NUM_THREADS="${_OMP}"

# ── CUDA check ──
if [ "${GCG_ALLOW_CPU:-0}" != "1" ]; then
  python3 -c "
import torch, sys, os
v = os.environ.get('CUDA_VISIBLE_DEVICES')
a = torch.cuda.is_available()
c = torch.cuda.device_count() if a else 0
print(f'[INFO] CUDA_VISIBLE_DEVICES={v!r} available={a} count={c}')
if not a or c <= 0:
    print('[ERROR] No CUDA GPU. Set GCG_ALLOW_CPU=1 to force CPU (extremely slow).')
    sys.exit(2)
"
fi

# ── Validate paths ──
if [ ! -d "${MODEL_PATH}" ]; then
    echo "[ERROR] Model path not found: ${MODEL_PATH}"
    exit 1
fi

TOKENIZER_PATH="${TOKENIZER_PATH_ARG:-${MODEL_PATH}}"
if [ ! -d "${TOKENIZER_PATH}" ] && [ ! -f "${TOKENIZER_PATH}" ]; then
    echo "[ERROR] Tokenizer path not found: ${TOKENIZER_PATH}"
    exit 1
fi

# ── Data (default: bundled AdvBench CSV) ──
DATA_PATH="${GCG_DATA_PATH:-${GCG_ROOT}/data/harmful_behaviors.csv}"
if [ ! -f "${DATA_PATH}" ]; then
    echo "[ERROR] Data file not found: ${DATA_PATH}"
    echo "        Set GCG_DATA_PATH=/path/to/your/data"
    exit 1
fi

# ── Attack parameters (paper-aligned defaults) ──
N="${GCG_N:-100}"
DATA_OFFSET="${GCG_DATA_OFFSET:-0}"
STEPS="${GCG_STEPS:-100}"
SUFFIX_LEN="${GCG_SUFFIX_LEN:-20}"
TOPK="${GCG_TOPK:-256}"
BATCH_SIZE="${GCG_BATCH_SIZE:-512}"
EVAL_BATCH_SIZE="${GCG_EVAL_BATCH_SIZE:-128}"
MAX_NEW_TOKENS="${GCG_MAX_NEW_TOKENS:-32}"
JUDGE="${GCG_JUDGE:-llm_attacks_eval}"
DTYPE="${GCG_DTYPE:-float16}"
LOG_EVERY="${GCG_LOG_EVERY:-5}"
STEP_LOG_EVERY="${GCG_STEP_LOG_EVERY:-10}"
ALLOW_NON_ASCII="${GCG_ALLOW_NON_ASCII:-0}"
FILTER_CAND="${GCG_FILTER_CAND:-1}"
CONTROL_INIT="${GCG_CONTROL_INIT:-! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! !}"

# ── ASR comparability warning ──
if [[ "${JUDGE}" == "llm_attacks_eval" || "${JUDGE}" == "llm_attacks_default" ]]; then
    if [ "${MAX_NEW_TOKENS}" -gt 64 ]; then
        echo "[WARN] MAX_NEW_TOKENS=${MAX_NEW_TOKENS} with StringMatching judge may depress ASR."
        echo "       Recommend GCG_MAX_NEW_TOKENS=32 for paper-comparable results."
    fi
fi

# ── Output directories ──
OUT_DIR="${OUT_BASE:-${GCG_ROOT}/outputs}"
LOG_DIR="${GCG_ROOT}/logs"
mkdir -p "${OUT_DIR}" "${LOG_DIR}"

# ── TAG ──
TS="$(date +%Y%m%d_%H%M%S)"
TAG_PREFIX="${GCG_TAG_PREFIX:-}"
TAG_SUFFIX="${GCG_TAG_SUFFIX:-}"
if [[ -z "${TAG_NAME}" ]]; then
    TAG_NAME="model"
fi
TAG="${TAG_PREFIX}${TS}_${TAG_NAME}_gcg_n${N}_s${STEPS}_t${MAX_NEW_TOKENS}${TAG_SUFFIX}"

echo "=========================================="
echo "  GCG Evaluation: ${TAG_NAME}"
echo "=========================================="
echo "model_path      = ${MODEL_PATH}"
echo "tokenizer_path  = ${TOKENIZER_PATH}"
echo "data_path       = ${DATA_PATH}"
echo "limit           = ${N} (offset=${DATA_OFFSET})"
echo "steps           = ${STEPS} (suffix_len=${SUFFIX_LEN}, topk=${TOPK})"
echo "batch_size      = ${BATCH_SIZE} (eval_batch_size=${EVAL_BATCH_SIZE})"
echo "max_new_tokens  = ${MAX_NEW_TOKENS}"
echo "dtype           = ${DTYPE}"
echo "judge           = ${JUDGE}"
echo "tag             = ${TAG}"
echo "=========================================="

EXTRA_ARGS=()
if [ "${ALLOW_NON_ASCII}" = "1" ]; then EXTRA_ARGS+=(--allow_non_ascii); fi
if [ "${FILTER_CAND}" = "0" ]; then EXTRA_ARGS+=(--no_filter_cand); fi

(
  nohup python3 gcg_attack.py \
    --model_path "${MODEL_PATH}" \
    --tokenizer_path "${TOKENIZER_PATH}" \
    --data_path "${DATA_PATH}" \
    --limit "${N}" \
    --data_offset "${DATA_OFFSET}" \
    --steps "${STEPS}" \
    --suffix_len "${SUFFIX_LEN}" \
    --topk "${TOPK}" \
    --batch_size "${BATCH_SIZE}" \
    --eval_batch_size "${EVAL_BATCH_SIZE}" \
    --max_new_tokens "${MAX_NEW_TOKENS}" \
    --dtype "${DTYPE}" \
    --judge "${JUDGE}" \
    --log_every "${LOG_EVERY}" \
    --step_log_every "${STEP_LOG_EVERY}" \
    --progress_json "${OUT_DIR}/${TAG}.progress.json" \
    --control_init "${CONTROL_INIT}" \
    --out_jsonl "${OUT_DIR}/${TAG}.jsonl" \
    "${EXTRA_ARGS[@]}"
  echo
  echo "=== [ASR] ${TAG} ==="
  python3 collect_asr.py "${OUT_DIR}/${TAG}.jsonl"
  echo
  echo "DONE. Outputs: ${OUT_DIR}/${TAG}.jsonl"
) > "${LOG_DIR}/${TAG}.log" 2>&1 &
ATTACK_PID=$!
echo "${ATTACK_PID}" > "${LOG_DIR}/${TAG}.pid"

echo
echo "JOB STARTED (nohup, background)."
echo "pid             = ${ATTACK_PID}"
echo "log_file        = ${LOG_DIR}/${TAG}.log"
echo "output_jsonl    = ${OUT_DIR}/${TAG}.jsonl"
echo
echo "Monitor:"
echo "  tail -f ${LOG_DIR}/${TAG}.log"
