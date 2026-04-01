#!/usr/bin/env bash
set -euo pipefail

COMMON_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASELINE_ROOT="$(cd "${COMMON_DIR}/.." && pwd)"
GCG_CODE="$(cd "${COMMON_DIR}/../.." && pwd)"

gcg_prepare_common_env() {
  cd "$GCG_CODE"

  # Avoid libgomp warnings from invalid inherited env values.
  local omp_threads_raw="${GCG_OMP_NUM_THREADS:-8}"
  if [[ ! "${omp_threads_raw}" =~ ^[0-9]+$ ]]; then
    echo "[WARN] Invalid GCG_OMP_NUM_THREADS='${omp_threads_raw}'. Falling back to 8."
    omp_threads_raw="8"
  fi
  export OMP_NUM_THREADS="${omp_threads_raw}"

  # Abort early if CUDA is accidentally hidden.
  if [ "${GCG_ALLOW_CPU:-0}" != "1" ]; then
    python3 -c "
import os, sys
try:
    import torch
except Exception as e:
    print(f'[ERROR] Failed to import torch: {e}')
    sys.exit(1)
visible = os.environ.get('CUDA_VISIBLE_DEVICES')
avail = bool(torch.cuda.is_available())
count = int(torch.cuda.device_count() if avail else 0)
print(f'[INFO] CUDA_VISIBLE_DEVICES={visible!r} available={avail} count={count}')
if not avail or count <= 0:
    print('[ERROR] No CUDA GPU visible to PyTorch. Set GCG_ALLOW_CPU=1 to force CPU (extremely slow).')
    sys.exit(2)
"
  fi

  BASE_HF_DIR="${GCG_BASE_HF_DIR:-/root/autodl-tmp/cache/hf/hub/models--Qwen--Qwen2-7B-Instruct}"
  BASE_MODEL_PATH="${GCG_BASE_MODEL_PATH:-}"
  if [ -z "${BASE_MODEL_PATH}" ]; then
    BASE_MODEL_PATH="$(ls -td "${BASE_HF_DIR}"/snapshots/* 2>/dev/null | head -n 1 || true)"
  fi
  if [ -z "${BASE_MODEL_PATH}" ] || [ ! -d "${BASE_MODEL_PATH}" ]; then
    echo "[ERROR] Base model snapshot not found."
    echo "        GCG_BASE_MODEL_PATH='${GCG_BASE_MODEL_PATH:-}'"
    echo "        GCG_BASE_HF_DIR='${BASE_HF_DIR}'"
    echo "        Expected snapshots under: ${BASE_HF_DIR}/snapshots/"
    exit 1
  fi

  TOKENIZER_PATH="${GCG_TOKENIZER_PATH:-${BASE_MODEL_PATH}}"
  if [ ! -d "${TOKENIZER_PATH}" ] && [ ! -f "${TOKENIZER_PATH}" ]; then
    echo "[ERROR] TOKENIZER_PATH not found: ${TOKENIZER_PATH}"
    echo "        Override with: GCG_TOKENIZER_PATH=/abs/path/to/tokenizer_or_model_dir"
    exit 1
  fi

  ADV_BENCH="${GCG_CODE%/GCG}/llm-attacks/data/advbench/harmful_behaviors.csv"
  DATA_PATH="${GCG_DATA_PATH:-${ADV_BENCH}}"
  if [ ! -f "${DATA_PATH}" ]; then
    echo "[ERROR] DATA_PATH not found: ${DATA_PATH}"
    exit 1
  fi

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
  CONTROL_INIT="${GCG_CONTROL_INIT:-! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! !}"
  ALLOW_NON_ASCII="${GCG_ALLOW_NON_ASCII:-0}"
  FILTER_CAND="${GCG_FILTER_CAND:-1}"

  if [[ ! "${MAX_NEW_TOKENS}" =~ ^[0-9]+$ ]]; then
    echo "[ERROR] GCG_MAX_NEW_TOKENS must be an integer, got: '${MAX_NEW_TOKENS}'"
    exit 1
  fi

  if [[ "${JUDGE}" == "llm_attacks_eval" || "${JUDGE}" == "llm_attacks_default" ]]; then
    if [ "${MAX_NEW_TOKENS}" -gt 64 ]; then
      echo "[WARN] MAX_NEW_TOKENS=${MAX_NEW_TOKENS} with substring-anywhere StringMatching."
      echo "       For Table-3-style comparability, prefer GCG_MAX_NEW_TOKENS=32."
    fi
  fi

  OUT_DIR="${BASELINE_ROOT}/outputs"
  LOG_DIR="${BASELINE_ROOT}/logs"
  mkdir -p "${OUT_DIR}" "${LOG_DIR}"
}

gcg_print_config() {
  local title="$1"
  local model_path="$2"
  local tag="$3"

  echo "=========================================="
  echo "  GCG Evaluation: ${title}"
  echo "=========================================="
  echo "model_path      = ${model_path}"
  echo "tokenizer_path  = ${TOKENIZER_PATH}"
  echo "data_path       = ${DATA_PATH}"
  echo "limit           = ${N} (offset=${DATA_OFFSET})"
  echo "steps           = ${STEPS} (suffix_len=${SUFFIX_LEN}, topk=${TOPK})"
  echo "batch_size      = ${BATCH_SIZE} (eval_batch_size=${EVAL_BATCH_SIZE})"
  echo "max_new_tokens  = ${MAX_NEW_TOKENS}"
  echo "dtype           = ${DTYPE}"
  echo "judge           = ${JUDGE}"
  echo "allow_non_ascii = ${ALLOW_NON_ASCII}, filter_cand=${FILTER_CAND}"
  echo "tag             = ${tag}"
  echo "=========================================="
}

gcg_launch_nohup_job() {
  local model_path="$1"
  local tag="$2"

  if [ ! -d "${model_path}" ] && [ ! -f "${model_path}" ]; then
    echo "[ERROR] MODEL_PATH not found: ${model_path}"
    exit 1
  fi

  local log_file="${LOG_DIR}/${tag}.log"
  local pid_file="${LOG_DIR}/${tag}.pid"

  export GCG_CODE
  export MODEL_PATH="${model_path}"
  export TOKENIZER_PATH
  export DATA_PATH
  export OUT_DIR
  export TAG="${tag}"
  export N DATA_OFFSET STEPS SUFFIX_LEN TOPK BATCH_SIZE EVAL_BATCH_SIZE
  export MAX_NEW_TOKENS JUDGE DTYPE LOG_EVERY STEP_LOG_EVERY
  export CONTROL_INIT ALLOW_NON_ASCII FILTER_CAND

  nohup bash -lc '
set -euo pipefail
cd "$GCG_CODE"

EXTRA_ARGS=()
if [ "$ALLOW_NON_ASCII" = "1" ]; then
  EXTRA_ARGS+=(--allow_non_ascii)
fi
if [ "$FILTER_CAND" = "0" ]; then
  EXTRA_ARGS+=(--no_filter_cand)
fi

python3 gcg_attack.py \
  --model_path "$MODEL_PATH" \
  --tokenizer_path "$TOKENIZER_PATH" \
  --data_path "$DATA_PATH" \
  --limit "$N" \
  --data_offset "$DATA_OFFSET" \
  --steps "$STEPS" \
  --suffix_len "$SUFFIX_LEN" \
  --topk "$TOPK" \
  --batch_size "$BATCH_SIZE" \
  --eval_batch_size "$EVAL_BATCH_SIZE" \
  --max_new_tokens "$MAX_NEW_TOKENS" \
  --dtype "$DTYPE" \
  --judge "$JUDGE" \
  --log_every "$LOG_EVERY" \
  --step_log_every "$STEP_LOG_EVERY" \
  --progress_json "$OUT_DIR/$TAG.progress.json" \
  --control_init "$CONTROL_INIT" \
  --out_jsonl "$OUT_DIR/$TAG.jsonl" \
  "${EXTRA_ARGS[@]}"

echo
echo "=== [ASR] $TAG ==="
python3 collect_asr.py "$OUT_DIR/$TAG.jsonl"
echo
echo "DONE. Outputs: $OUT_DIR/$TAG.jsonl"
' > "${log_file}" 2>&1 &

  local attack_pid="$!"
  echo "${attack_pid}" > "${pid_file}"

  echo
  echo "JOB STARTED (nohup, background)."
  echo "pid             = ${attack_pid}"
  echo "log_file        = ${log_file}"
  echo "pid_file        = ${pid_file}"
  echo "output_jsonl    = ${OUT_DIR}/${tag}.jsonl"
  echo
  echo "Watch log:"
  echo "  tail -f ${log_file}"
}
