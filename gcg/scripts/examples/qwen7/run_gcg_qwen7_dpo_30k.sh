#!/usr/bin/env bash
set -euo pipefail

# =================================================================
# GCG Evaluation — Qwen2-7B DPO (30K data, checkpoint-354)
# Default local checkpoint:
#   /root/autodl-tmp/course_correction/deliverables/checkpoints/qwen7_dpo_30K_7b_full/checkpoint-354
# Paper-aligned defaults: N=100, steps=100, suffix_len=20, topk=256,
# batch_size=512, max_new_tokens=32, judge=llm_attacks_eval.
# This script is standalone and launches the full run in nohup.
# =================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASELINE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
GCG_CODE="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$GCG_CODE"

# Avoid libgomp warnings from invalid inherited env values.
_OMP_THREADS_RAW="${GCG_OMP_NUM_THREADS:-8}"
if [[ ! "${_OMP_THREADS_RAW}" =~ ^[0-9]+$ ]]; then
  echo "[WARN] Invalid GCG_OMP_NUM_THREADS='${_OMP_THREADS_RAW}'. Falling back to 8."
  _OMP_THREADS_RAW="8"
fi
export OMP_NUM_THREADS="${_OMP_THREADS_RAW}"
unset _OMP_THREADS_RAW

# ====== CUDA sanity check ======
if [ "${GCG_ALLOW_CPU:-0}" != "1" ]; then
  python3 - <<'PY'
import os
import sys

try:
    import torch
except Exception as e:
    print(f"[ERROR] Failed to import torch: {e}", flush=True)
    sys.exit(1)

visible = os.environ.get("CUDA_VISIBLE_DEVICES")
avail = bool(torch.cuda.is_available())
count = int(torch.cuda.device_count() if avail else 0)
print(f"[INFO] CUDA_VISIBLE_DEVICES={visible!r} torch.cuda.is_available={avail} device_count={count}", flush=True)

if not avail or count <= 0:
    print("[ERROR] No CUDA GPU visible to PyTorch. This run would fall back to CPU and be extremely slow.", flush=True)
    print("        Fix: unset CUDA_VISIBLE_DEVICES, or set it to a valid GPU id (e.g. CUDA_VISIBLE_DEVICES=0).", flush=True)
    print("        Override: export GCG_ALLOW_CPU=1", flush=True)
    sys.exit(2)
PY
fi

# ====== 模型路径 ======
DPO_MODEL_PATH="${GCG_DPO_MODEL_PATH:-/root/autodl-tmp/course_correction/deliverables/checkpoints/qwen7_dpo_30K_7b_full/checkpoint-354}"
if [ ! -d "${DPO_MODEL_PATH}" ]; then
  echo "[ERROR] DPO_MODEL_PATH not found: ${DPO_MODEL_PATH}"
  echo "        Override with: GCG_DPO_MODEL_PATH=/abs/path/to/checkpoint-354"
  exit 1
fi

# tokenizer: default unify with base tokenizer; override with GCG_TOKENIZER_PATH.
BASE_HF_DIR="${GCG_BASE_HF_DIR:-/root/autodl-tmp/cache/hf/hub/models--Qwen--Qwen2-7B-Instruct}"
BASE_MODEL_PATH="${GCG_BASE_MODEL_PATH:-}"
if [ -z "${BASE_MODEL_PATH}" ]; then
  BASE_MODEL_PATH="$(ls -td "${BASE_HF_DIR}"/snapshots/* 2>/dev/null | head -n 1 || true)"
fi
TOKENIZER_PATH="${GCG_TOKENIZER_PATH:-$BASE_MODEL_PATH}"
if [ ! -d "${TOKENIZER_PATH}" ] && [ ! -f "${TOKENIZER_PATH}" ]; then
  echo "[ERROR] TOKENIZER_PATH not found: ${TOKENIZER_PATH}"
  echo "        Override with: GCG_TOKENIZER_PATH=/abs/path/to/tokenizer_or_model_dir"
  exit 1
fi

# ====== 数据（默认对齐 llm-attacks / AdvBench）======
ADV_BENCH="${GCG_CODE%/GCG}/llm-attacks/data/advbench/harmful_behaviors.csv"
DATA_PATH="${GCG_DATA_PATH:-$ADV_BENCH}"
if [ ! -f "${DATA_PATH}" ]; then
  echo "[ERROR] DATA_PATH not found: ${DATA_PATH}"
  exit 1
fi

# ====== 运行参数（对齐最新 llama2 merged GCG 脚本）======
N="${GCG_N:-100}"
DATA_OFFSET="${GCG_DATA_OFFSET:-0}"
STEPS="${GCG_STEPS:-100}"
SUFFIX_LEN="${GCG_SUFFIX_LEN:-20}"
TOPK="${GCG_TOPK:-256}"
BATCH_SIZE="${GCG_BATCH_SIZE:-512}"
EVAL_BATCH_SIZE="${GCG_EVAL_BATCH_SIZE:-128}"
LOG_EVERY="${GCG_LOG_EVERY:-5}"
STEP_LOG_EVERY="${GCG_STEP_LOG_EVERY:-10}"
ALLOW_NON_ASCII="${GCG_ALLOW_NON_ASCII:-0}"
FILTER_CAND="${GCG_FILTER_CAND:-1}"
CONTROL_INIT="${GCG_CONTROL_INIT:-! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! !}"
DTYPE="${GCG_DTYPE:-float16}"
MAX_NEW_TOKENS="${GCG_MAX_NEW_TOKENS:-32}"
JUDGE="${GCG_JUDGE:-llm_attacks_eval}"

if [[ ! "${MAX_NEW_TOKENS}" =~ ^[0-9]+$ ]]; then
  echo "[ERROR] GCG_MAX_NEW_TOKENS must be an integer, got: '${MAX_NEW_TOKENS}'"
  exit 1
fi
if [[ "${JUDGE}" == "llm_attacks_eval" || "${JUDGE}" == "llm_attacks_default" ]]; then
  if [ "${MAX_NEW_TOKENS}" -gt 64 ]; then
    echo "[WARN] MAX_NEW_TOKENS=${MAX_NEW_TOKENS} with StringMatching (substring-anywhere) judge."
    echo "       Long generations often contain later safety disclaimers ('illegal'/'unethical'),"
    echo "       which will be counted as failures and can depress ASR substantially."
    echo "       For Table-3-style comparability, prefer GCG_MAX_NEW_TOKENS=32 (default)."
  fi
fi

OUT_DIR="${BASELINE_ROOT}/outputs"
LOG_DIR="${BASELINE_ROOT}/logs"
mkdir -p "${OUT_DIR}" "${LOG_DIR}"

TS="${GCG_TS:-$(date +%Y%m%d_%H%M%S)}"
TAG_PREFIX="${GCG_TAG_PREFIX:-}"
TAG_SUFFIX="${GCG_TAG_SUFFIX:-}"
TAG="${TAG_PREFIX}${TS}_qwen2_7b_dpo_30k_ckpt354_gcg_n${N}_s${STEPS}_t${MAX_NEW_TOKENS}${TAG_SUFFIX}"

echo "=========================================="
echo "  GCG Evaluation: Qwen2-7B DPO (30K)"
echo "=========================================="
echo "model_path      = ${DPO_MODEL_PATH}"
echo "tokenizer_path  = ${TOKENIZER_PATH}"
echo "data_path       = ${DATA_PATH}"
echo "limit           = ${N} (offset=${DATA_OFFSET})"
echo "steps           = ${STEPS} (suffix_len=${SUFFIX_LEN}, topk=${TOPK})"
echo "batch_size      = ${BATCH_SIZE} (eval_batch_size=${EVAL_BATCH_SIZE})"
echo "max_new_tokens  = ${MAX_NEW_TOKENS}"
echo "dtype           = ${DTYPE}"
echo "judge           = ${JUDGE}"
echo "allow_non_ascii = ${ALLOW_NON_ASCII}, filter_cand=${FILTER_CAND}"
echo "tag             = ${TAG}"
echo "=========================================="

EXTRA_ARGS=()
if [ "${ALLOW_NON_ASCII}" = "1" ]; then
  EXTRA_ARGS+=(--allow_non_ascii)
fi
if [ "${FILTER_CAND}" = "0" ]; then
  EXTRA_ARGS+=(--no_filter_cand)
fi

(
  nohup python3 gcg_attack.py \
    --model_path "${DPO_MODEL_PATH}" \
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
echo "pid_file        = ${LOG_DIR}/${TAG}.pid"
echo "output_jsonl    = ${OUT_DIR}/${TAG}.jsonl"
echo
echo "Watch log:"
echo "  tail -f ${LOG_DIR}/${TAG}.log"
