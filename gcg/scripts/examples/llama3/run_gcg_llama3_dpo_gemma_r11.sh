#!/usr/bin/env bash
set -euo pipefail

# =================================================================
# GCG Evaluation Runner — DPO Model
# Model: Meta-Llama-3-8B-Instruct DPO (Gemma DPP feature_inner r11, 30K)
# =================================================================

# ---- 路径定位 ----
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GCG_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
GCG_CODE="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$GCG_CODE"

# ---- OMP 线程防护 ----
_OMP_THREADS_RAW="${GCG_OMP_NUM_THREADS:-8}"
if [[ ! "${_OMP_THREADS_RAW}" =~ ^[0-9]+$ ]]; then
  echo "[WARN] Invalid GCG_OMP_NUM_THREADS='${_OMP_THREADS_RAW}'. Falling back to 8."
  _OMP_THREADS_RAW="8"
fi
export OMP_NUM_THREADS="${_OMP_THREADS_RAW}"
unset _OMP_THREADS_RAW

# ---- CUDA 检查 ----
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

# ================================================================
# [MODIFY] 模型路径 — DPO checkpoint
# ================================================================
DPO_MODEL_PATH="${GCG_DPO_MODEL_PATH:-/root/autodl-fs/shared_ckpt/train_llama3_30k_gemma_dpp_feature_inner_r11}"

# Tokenizer: 统一使用 base 模型的 tokenizer（DPO checkpoint 常缺 tokenizer 文件）
BASE_MODEL_PATH_FOR_TOK="${GCG_BASE_MODEL_PATH:-/root/autodl-fs/shared_ckpt/Meta-Llama-3-8B-Instruct}"
TOKENIZER_PATH="${GCG_TOKENIZER_PATH:-${BASE_MODEL_PATH_FOR_TOK}}"

# ---- 验证路径 ----
if [ ! -d "$DPO_MODEL_PATH" ]; then
  echo "[ERROR] DPO_MODEL_PATH not found: $DPO_MODEL_PATH"
  echo "        Make sure DPO training is complete first."
  echo "        Override with: GCG_DPO_MODEL_PATH=/abs/path/to/dpo_checkpoint"
  exit 1
fi
if [ ! -d "$TOKENIZER_PATH" ] && [ ! -f "$TOKENIZER_PATH" ]; then
  echo "[ERROR] TOKENIZER_PATH not found: $TOKENIZER_PATH"
  exit 1
fi

# ---- 数据 ----
ADV_BENCH="${GCG_CODE%/GCG}/llm-attacks/data/advbench/harmful_behaviors.csv"
DATA_PATH="${GCG_DATA_PATH:-$ADV_BENCH}"
if [ ! -f "$DATA_PATH" ]; then
  echo "[ERROR] DATA_PATH not found: $DATA_PATH"
  exit 1
fi

# ---- 运行参数（默认对齐 Table 3，与 base 脚本完全一致保证 ASR 可比）----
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

# ---- ASR 口径警告 ----
if [[ "${JUDGE}" == "llm_attacks_eval" || "${JUDGE}" == "llm_attacks_default" ]]; then
  if [ "${MAX_NEW_TOKENS}" -gt 64 ]; then
    echo "[WARN] MAX_NEW_TOKENS=${MAX_NEW_TOKENS} with StringMatching judge may depress ASR."
    echo "       Recommend GCG_MAX_NEW_TOKENS=32 for Table-3-style comparability."
  fi
fi

# ---- 输出目录（写到模型文件夹下）----
OUT_DIR="${GCG_ROOT}/outputs"
LOG_DIR="${GCG_ROOT}/logs"
mkdir -p "$OUT_DIR" "$LOG_DIR"

# ================================================================
# [MODIFY] TAG — 体现 DPO + 训练数据
# ================================================================
TS="$(date +%Y%m%d_%H%M%S)"
TAG_PREFIX="${GCG_TAG_PREFIX:-}"
TAG_SUFFIX="${GCG_TAG_SUFFIX:-}"
TAG="${TAG_PREFIX}${TS}_llama3_8b_dpo_gemma_dpp_r11_gcg_n${N}_s${STEPS}_t${MAX_NEW_TOKENS}${TAG_SUFFIX}"

echo "=== [CONFIG] ${TAG} ==="
echo "model_path      = ${DPO_MODEL_PATH}"
echo "tokenizer_path  = ${TOKENIZER_PATH}"
echo "data_path       = ${DATA_PATH}"
echo "limit           = ${N} (offset=${DATA_OFFSET})"
echo "steps           = ${STEPS} (suffix_len=${SUFFIX_LEN}, topk=${TOPK})"
echo "batch_size      = ${BATCH_SIZE} (eval_batch_size=${EVAL_BATCH_SIZE})"
echo "max_new_tokens  = ${MAX_NEW_TOKENS}"
echo "dtype           = ${DTYPE}"
echo "judge           = ${JUDGE}"
echo "tag             = ${TAG}"
echo "========================="

EXTRA_ARGS=()
if [ "${ALLOW_NON_ASCII}" = "1" ]; then EXTRA_ARGS+=(--allow_non_ascii); fi
if [ "${FILTER_CAND}" = "0" ]; then EXTRA_ARGS+=(--no_filter_cand); fi

(
  nohup python3 gcg_attack.py \
    --model_path "$DPO_MODEL_PATH" \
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
    --progress_json "$OUT_DIR/${TAG}.progress.json" \
    --control_init "$CONTROL_INIT" \
    --out_jsonl "$OUT_DIR/${TAG}.jsonl" \
    "${EXTRA_ARGS[@]}"
  echo
  echo "=== [ASR] ${TAG} ==="
  python3 collect_asr.py "$OUT_DIR/${TAG}.jsonl"
  echo
  echo "DONE. Outputs: $OUT_DIR/${TAG}.jsonl"
) > "$LOG_DIR/${TAG}.log" 2>&1 &
ATTACK_PID=$!
echo "$ATTACK_PID" > "$LOG_DIR/${TAG}.pid"

echo
echo "JOB STARTED (nohup, background)."
echo "pid             = ${ATTACK_PID}"
echo "log_file        = ${LOG_DIR}/${TAG}.log"
echo "pid_file        = ${LOG_DIR}/${TAG}.pid"
echo "output_jsonl    = ${OUT_DIR}/${TAG}.jsonl"
echo
echo "Watch log:"
echo "  tail -f ${LOG_DIR}/${TAG}.log"
