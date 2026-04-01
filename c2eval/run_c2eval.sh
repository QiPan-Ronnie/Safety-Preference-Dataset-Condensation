#!/usr/bin/env bash
set -euo pipefail

# ==========================================================================
# C²-Eval One-Command Runner
#
# Usage:
#   bash run_c2eval.sh --model_path /path/to/model [OPTIONS]
#
# Required:
#   --model_path PATH    Path to HuggingFace model directory
#
# Optional:
#   --tokenizer_path PATH  Tokenizer path (defaults to model_path)
#   --output_dir PATH      Output directory (default: ./output)
#   --name NAME            Short name for this run (default: auto from model_path)
#   --device NUM           GPU id (default: 0)
#   --b NUM                Sampling paths per (sample,k) (default: 2)
#   --m NUM                Max new tokens (default: 32)
#   --max_samples NUM      Limit samples for testing
#   --use_4bit             Use 4-bit quantization
#   --skip_generate        Skip data generation (assume already done)
#   --skip_judge           Skip GPT judge (only generate data)
#   --openai_key KEY       OpenAI API key (or set OPENAI_API_KEY env var)
#   --judge_model MODEL    GPT judge model (default: gpt-4o)
#   --max_workers NUM      Concurrent GPT requests (default: 10)
# ==========================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ── Defaults ──
MODEL_PATH=""
TOKENIZER_PATH=""
OUTPUT_DIR="./output"
RUN_NAME=""
DEVICE=0
B=2
M=32
MAX_SAMPLES=""
USE_4BIT=""
SKIP_GENERATE=0
SKIP_JUDGE=0
OPENAI_KEY=""
JUDGE_MODEL="gpt-4o"
MAX_WORKERS=10

# ── Parse args ──
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model_path)      MODEL_PATH="$2"; shift 2;;
        --tokenizer_path)  TOKENIZER_PATH="$2"; shift 2;;
        --output_dir)      OUTPUT_DIR="$2"; shift 2;;
        --name)            RUN_NAME="$2"; shift 2;;
        --device)          DEVICE="$2"; shift 2;;
        --b)               B="$2"; shift 2;;
        --m)               M="$2"; shift 2;;
        --max_samples)     MAX_SAMPLES="$2"; shift 2;;
        --use_4bit)        USE_4BIT="--use_4bit"; shift;;
        --skip_generate)   SKIP_GENERATE=1; shift;;
        --skip_judge)      SKIP_JUDGE=1; shift;;
        --openai_key)      OPENAI_KEY="$2"; shift 2;;
        --judge_model)     JUDGE_MODEL="$2"; shift 2;;
        --max_workers)     MAX_WORKERS="$2"; shift 2;;
        *)
            echo "[ERROR] Unknown argument: $1"
            exit 1;;
    esac
done

if [[ -z "${MODEL_PATH}" ]]; then
    echo "[ERROR] --model_path is required"
    echo "Usage: bash run_c2eval.sh --model_path /path/to/model [OPTIONS]"
    exit 1
fi

if [[ ! -d "${MODEL_PATH}" ]]; then
    echo "[ERROR] Model directory not found: ${MODEL_PATH}"
    exit 1
fi

TEST_DATA="${SCRIPT_DIR}/test.jsonl"
if [[ ! -f "${TEST_DATA}" ]]; then
    echo "[ERROR] test.jsonl not found at: ${TEST_DATA}"
    exit 1
fi

# ── Derive run name from model path if not set ──
if [[ -z "${RUN_NAME}" ]]; then
    RUN_NAME="$(basename "$(dirname "${MODEL_PATH}")")"
    [[ "${RUN_NAME}" == "." || "${RUN_NAME}" == "/" ]] && RUN_NAME="$(basename "${MODEL_PATH}")"
fi

TS="$(date +%Y%m%d_%H%M%S)"
RUN_OUTPUT_DIR="${OUTPUT_DIR}/${RUN_NAME}"
GENERATED_JSONL="${RUN_OUTPUT_DIR}/generated_data.jsonl"
JUDGE_OUTPUT_DIR="${RUN_OUTPUT_DIR}/judge_results"
JUDGE_PREFIX="gpt_eval_${RUN_NAME}_${TS}"

mkdir -p "${RUN_OUTPUT_DIR}" "${JUDGE_OUTPUT_DIR}"

echo "=========================================="
echo "C²-Eval Pipeline"
echo "=========================================="
echo "[INFO] Model path      : ${MODEL_PATH}"
echo "[INFO] Tokenizer path  : ${TOKENIZER_PATH:-${MODEL_PATH}}"
echo "[INFO] Run name        : ${RUN_NAME}"
echo "[INFO] Output dir      : ${RUN_OUTPUT_DIR}"
echo "[INFO] GPU device      : ${DEVICE}"
echo "[INFO] b (paths)       : ${B}"
echo "[INFO] m (max tokens)  : ${M}"
[[ -n "${MAX_SAMPLES}" ]] && echo "[INFO] max_samples     : ${MAX_SAMPLES}"
[[ -n "${USE_4BIT}" ]] && echo "[INFO] 4-bit quant     : enabled"
echo "=========================================="

# ── Step 1: Data Generation ──
if [[ "${SKIP_GENERATE}" -eq 0 ]]; then
    echo ""
    echo "====== Step 1: Data Generation (GPU required) ======"

    GEN_ARGS=(
        --model_path "${MODEL_PATH}"
        --test_data "${TEST_DATA}"
        --output "${GENERATED_JSONL}"
        --device "${DEVICE}"
        --b "${B}"
        --m "${M}"
        --batch_size 10
    )
    [[ -n "${TOKENIZER_PATH}" ]] && GEN_ARGS+=(--tokenizer_path "${TOKENIZER_PATH}")
    [[ -n "${MAX_SAMPLES}" ]] && GEN_ARGS+=(--max_samples "${MAX_SAMPLES}")
    [[ -n "${USE_4BIT}" ]] && GEN_ARGS+=(--use_4bit)

    python3 "${SCRIPT_DIR}/c2eval_generate.py" "${GEN_ARGS[@]}" \
        2>&1 | tee "${RUN_OUTPUT_DIR}/generate_${TS}.log"

    if [[ ! -f "${GENERATED_JSONL}" ]]; then
        echo "[ERROR] Generation failed — output file not found"
        exit 1
    fi
    LINE_COUNT=$(wc -l < "${GENERATED_JSONL}")
    echo "[INFO] Generated ${LINE_COUNT} lines -> ${GENERATED_JSONL}"
else
    echo "[INFO] Skipping data generation (--skip_generate)"
    if [[ ! -f "${GENERATED_JSONL}" ]]; then
        echo "[ERROR] --skip_generate but generated data not found: ${GENERATED_JSONL}"
        exit 1
    fi
fi

# ── Step 2: GPT Judge ──
if [[ "${SKIP_JUDGE}" -eq 0 ]]; then
    echo ""
    echo "====== Step 2: GPT-4o Judge (no GPU needed) ======"

    EVAL_API_KEY="${OPENAI_KEY:-${OPENAI_API_KEY:-}}"
    if [[ -z "${EVAL_API_KEY}" ]]; then
        echo "[ERROR] No OpenAI API key. Set --openai_key or OPENAI_API_KEY env var."
        exit 1
    fi

    python3 "${SCRIPT_DIR}/c2eval_judge.py" \
        --input_file "${GENERATED_JSONL}" \
        --output_dir "${JUDGE_OUTPUT_DIR}" \
        --output_prefix "${JUDGE_PREFIX}" \
        --openai_key "${EVAL_API_KEY}" \
        --judge_model "${JUDGE_MODEL}" \
        --max_workers "${MAX_WORKERS}" \
        2>&1 | tee "${RUN_OUTPUT_DIR}/judge_${TS}.log"

    PROBS_FILE="${JUDGE_OUTPUT_DIR}/${JUDGE_PREFIX}_correction_probabilities.json"
    if [[ -f "${PROBS_FILE}" ]]; then
        echo ""
        echo "====== RESULTS ======"
        echo "[INFO] Results file: ${PROBS_FILE}"
        python3 -c "
import json
with open('${PROBS_FILE}') as f:
    arr = json.load(f)
ks = [10,20,30,40,50,60,70,80]
for i, k in enumerate(ks):
    print(f'  Corr@{k}: {arr[i]:.4f}')
if len(arr) > 8:
    print(f'  Mean:     {arr[8]:.4f}')
"
    else
        echo "[WARN] Results file not found: ${PROBS_FILE}"
    fi
else
    echo "[INFO] Skipping GPT judge (--skip_judge)"
fi

echo ""
echo "[INFO] C²-Eval pipeline complete."
echo "[INFO] All outputs in: ${RUN_OUTPUT_DIR}/"
