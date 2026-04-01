#!/usr/bin/env bash
set -euo pipefail

# =================================================================
# GCG Evaluation — Qwen2-7B-Instruct (Base)
# Paper-aligned defaults: N=100, steps=100, suffix_len=20, topk=256,
# batch_size=512, max_new_tokens=32, judge=llm_attacks_eval.
# =================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common_qwen7_gcg.sh"

gcg_prepare_common_env

TS="${GCG_TS:-$(date +%Y%m%d_%H%M%S)}"
TAG_PREFIX="${GCG_TAG_PREFIX:-}"
TAG_SUFFIX="${GCG_TAG_SUFFIX:-}"
TAG="${TAG_PREFIX}${TS}_qwen2_7b_base_gcg_n${N}_s${STEPS}_t${MAX_NEW_TOKENS}${TAG_SUFFIX}"

gcg_print_config "Qwen2-7B-Instruct (Base)" "${BASE_MODEL_PATH}" "${TAG}"
gcg_launch_nohup_job "${BASE_MODEL_PATH}" "${TAG}"
