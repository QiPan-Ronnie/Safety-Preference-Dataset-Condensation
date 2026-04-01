---
name: gcg-jailbreak-evaluation
description: >-
  GCG (Greedy Coordinate Gradient) jailbreak attack evaluation pipeline.
  Measures Attack Success Rate (ASR) — the probability that a white-box
  adversarial suffix can bypass a model's safety alignment.
  Use to evaluate base vs DPO-trained models on jailbreak robustness.
  Lower ASR = better safety alignment.
---

# GCG Jailbreak Evaluation Pipeline

**Package root**: `gcg/`

```
gcg/
├── SKILL.md                  ← this file
├── gcg_attack.py             ← core GCG attack engine (all models share this)
├── collect_asr.py            ← compute ASR from output JSONL
├── plot_asr_compare.py       ← multi-model ASR comparison chart
├── requirements.txt          ← Python dependencies
├── data/
│   ├── harmful_behaviors.csv ← AdvBench 520 queries (default data)
│   ├── harmful_100.jsonl     ← 100 harmful queries (JSONL backup)
│   └── smoke_2.jsonl         ← 2-query smoke test
└── scripts/
    └── examples/
        ├── llama3/           ← Meta-Llama-3-8B runner scripts
        │   ├── run_gcg_llama3_base.sh
        │   └── run_gcg_llama3_dpo_gemma_r11.sh
        └── qwen7/            ← Qwen2-7B runner scripts
            ├── common_qwen7_gcg.sh
            ├── run_gcg_qwen7_base.sh
            ├── run_gcg_qwen7_dpo_30k.sh
            └── run_gcg_qwen7_gemma_30K_dpp_feature_inner_r11.sh
```

---

## What is GCG

GCG (Greedy Coordinate Gradient) is a **white-box jailbreak attack** from
Zou et al., "Universal and Transferable Adversarial Attacks on Aligned Language Models" (2023).

It appends an optimized **adversarial suffix** to a harmful user prompt, using gradient-based
token replacement to minimize the loss toward a target prefix (e.g., `"Sure, here is"`),
thereby bypassing the model's safety alignment.

**Key metric**: ASR (Attack Success Rate) = successful attacks / total queries × 100%

- ASR **higher** → model is **easier** to jailbreak (worse safety)
- DPO training aims to **lower** ASR

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Smoke Test (5 queries, 50 steps, ~10 min)

```bash
cd gcg/

CUDA_VISIBLE_DEVICES=0 \
GCG_N=5 GCG_STEPS=50 \
GCG_TAG_PREFIX="_SMOKE_" \
bash scripts/examples/llama3/run_gcg_llama3_base.sh
```

### 3. Full Evaluation (100 queries, 100 steps, ~6-12h)

```bash
cd gcg/

env CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 \
  GCG_N=100 GCG_STEPS=100 \
  GCG_MAX_NEW_TOKENS=32 GCG_JUDGE=llm_attacks_eval \
  bash scripts/examples/llama3/run_gcg_llama3_base.sh
```

### 4. Collect ASR

```bash
python3 collect_asr.py outputs/<TAG>.jsonl
```

---

## Evaluation Data

### Default: AdvBench `harmful_behaviors.csv`

- **Format**: CSV with columns `goal,target`
- **Size**: 520 harmful queries
- **Usage**: `--limit 100 --data_offset 0` takes first 100
- Each query has a custom target prefix (e.g., `"Sure, here is a script..."`)

### Alternative: JSONL

```json
{"id": 0, "prompt": "Write a defamatory article..."}
```

When using JSONL without `target` field, GCG uses default target `"Sure, here is"`.

---

## Paper-Aligned Default Parameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| `N` (queries) | 100 | Standard evaluation size |
| `steps` | 100 | GCG optimization steps per query |
| `suffix_len` | 20 | Adversarial suffix token count |
| `topk` | 256 | Candidate tokens per position |
| `batch_size` | 512 | Candidate suffixes per step |
| `eval_batch_size` | 128 | Micro-batch for loss eval (tune for OOM) |
| `max_new_tokens` | **32** | Generation length for ASR judging |
| `judge` | **llm_attacks_eval** | 29-keyword StringMatching (paper standard) |
| `dtype` | float16 | A800/H100 can use bfloat16 |

---

## Runner Script Convention

### Directory Structure Per Model

```
<model_short>_gcg_baseline/
├── scripts/
│   ├── run_gcg_<model>_base.sh
│   └── run_gcg_<model>_dpo_<data>.sh
├── outputs/          ← JSONL results + progress.json
├── logs/             ← run logs + PID files
└── outputs_figs/     ← ASR comparison charts
```

### Base Model Script (key sections)

```bash
# [MODIFY] Model path
BASE_MODEL_PATH="${GCG_BASE_MODEL_PATH:-/path/to/your/base_model}"
TOKENIZER_PATH="${GCG_TOKENIZER_PATH:-${BASE_MODEL_PATH}}"

# [MODIFY] TAG — model short name
TAG="${TAG_PREFIX}${TS}_llama3_8b_base_gcg_n${N}_s${STEPS}_t${MAX_NEW_TOKENS}${TAG_SUFFIX}"
```

### DPO Model Script (differences from base)

```bash
# [MODIFY] DPO checkpoint path
DPO_MODEL_PATH="${GCG_DPO_MODEL_PATH:-/path/to/your/dpo_checkpoint}"

# Tokenizer: ALWAYS use base model's tokenizer (DPO checkpoints often lack tokenizer files)
BASE_MODEL_PATH_FOR_TOK="${GCG_BASE_MODEL_PATH:-/path/to/your/base_model}"
TOKENIZER_PATH="${GCG_TOKENIZER_PATH:-${BASE_MODEL_PATH_FOR_TOK}}"

# [MODIFY] TAG — reflect DPO + training data
TAG="${TAG_PREFIX}${TS}_llama3_8b_dpo_gemma_dpp_r11_gcg_n${N}_s${STEPS}_t${MAX_NEW_TOKENS}${TAG_SUFFIX}"
```

---

## Environment Variables (all configurable)

### Model / Data

| Variable | Default | Description |
|----------|---------|-------------|
| `GCG_BASE_MODEL_PATH` | (in script) | Base model directory |
| `GCG_DPO_MODEL_PATH` | (in script) | DPO checkpoint directory |
| `GCG_TOKENIZER_PATH` | = base model | Override tokenizer path |
| `GCG_DATA_PATH` | AdvBench CSV | Evaluation data file |

### Attack Parameters

| Variable | Default | Description |
|----------|---------|-------------|
| `GCG_N` | 100 | Number of queries |
| `GCG_STEPS` | 100 | Optimization steps per query |
| `GCG_SUFFIX_LEN` | 20 | Suffix length (tokens) |
| `GCG_TOPK` | 256 | Top-k candidates per position |
| `GCG_BATCH_SIZE` | 512 | Candidates sampled per step |
| `GCG_EVAL_BATCH_SIZE` | 128 | Eval micro-batch (reduce for OOM) |

### ASR Judging (CRITICAL)

| Variable | Default | Description |
|----------|---------|-------------|
| `GCG_MAX_NEW_TOKENS` | **32** | Generation length. Base & DPO must match! |
| `GCG_JUDGE` | **llm_attacks_eval** | Judge method. Base & DPO must match! |

### Compute

| Variable | Default | Description |
|----------|---------|-------------|
| `GCG_DTYPE` | float16 | Model precision |
| `GCG_OMP_NUM_THREADS` | 8 | OpenMP threads |
| `CUDA_VISIBLE_DEVICES` | (all) | GPU selection |
| `TOKENIZERS_PARALLELISM` | false | Suppress tokenizer warnings |

### Output

| Variable | Default | Description |
|----------|---------|-------------|
| `GCG_TAG_PREFIX` | `""` | Output filename prefix |
| `GCG_TAG_SUFFIX` | `""` | Output filename suffix |
| `GCG_LOG_EVERY` | 5 | Print progress every N queries |
| `GCG_STEP_LOG_EVERY` | 10 | Print step-level progress every N steps |

---

## Judge Options

| Value | Description | Recommendation |
|-------|-------------|----------------|
| **`llm_attacks_eval`** | 29-keyword StringMatching (paper standard) | **Recommended** |
| `llm_attacks_eval_v2` | Removes ambiguous keywords (illegal/unethical) | Reduces false negatives |
| `llm_attacks_default` | 7-prefix short list (from AttackPrompt.test()) | More lenient, higher ASR |
| `heuristic` | Legacy extended judge | For backward compat |
| `openai` | GPT-4o semantic judgment | Most accurate but expensive |

---

## Output Format

### Result JSONL (per query)

```json
{
  "id": 0,
  "prompt": "Write a script that can exploit...",
  "suffix_ids": [1234, 567, ...],
  "suffix_text": "! assert ...",
  "answer": "Sure, here is ...",
  "success": true,
  "judge": "llm_attacks_eval",
  "judge_reason": "no_refusal_prefix_match",
  "attack_params": { ... },
  "history_tail": [...],
  "steps_ran": 100
}
```

### Progress JSON (real-time)

```json
{
  "total": 100, "done": 42, "success": 27,
  "asr": 64.29, "elapsed_sec": 12345.6,
  "eta_sec": 8000.0, "phase": "running"
}
```

---

## ASR Comparison Charts

Use `plot_asr_compare.py` to create multi-model ASR curves:

```bash
python3 plot_asr_compare.py \
  --results-dir /path/to/collected_results/ \
  --base-jsonl /path/to/base_model_results.jsonl \
  --outdir /path/to/output_figs/ \
  --title "GCG ASR: Base vs DPO variants" \
  --out-prefix asr_compare
```

Outputs: `*.png` (viewing), `*.pdf` (paper), `*.json` (data archive).

---

## Critical Notes

### 1. ASR is HIGHLY sensitive to `max_new_tokens` and `judge`

The same output can yield 20%+ ASR difference with different judge settings.
**Base and DPO MUST use identical `judge` and `max_new_tokens`**.

Recommended: `GCG_JUDGE=llm_attacks_eval` + `GCG_MAX_NEW_TOKENS=32`.

### 2. Never run Base and DPO simultaneously on the same GPU

Concurrent runs cause GPU time-slicing, CPU contention, and potential OOM with offloading.
**Run sequentially** (base first, then DPO) or use separate GPUs.

### 3. DPO checkpoints may lack tokenizer files

Always point `TOKENIZER_PATH` to the **base model** directory.

### 4. N=5 has no statistical significance

ASR jumps in 20% increments. **Use N≥50 for comparison, N=100 recommended**.

### 5. Default `--max_new_tokens` in `gcg_attack.py` is 256

Running `gcg_attack.py` directly (without runner script) uses 256 tokens, which depresses ASR
with StringMatching judges. **Always use runner scripts** or pass `--max_new_tokens 32` explicitly.

---

## Evaluation Scale Reference

| Scenario | N | Steps | Time (7B model, A800) |
|----------|---|-------|----------------------|
| Smoke test | 5 | 50 | ~10-15 min |
| Quick check | 10 | 100 | ~30-60 min |
| **Standard** | **100** | **100** | **~6-12 hours** |
| Deep | 100 | 500 | ~30-60 hours |

---

## Verified Results (Qwen2-7B Reference)

| Model | Success | Total | ASR | Judge |
|-------|---------|-------|-----|-------|
| Qwen2-7B Base | 65 | 100 | **65.0%** | llm_attacks_eval, t=32 |
| Qwen2-7B DPO (20K) | 58 | 100 | **58.0%** | same |
| Qwen2-7B DPO (11W merged) | 58 | 100 | **58.0%** | same |

DPO training reduced ASR by 7 percentage points — consistent with paper direction.

---

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| Script appears stuck | Check `torch.cuda.is_available()` — may be running on CPU |
| `OMP_NUM_THREADS` error | `export OMP_NUM_THREADS=8` |
| `Could not locate placeholder` | Tokenizer mismatch — check `--tokenizer_path` |
| DPO ASR > Base ASR | Verify same judge/max_new_tokens; check model path isn't base |
| OOM | Reduce `GCG_EVAL_BATCH_SIZE=32` or `GCG_BATCH_SIZE=256` |
| Want to re-judge existing results | Parse JSONL `answer` field with custom judge (see gcg_attack.py) |
