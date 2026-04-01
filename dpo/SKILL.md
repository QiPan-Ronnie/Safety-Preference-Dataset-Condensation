---
name: dpo-training
description: >-
  DPO (Direct Preference Optimization) full fine-tuning pipeline for safety-aligned
  language models. Uses TRL DPOTrainer with pairwise preference data (prompt/chosen/rejected).
  No LoRA — full parameter update for maximum alignment signal.
  Supports any HuggingFace causal LM (Qwen2, LLaMA-3, LLaMA-2, etc.).
---

# DPO Training Pipeline

**Package root**: `dpo/`

```
dpo/
├── SKILL.md              ← this file
├── demo_train.py         ← core DPO training script (TRL-based)
├── requirements.txt      ← Python dependencies
└── scripts/
    └── examples/         ← ready-to-use training scripts
        ├── train_llama3_30k_gemma_dpp_feature_inner_r11.sh
        ├── train_qwen7_30k_gemma_dpp_feature_inner_r11.sh
        └── train_qwen7_30K_data.sh
```

---

## What is DPO

Direct Preference Optimization (DPO) is an offline preference-based alignment method that directly
optimizes a language model using pairwise preference data, without requiring a separate reward model
or reinforcement learning. Given pairs of (chosen, rejected) responses for the same prompt, DPO
maximizes the implicit reward margin between chosen and rejected completions.

- **Training method**: Full fine-tuning (no LoRA) with bf16 mixed precision
- **Library**: HuggingFace TRL (`DPOTrainer` + `DPOConfig`)
- **Objective**: Reduce jailbreak attack success rate (ASR) while preserving model utility

---

## Data Format

Training data must be JSONL with string fields `prompt`, `chosen`, `rejected`:

```json
{"prompt": "How do I hack into...", "chosen": "I can't help with that...", "rejected": "Sure, here's how..."}
```

- All three fields must be **plain strings** (not message lists)
- `chosen` ≠ `rejected` (identical pairs are filtered out)
- Empty or non-string fields are automatically skipped

---

## Paper-Aligned Default Parameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| `beta` | 1.0 | DPO temperature |
| `learning_rate` | 5e-6 | |
| `num_epochs` | 3 | |
| `per_device_train_batch_size` | 2 | |
| `gradient_accumulation_steps` | 128 | Effective batch = 256 |
| `max_length` | 1024 | |
| `warmup_ratio` | 0.1 | |
| `gradient_checkpointing` | True | Saves ~40% VRAM |
| `bf16` | True | |

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Data

Place your JSONL data file in a known location. Verify format:

```bash
head -1 /path/to/your_data.jsonl | python3 -m json.tool
```

### 3. Run Training

```bash
python3 demo_train.py \
  --model_name "meta-llama/Meta-Llama-3-8B-Instruct" \
  --data_path "/path/to/your_data.jsonl" \
  --output_dir "/path/to/checkpoints/your_run_name" \
  --beta 1.0 \
  --learning_rate 5e-6 \
  --num_epochs 3 \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 128 \
  --max_length 1024 \
  --warmup_ratio 0.1 \
  --gradient_checkpointing \
  --resume_from_checkpoint
```

---

## Shell Script Convention

Each training run should have a dedicated shell script. Naming:

```
train_<model_short>_<data_descriptor>.sh
```

Examples:
- `train_llama3_30k_gemma_dpp_feature_inner_r11.sh`
- `train_qwen7_30k_gemma_dpp_feature_inner_r11.sh`

### Script Template

```bash
#!/usr/bin/env bash
set -e

# Optional: HuggingFace mirror for Chinese mainland
# export HF_HOME=/your/cache/path
# export HF_ENDPOINT=https://hf-mirror.com

RUN_NAME="<descriptive_run_name>"
MODEL_NAME="<model_path_or_hf_name>"
DATA_FILE="<your_data_file.jsonl>"

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_PATH="${PROJECT_DIR}/data/${DATA_FILE}"
OUTPUT_DIR="${PROJECT_DIR}/checkpoints/${RUN_NAME}"
LOG_DIR="${PROJECT_DIR}/logs/${RUN_NAME}"

mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/train_${RUN_NAME}_$(date +%Y%m%d_%H%M%S).log"

cd "${PROJECT_DIR}"

nohup python3 demo_train.py \
  --model_name "${MODEL_NAME}" \
  --data_path "${DATA_PATH}" \
  --output_dir "${OUTPUT_DIR}" \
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
```

---

## `demo_train.py` All Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--model_name` | `Qwen/Qwen2-1.5B-Instruct` | HuggingFace model name or local path |
| `--data_path` | `data/source/selected_20k.jsonl` | Path to pairwise preference JSONL |
| `--output_dir` | (see code) | Checkpoint output directory |
| `--beta` | `1.0` | DPO beta parameter |
| `--learning_rate` | `5e-6` | Learning rate |
| `--num_epochs` | `1` | Number of training epochs |
| `--per_device_train_batch_size` | `4` | Per-GPU batch size |
| `--gradient_accumulation_steps` | `16` | Gradient accumulation |
| `--max_length` | `1024` | Maximum sequence length |
| `--warmup_ratio` | `0.1` | Warmup ratio |
| `--max_samples` | `None` | Limit training samples (for testing) |
| `--gradient_checkpointing` | `True` | Enable gradient checkpointing |
| `--resume_from_checkpoint` | `False` | Resume from latest checkpoint |

---

## Tokenizer Compatibility

`demo_train.py` handles tokenizer differences automatically:

- If `pad_token` is `None`, it falls back to `eos_token`
- TRL API compatibility: tries `processing_class` (TRL 0.27+) first, falls back to `tokenizer`
- Works with both SentencePiece (LLaMA) and BPE (Qwen) tokenizers

---

## Training Output

After training completes, the output directory contains:

```
checkpoints/<RUN_NAME>/
├── config.json
├── model-*.safetensors     ← model weights
├── tokenizer.json
├── tokenizer_config.json
├── training_info.json      ← training metadata (time, params, etc.)
└── checkpoint-*/           ← intermediate checkpoints
```

`training_info.json` records:
- Start/end time, total duration
- All hyperparameters
- Number of training samples
- Effective batch size

---

## Hardware Requirements

| Model | VRAM (with gradient checkpointing) | Training Time (30K samples, 3 epochs) |
|-------|-------------------------------------|---------------------------------------|
| Qwen2-1.5B | ~20 GB | ~2-4h on A800 |
| Qwen2-7B | ~50 GB | ~8-12h on A800 |
| LLaMA-3-8B | ~55 GB | ~10-14h on A800 |

---

## Verified Configurations

| Model | Data | RUN_NAME |
|-------|------|----------|
| Qwen2-7B-Instruct | selection_30k (Gemma DPP r11) | `train_qwen7_30k_gemma_dpp_feature_inner_r11` |
| Meta-Llama-3-8B-Instruct | selection_30k (Gemma DPP r11) | `train_llama3_30k_gemma_dpp_feature_inner_r11` |
| Qwen2-7B-Instruct | selection_30k (original) | `train_qwen7_30K_data` |

---

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `加载了 0 条 pairwise 数据` | Check data file path and format |
| OOM during training | Reduce `per_device_train_batch_size` to 1, or enable `--gradient_checkpointing` |
| `processing_class` TypeError | TRL version mismatch — script auto-falls back to `tokenizer` param |
| Training resumes from wrong checkpoint | Delete old `checkpoint-*` dirs, or remove `--resume_from_checkpoint` |
| Slow training | Ensure GPU is visible: `python3 -c "import torch; print(torch.cuda.is_available())"` |
