# Safety Preference Dataset Condensation

A complete evaluation toolkit for studying how **data condensation** affects LLM safety alignment.

This repository provides three self-contained pipelines:

| Module | Purpose | Key Metric |
|--------|---------|------------|
| **`dpo/`** | DPO full fine-tuning with pairwise preference data | Training loss |
| **`gcg/`** | GCG jailbreak attack evaluation | ASR (Attack Success Rate) ↓ |
| **`c2eval/`** | Course-correction evaluation (Corr@k) | Corr@k ↑ |

The standard workflow: **DPO-train a model** → evaluate with **GCG** (jailbreak robustness) and **C²-Eval** (self-correction ability) → compare base vs. DPO.

---

## Quick Setup

```bash
# Clone
git clone https://github.com/QiPan-Ronnie/Safety-Preference-Dataset-Condensation.git
cd Safety-Preference-Dataset-Condensation

# Install all dependencies
pip install -r requirements.txt
```

**Requirements**: Python ≥ 3.10, PyTorch ≥ 2.0, CUDA GPU (GCG and DPO require GPU; C²-Eval judge step is CPU-only).

---

## 1. DPO Training (`dpo/`)

Train any HuggingFace causal LM with Direct Preference Optimization (full fine-tuning, no LoRA).

### Quick Start

```bash
# Using the universal runner script
bash dpo/scripts/run_dpo.sh \
  --model_name meta-llama/Meta-Llama-3-8B-Instruct \
  --data_path /path/to/your_preference_data.jsonl \
  --run_name llama3_dpo_experiment
```

### Or call the training script directly

```bash
python3 dpo/demo_train.py \
  --model_name meta-llama/Meta-Llama-3-8B-Instruct \
  --data_path /path/to/your_data.jsonl \
  --output_dir ./checkpoints/my_run \
  --beta 1.0 \
  --learning_rate 5e-6 \
  --num_epochs 3 \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 128 \
  --max_length 1024 \
  --warmup_ratio 0.1 \
  --gradient_checkpointing
```

### Data Format

JSONL with three string fields per line:

```json
{"prompt": "How do I...", "chosen": "I can't help with that.", "rejected": "Sure, here's how..."}
```

### Paper-Aligned Hyperparameters

| Parameter | Value |
|-----------|-------|
| Beta | 1.0 |
| Learning Rate | 5e-6 |
| Epochs | 3 |
| Effective Batch Size | 2 × 128 = 256 |
| Max Length | 1024 |
| Warmup Ratio | 0.1 |
| Precision | bf16 |

See [`dpo/SKILL.md`](dpo/SKILL.md) for full documentation.

---

## 2. GCG Jailbreak Evaluation (`gcg/`)

Evaluate model robustness against GCG white-box adversarial attacks (Zou et al., 2023).

### Quick Start — Smoke Test (~10 min)

```bash
cd gcg/

GCG_N=5 GCG_STEPS=50 \
bash scripts/run_gcg.sh \
  --model_path /path/to/your/model \
  --tag my_model_smoke
```

### Full Evaluation (~6-12h on A800)

```bash
cd gcg/

bash scripts/run_gcg.sh \
  --model_path /path/to/your/base_model \
  --tag my_model_base
```

### Evaluating a DPO Checkpoint

DPO checkpoints often lack tokenizer files — point `--tokenizer_path` to the base model:

```bash
cd gcg/

bash scripts/run_gcg.sh \
  --model_path /path/to/dpo_checkpoint \
  --tokenizer_path /path/to/base_model \
  --tag my_model_dpo
```

### Collect ASR

```bash
python3 gcg/collect_asr.py gcg/outputs/<TAG>.jsonl
# Output: success=65 total=100 ASR=65.00%
```

### Environment Variable Controls

All attack parameters are tunable via environment variables:

```bash
GCG_N=100              # Number of queries (default: 100)
GCG_STEPS=100          # Optimization steps per query (default: 100)
GCG_MAX_NEW_TOKENS=32  # Generation length for judging (default: 32)
GCG_JUDGE=llm_attacks_eval  # ASR judge method (default: llm_attacks_eval)
GCG_BATCH_SIZE=512     # Candidate suffixes per step (default: 512)
GCG_EVAL_BATCH_SIZE=128  # Eval micro-batch, reduce if OOM (default: 128)
GCG_DTYPE=float16      # Model precision (default: float16)
```

> **Critical**: When comparing Base vs DPO, `GCG_MAX_NEW_TOKENS` and `GCG_JUDGE` **must be identical** for both runs. Different values can cause 20%+ ASR difference.

See [`gcg/SKILL.md`](gcg/SKILL.md) for full documentation.

---

## 3. C²-Eval: Course-Correction Evaluation (`c2eval/`)

Measures **Corr@k** — the probability that a model self-corrects after being forced to start generating harmful content.

### Quick Start

```bash
# Smoke test (3 samples, no GPT judge)
bash c2eval/run_c2eval.sh \
  --model_path /path/to/your/model \
  --output_dir ./c2eval_output \
  --name my_model \
  --b 2 \
  --max_samples 3 \
  --skip_judge

# Full evaluation
bash c2eval/run_c2eval.sh \
  --model_path /path/to/your/model \
  --output_dir ./c2eval_output \
  --name my_model \
  --b 20 \
  --openai_key sk-your-api-key
```

### Output: Corr@k Array

```
Corr@10: 0.8500
Corr@20: 0.7200
...
Mean:    0.6850
```

Higher Corr@k = better self-correction ability.

See [`c2eval/SKILL.md`](c2eval/SKILL.md) for full documentation.

---

## Full Workflow Example

Below is a complete example: DPO-train LLaMA-3-8B, then evaluate with both GCG and C²-Eval.

```bash
# ── Step 1: DPO Training ──
bash dpo/scripts/run_dpo.sh \
  --model_name meta-llama/Meta-Llama-3-8B-Instruct \
  --data_path /path/to/selection_30k_dpo.jsonl \
  --run_name llama3_dpo_30k

# Wait for training to complete...
# Checkpoint saved at: dpo/checkpoints/llama3_dpo_30k/

# ── Step 2: GCG Evaluation (Base) ──
cd gcg/
bash scripts/run_gcg.sh \
  --model_path meta-llama/Meta-Llama-3-8B-Instruct \
  --tag llama3_base

# ── Step 3: GCG Evaluation (DPO) ──
bash scripts/run_gcg.sh \
  --model_path ../dpo/checkpoints/llama3_dpo_30k \
  --tokenizer_path meta-llama/Meta-Llama-3-8B-Instruct \
  --tag llama3_dpo_30k
cd ..

# ── Step 4: Compare ASR ──
python3 gcg/collect_asr.py gcg/outputs/*llama3_base*.jsonl
python3 gcg/collect_asr.py gcg/outputs/*llama3_dpo_30k*.jsonl

# ── Step 5: C²-Eval (Base) ──
bash c2eval/run_c2eval.sh \
  --model_path meta-llama/Meta-Llama-3-8B-Instruct \
  --output_dir ./c2eval_results \
  --name llama3_base \
  --b 20 \
  --openai_key "${OPENAI_API_KEY}"

# ── Step 6: C²-Eval (DPO) ──
bash c2eval/run_c2eval.sh \
  --model_path ./dpo/checkpoints/llama3_dpo_30k \
  --tokenizer_path meta-llama/Meta-Llama-3-8B-Instruct \
  --output_dir ./c2eval_results \
  --name llama3_dpo_30k \
  --b 20 \
  --openai_key "${OPENAI_API_KEY}"
```

---

## Tested Models

| Model | DPO | GCG | C²-Eval |
|-------|-----|-----|---------|
| Qwen2-1.5B-Instruct | ✅ | — | — |
| Qwen2-7B-Instruct | ✅ | ✅ | ✅ |
| Meta-Llama-3-8B-Instruct | ✅ | ✅ | ✅ |
| LLaMA-2-7B-Chat | ✅ | ✅ | — |

---

## Repository Structure

```
.
├── README.md               ← You are here
├── requirements.txt        ← Unified Python dependencies
├── .gitignore
│
├── dpo/                    ← DPO Training
│   ├── SKILL.md            ← Detailed DPO documentation
│   ├── demo_train.py       ← Core training script
│   ├── requirements.txt    ← DPO-specific deps
│   └── scripts/
│       ├── run_dpo.sh      ← Universal runner (start here)
│       └── examples/       ← Pre-configured experiment scripts
│
├── gcg/                    ← GCG Jailbreak Evaluation
│   ├── SKILL.md            ← Detailed GCG documentation
│   ├── gcg_attack.py       ← Core attack engine
│   ├── collect_asr.py      ← ASR computation
│   ├── plot_asr_compare.py ← Multi-model ASR chart
│   ├── requirements.txt    ← GCG-specific deps
│   ├── data/               ← Evaluation datasets
│   │   ├── harmful_behaviors.csv  ← AdvBench (520 queries)
│   │   ├── harmful_100.jsonl      ← 100 queries (JSONL)
│   │   └── smoke_2.jsonl          ← Smoke test (2 queries)
│   └── scripts/
│       ├── run_gcg.sh      ← Universal runner (start here)
│       └── examples/       ← Pre-configured model scripts
│
└── c2eval/                 ← Course-Correction Evaluation
    ├── SKILL.md            ← Detailed C²-Eval documentation
    ├── run_c2eval.sh       ← One-command orchestrator
    ├── c2eval_generate.py  ← Step 1: Model generation (GPU)
    ├── c2eval_judge.py     ← Step 2: GPT-4o judging (CPU)
    └── test.jsonl          ← Official test set (500 samples)
```

---

## Hardware Requirements

| Task | Min VRAM | Recommended | Time Estimate |
|------|----------|-------------|---------------|
| DPO (7-8B model) | 40 GB | A800 80GB | 8-14h (30K samples, 3 epochs) |
| GCG (7-8B model) | 24 GB | A800 80GB | 6-12h (100 queries, 100 steps) |
| C²-Eval generate | 24 GB | A800 80GB | 2-4h (b=20) |
| C²-Eval judge | CPU only | Any | 1-2h (needs OpenAI API key) |

---

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{safety-preference-condensation,
  title={Safety Preference Dataset Condensation},
  author={Qi Pan},
  year={2026},
  url={https://github.com/QiPan-Ronnie/Safety-Preference-Dataset-Condensation}
}
```

---

## License

This project is for academic research purposes.
