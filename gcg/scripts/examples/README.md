# GCG Evaluation Script Examples

These scripts are **real experiment configurations** from our AutoDL cluster.
They contain hardcoded model paths specific to our deployment environment.

**To use them as templates:**
1. Copy a base/DPO script pair to a new directory for your model
2. Update model paths (`BASE_MODEL_PATH`, `DPO_MODEL_PATH`, `TOKENIZER_PATH`)
3. All attack parameters can be overridden via `GCG_*` environment variables

**Or use the universal runner instead:**
```bash
# Base model
bash ../run_gcg.sh --model_path /path/to/your/model --tag my_model_base

# DPO model (with separate tokenizer)
bash ../run_gcg.sh --model_path /path/to/dpo_ckpt --tokenizer_path /path/to/base --tag my_model_dpo
```
