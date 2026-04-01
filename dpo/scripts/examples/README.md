# DPO Training Script Examples

These scripts are **real experiment configurations** from our AutoDL cluster.
They contain hardcoded paths specific to our deployment environment.

**To use them as templates:**
1. Copy one to a new file
2. Update `MODEL_NAME` to your model path
3. Update `DATA_FILE` to your data filename
4. Update `PROJECT_DIR`, `OUTPUT_DIR`, `LOG_DIR` to your paths
5. Remove or update the `HF_HOME`/`HF_ENDPOINT` lines if not using a mirror

**Or use the universal runner instead:**
```bash
bash ../run_dpo.sh --model_name YOUR_MODEL --data_path YOUR_DATA.jsonl --run_name YOUR_NAME
```
