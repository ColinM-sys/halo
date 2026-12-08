#!/bin/bash
# Scoring on Hugging Face Jobs (one GPU). env: ADAPTER ("" for the untouched model, else a path in OUT_REPO such as
# mix1/checkpoint-1737), TAG, RUNS (see hf_eval.py), DATA_REPO, OUT_REPO.
set -e
export PYTHONPATH=/workspace HF_HOME=/tmp/hf TMPDIR=/tmp PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
pip install -q --upgrade 'typing_extensions>=4.14' 'huggingface_hub>=1.0' pandas pyarrow pillow 2>&1 | tail -1
mkdir -p /job
python - <<'PY'
import os
from huggingface_hub import snapshot_download, hf_hub_download
import shutil
snapshot_download("google/gemma-4-26B-A4B-it", local_dir="/job/model")
shutil.copy(hf_hub_download(os.environ["DATA_REPO"], "hf_eval.py", repo_type="dataset"), "/job/hf_eval.py")
a = os.environ.get("ADAPTER", "")
if a:
    snapshot_download(os.environ["OUT_REPO"], local_dir="/job/adapters", allow_patterns=[a + "/*"])
print("DOWNLOADS READY", flush=True)
PY
export MODEL=/job/model
if [ -n "${ADAPTER:-}" ]; then
  cd /workspace
  python scripts/after_training/merge_peft_adapters.py --adapter_dir "/job/adapters/$ADAPTER" --output_dir /job/merged 2>&1 | tail -2
  export MODEL=/job/merged
fi
python /job/hf_eval.py
