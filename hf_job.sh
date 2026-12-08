#!/bin/bash
# Runs inside Halo's image on Hugging Face Jobs. Same steps as modal_train.py:train.
# env: DATA (file name in the data repo), RUN (run name), NGPU, EPOCHS, LR, MAX_STEPS (0 = full run),
#      DATA_REPO (private dataset repo with the config, this script and the data), OUT_REPO (private model repo).
set -e
export PYTHONPATH=/workspace CUDA_DEVICE_MAX_CONNECTIONS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HALO_IN_CONTAINER=1 HF_HOME=/tmp/hf TMPDIR=/tmp
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
pip install -q --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0' 'huggingface_hub>=1.0'
mkdir -p /job/data /job/out
python - <<'PY'
import os
from huggingface_hub import hf_hub_download
repo = os.environ["DATA_REPO"]
for name, dest in (("gemma4-26b-lora-ep8.yaml", "/job/config.yaml"), (os.environ["DATA"], "/job/data/" + os.environ["DATA"])):
    p = hf_hub_download(repo, name, repo_type="dataset")
    open(dest, "wb").write(open(p, "rb").read())
cfg = open("/job/config.yaml", encoding="utf-8").read()
assert "- ./data/train_mix_plus_written.jsonl" in cfg and "output_dir: checkpoints/gemma-4-26b-a4b-arena-lora" in cfg
assert "num_train_epochs: 3.0" in cfg and "learning_rate: 1.0e-04" in cfg
cfg = cfg.replace("- ./data/train_mix_plus_written.jsonl", "- /job/data/" + os.environ["DATA"])
cfg = cfg.replace("output_dir: checkpoints/gemma-4-26b-a4b-arena-lora", "output_dir: /job/out/" + os.environ["RUN"])
cfg = cfg.replace("num_train_epochs: 3.0", "num_train_epochs: " + os.environ["EPOCHS"])
cfg = cfg.replace("learning_rate: 1.0e-04", "learning_rate: " + os.environ["LR"])
open("/job/run.yaml", "w", encoding="utf-8").write(cfg)
print("CONFIG READY", os.environ["DATA"], os.environ["EPOCHS"], os.environ["LR"], flush=True)
PY
if [ "${IMAGES:-0}" = "1" ]; then
python - <<'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download(os.environ["DATA_REPO"], repo_type="dataset", local_dir="/job", allow_patterns=["screens/*", "screens2/*", "recorded/*", "jedi/*", "screens3/*"])
print("IMAGES READY", {d: len(os.listdir("/job/" + d)) for d in ("screens", "screens2", "recorded", "jedi", "screens3") if os.path.isdir("/job/" + d)}, flush=True)
PY
fi
if [ "${IMAGE_TOKENS:-0}" != "0" ]; then
python - <<'PY'
import json, os
from huggingface_hub import snapshot_download
d = snapshot_download("google/gemma-4-26B-A4B-it", local_dir="/job/model")
p = os.path.join(d, "processor_config.json")
c = json.load(open(p))
n = int(os.environ["IMAGE_TOKENS"])
c["image_seq_length"] = n
c["image_processor"]["max_soft_tokens"] = n
c["image_processor"]["image_seq_length"] = n
json.dump(c, open(p, "w"), indent=2)
print("MODEL READY at /job/model with", n, "image tokens", flush=True)
PY
fi
cd /workspace
EXTRA=""
if [ "${MAX_STEPS:-0}" != "0" ]; then EXTRA="--max_steps=$MAX_STEPS --save_strategy=no --eval_strategy=no"; fi
EXTRA="$EXTRA ${EXTRA_ARGS:-}"
START=$(date +%s)
echo "RUN: halo launch sft /job/run.yaml -n $NGPU $EXTRA"
halo launch sft /job/run.yaml -n "$NGPU" $EXTRA
echo "EXIT 0 after $(( $(date +%s) - START )) s on $NGPU GPUs"
if [ "${MAX_STEPS:-0}" = "0" ]; then
  python - <<'PY'
import os
from huggingface_hub import HfApi
api = HfApi()
api.create_repo(os.environ["OUT_REPO"], private=True, exist_ok=True)
api.upload_folder(folder_path="/job/out/" + os.environ["RUN"], repo_id=os.environ["OUT_REPO"], path_in_repo=os.environ["RUN"],
                  ignore_patterns=["checkpoint-*/optimizer*", "checkpoint-*/scheduler*", "checkpoint-*/rng_state*"])
print("UPLOADED", os.environ["OUT_REPO"], os.environ["RUN"], flush=True)
PY
fi
