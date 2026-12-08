#!/bin/bash
# Does competition/eval_model.py run in Halo's image as shipped, with nothing installed and no token?
# Runs INSIDE the image on a CPU machine (no GPU, no model weights): it checks everything short of loading the model.
# It expects /job/eval_model.py and /job/test_eval_model_adapter.py, and optionally ADAPTER=owner/repo/sub/folder
# (an adapter the job's token can read) to pull through the scorer's Hub path.
#
# Launch (Hugging Face Jobs, about two minutes on the smallest paid CPU machine):
#   hf jobs run -d --flavor cpu-upgrade --timeout 20m -s HF_TOKEN -e ADAPTER=OWNER/REPO/mix4-half/checkpoint-1873 \
#     public.ecr.aws/whitecircle/halo:hopper-1.3.0 bash -c 'mkdir -p /job && python -c "FETCH the three files to /job" && bash /job/halo_image_check.sh'
echo "== interpreter and libraries (nothing was installed)"
which python
python - <<'PY'
import sys
print("python", sys.version.split()[0], sys.executable)
for name in ("torch", "transformers", "huggingface_hub", "typing_extensions", "pyarrow", "PIL", "peft", "safetensors", "pandas", "datasets", "halo"):
    try:
        m = __import__(name)
        print("HAS", name, getattr(m, "__version__", "?"), getattr(m, "__file__", "") or "")
    except Exception as e:
        print("MISSING", name, type(e).__name__, str(e)[:160])
PY
echo "== Halo checkout in the image"
ls -d /workspace && ls /workspace | head -40
git -C /workspace log -1 --format='%H %cd' 2>&1 | head -2
ls -la /workspace/scripts/after_training/ 2>&1 | head -20
echo "== Halo's merge script (source)"
sed -n 1,400p /workspace/scripts/after_training/merge_peft_adapters.py
echo "== Halo's merge script --help, run the way the scorer runs it"
(cd /workspace && PYTHONPATH=/workspace python scripts/after_training/merge_peft_adapters.py --help 2>&1 | tail -30)
echo "== Halo's merge script --help with no PYTHONPATH"
(cd /workspace && env -u PYTHONPATH python scripts/after_training/merge_peft_adapters.py --help 2>&1 | tail -4)
echo "== scorer --help (last lines)"
python /job/eval_model.py --help | tail -8
echo "== the scorer's adapter-path test, in this image's Python"
python /job/test_eval_model_adapter.py --scorer /job/eval_model.py | tail -5
if [ -n "${ADAPTER:-}" ]; then
  echo "== the uploaded adapter through the scorer's Hub path (the merge is replaced by a stand-in that reports what it was given)"
  mkdir -p /job/standin/scripts/after_training /job/model_stub /job/work
  cat > /job/standin/scripts/after_training/merge_peft_adapters.py <<'PY'
import argparse, hashlib, json, os
ap = argparse.ArgumentParser()
ap.add_argument("--adapter_dir")
ap.add_argument("--output_dir")
a = ap.parse_args()
h = hashlib.sha256()
w = os.path.join(a.adapter_dir, "adapter_model.safetensors")
with open(w, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 24), b""):
        h.update(chunk)
cfg = json.load(open(os.path.join(a.adapter_dir, "adapter_config.json")))
print("STANDIN files", sorted(os.listdir(a.adapter_dir)))
print("STANDIN adapter sha256", h.hexdigest(), "bytes", os.path.getsize(w))
print("STANDIN base", cfg["base_model_name_or_path"], "| r", cfg.get("r"), "| alpha", cfg.get("lora_alpha"))
os.makedirs(a.output_dir)
PY
  HALO_ROOT=/job/standin python - <<'PY'
import importlib.util, os, time
spec = importlib.util.spec_from_file_location("scorer", "/job/eval_model.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
t = time.time()
out = m.merged_from_adapter("/job/model_stub", os.environ["ADAPTER"], "/job/work")
print("HUBPATH returned", out, "after %.0f s" % (time.time() - t), flush=True)
PY
fi
echo "== from here on there is no token"
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_HUB_TOKEN
python - <<'PY'
import collections, importlib.util, io, os, time
import huggingface_hub
print("a token is visible to the library:", bool(huggingface_hub.get_token()) if hasattr(huggingface_hub, "get_token") else "unknown")
spec = importlib.util.spec_from_file_location("scorer", "/job/eval_model.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
print("HALO ROOT found with the scorer outside a checkout:", m.halo_root())
t = time.time()
items = m.osworld_items("MMInstruction/OSWorld-G")
print("OSWORLD items with a box or polygon target: %d, fetched and read in %.0f s" % (len(items), time.time() - t))
print("OSWORLD target kinds", dict(collections.Counter(str(r["box_type"]) for r in items)))
from PIL import Image
img = Image.open(io.BytesIO(items[0]["image"]["bytes"])).convert("RGB")
print("OSWORLD first image", img.size, "| task:", items[0]["instruction"][:70])
from huggingface_hub import hf_hub_download
for name in ("config.json", "tokenizer_config.json"):
    try:
        p = hf_hub_download("google/gemma-4-26B-A4B-it", name)
        print("BASE MODEL %s downloads without a token: %d bytes" % (name, os.path.getsize(p)))
    except Exception as e:
        print("BASE MODEL %s does NOT download without a token: %s %s" % (name, type(e).__name__, str(e)[:200]))
PY
echo "CHECK DONE"
