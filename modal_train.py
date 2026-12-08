"""Run configs/gemma4-26b-lora-ep8.yaml on Modal (8 x H100, Halo's prebuilt image). After Halo's Modal guide
(https://whitecircle.com/halo/docs/modal.md, 2026-12-03).

Smoke test (5 steps, nothing saved):   modal run modal_train.py --max-steps 5
Full run (3 epochs, saves the adapter): modal run modal_train.py
Other training file:                    modal run modal_train.py --data train_mix.jsonl
Checkpoints land on the Modal volume "halo-runs":  modal volume ls halo-runs /checkpoints

The config and the chosen data file are copied into the image; the config's dataset path and output_dir are
rewritten for the container. Nothing else in the config is changed.
"""
import os
from pathlib import Path

import modal

HERE = Path(__file__).parent
DATA_FILES = ["train_mix.jsonl", "train_mix_plus_written.jsonl", "train_mix_with_benchmarks.jsonl",
              "pass3_all.jsonl", "pass3_verified.jsonl", "pass4a.jsonl", "pass4b.jsonl", "pass5.jsonl", "pass6.jsonl", "pass7.jsonl", "pass8a.jsonl", "pass8b.jsonl", "screen_sft.jsonl", "screen2_sft.jsonl"]
GPU = os.environ.get("HALO_GPU", "H100:8")
NPROC = int(GPU.split(":")[1]) if ":" in GPU else 1

app = modal.App("halo-gemma-sft")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env({
        "PYTHONPATH": "/workspace",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": "/mnt/halo/hf",
        "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
        "TMPDIR": "/mnt/halo/tmp",
        "HALO_DATA_ROOT": "/mnt/halo",
        "HALO_IN_CONTAINER": "1",
    })
    .add_local_file(HERE / "configs" / "gemma4-26b-lora-ep8.yaml", "/job/config.yaml")
)
for _name in DATA_FILES:
    if (HERE / "data" / _name).exists():
        image = image.add_local_file(HERE / "data" / _name, "/job/data/" + _name)

_screens = Path("F:/halo-data/screen_rows/screens")
if _screens.exists():
    image = image.add_local_dir(_screens, "/job/screens")
_recorded = Path("F:/halo-data/screenpilot/control_v2/images")
if _recorded.exists():
    image = image.add_local_dir(_recorded, "/job/recorded")

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
SECRETS = [modal.Secret.from_name("huggingface-secret")] if os.environ.get("HALO_HF_SECRET") else []


@app.function(image=image, gpu=GPU, volumes={"/mnt/halo": volume}, secrets=SECRETS, timeout=6 * 3600)
def train(data: str, max_steps: int, run_name: str, epochs: float = 3.0, lr: str = "1.0e-04", seed: int = 0, extra: str = "") -> int:
    import subprocess, time

    for sub in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    out = "/mnt/halo/checkpoints/" + run_name
    cfg = Path("/job/config.yaml").read_text(encoding="utf-8")
    assert "- ./data/train_mix_plus_written.jsonl" in cfg and "output_dir: checkpoints/gemma-4-26b-a4b-arena-lora" in cfg
    cfg = cfg.replace("- ./data/train_mix_plus_written.jsonl", "- /job/data/" + data)
    cfg = cfg.replace("output_dir: checkpoints/gemma-4-26b-a4b-arena-lora", "output_dir: " + out)
    assert "num_train_epochs: 3.0" in cfg and "learning_rate: 1.0e-04" in cfg
    cfg = cfg.replace("num_train_epochs: 3.0", "num_train_epochs: %s" % epochs).replace("learning_rate: 1.0e-04", "learning_rate: " + lr)
    print("EPOCHS", epochs, "LR", lr, "DATA", data, flush=True)
    Path("/job/run.yaml").write_text(cfg, encoding="utf-8")

    cmd = ["halo", "launch", "sft", "/job/run.yaml", "-n", str(NPROC)]
    if max_steps > 0:
        cmd += ["--max_steps=%d" % max_steps, "--save_strategy=no", "--eval_strategy=no"]
    if seed:
        cmd += ["--seed=%d" % seed]
    if extra:
        cmd += extra.split()
    print("RUN:", " ".join(cmd), flush=True)
    os.chdir("/workspace")
    t0 = time.time()
    rc = subprocess.run(cmd).returncode
    print("EXIT %d after %.0f s (%.2f GPU-hours on %s)" % (rc, time.time() - t0, (time.time() - t0) / 3600 * NPROC, GPU),
          flush=True)
    volume.commit()
    return rc


@app.local_entrypoint()
def main(max_steps: int = 0, data: str = "train_mix_plus_written.jsonl", run_name: str = "gemma4-26b-lora-pass1",
         epochs: float = 3.0, lr: str = "1.0e-04", seed: int = 0, extra: str = ""):
    if data not in DATA_FILES:
        raise SystemExit("data must be one of " + ", ".join(DATA_FILES))
    rc = train.remote(data, max_steps, run_name + ("-smoke" if max_steps else ""), epochs, lr, seed, extra)
    if rc != 0:
        raise SystemExit(rc)


@app.function(image=image, volumes={"/mnt/halo": volume}, timeout=3600, cpu=16, memory=65536)
def shell(cmd: str) -> int:
    """Run one shell command in the Halo image without a GPU (list tools, read docs, look at the volume)."""
    import subprocess
    os.chdir("/workspace")
    rc = subprocess.run(cmd, shell=True).returncode
    volume.commit()
    return rc
