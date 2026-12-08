"""Write a copy of a Halo LoRA adapter whose update is WEIGHT times as strong.

Every lora_B tensor is multiplied by WEIGHT, so the update B @ A (attention) and (A @ B).T (experts) shrinks by that
factor for any loader or merge script, with no change to the config. Everything else is copied byte for byte.
With WEIGHT 0.5 the result is exact: merging the scaled adapter at full strength gives the same tensors as merging the
original at half strength (python -I tools/merge_adapter.py ... --adapter DIR@0.5; compare with --check).

usage (from the project folder):
  python -I tools/scale_adapter.py ADAPTER_DIR OUT_DIR --weight 0.5
"""
import argparse, json, os, shutil, struct, sys

import torch

CHUNK = 64 << 20
DT = {"BF16": torch.bfloat16, "F32": torch.float32}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("adapter")
    ap.add_argument("out")
    ap.add_argument("--weight", type=float, required=True)
    a = ap.parse_args()
    src = os.path.join(a.adapter, "adapter_model.safetensors")
    if os.path.abspath(a.adapter) == os.path.abspath(a.out):
        sys.exit("pick another output folder")
    os.makedirs(a.out, exist_ok=True)
    scaled = copied = 0
    with open(src, "rb") as fi, open(os.path.join(a.out, "adapter_model.safetensors"), "wb") as fo:
        n = struct.unpack("<Q", fi.read(8))[0]
        raw = fi.read(n)
        head = json.loads(raw)
        fo.write(struct.pack("<Q", n))
        fo.write(raw)
        base, pos = 8 + n, 0
        items = sorted((v["data_offsets"][0], v["data_offsets"][1], k, v) for k, v in head.items() if k != "__metadata__")

        def copy(x, y):
            fi.seek(base + x)
            left = y - x
            while left > 0:
                buf = fi.read(min(CHUNK, left))
                if not buf:
                    sys.exit("unexpected end of " + src)
                fo.write(buf)
                left -= len(buf)

        for start, end, name, meta in items:
            if start > pos:
                copy(pos, start)
            if name.endswith(".lora_B.weight") or name.endswith(".lora_B"):
                if meta["dtype"] not in DT:
                    sys.exit("unexpected type %s for %s" % (meta["dtype"], name))
                fi.seek(base + start)
                t = torch.frombuffer(bytearray(fi.read(end - start)), dtype=DT[meta["dtype"]])
                t = (t.float() * a.weight).to(DT[meta["dtype"]])
                fo.write(t.contiguous().view(torch.int16 if meta["dtype"] == "BF16" else torch.int32).numpy().tobytes())
                scaled += 1
            else:
                copy(start, end)
                copied += 1
            pos = end
        fi.seek(0, 2)
        if base + pos < fi.tell():
            copy(pos, fi.tell() - base)
        if fo.tell() != fi.tell():
            sys.exit("size differs after writing")
    for name in os.listdir(a.adapter):
        p = os.path.join(a.adapter, name)
        if os.path.isfile(p) and name != "adapter_model.safetensors":
            shutil.copyfile(p, os.path.join(a.out, name))
    json.dump({"source": a.adapter, "weight": a.weight, "tensors_scaled": scaled, "tensors_copied": copied},
              open(os.path.join(a.out, "scale_recipe.json"), "w", encoding="utf-8"), indent=2)
    print("SCALED %d lora_B tensors by %s, copied %d others -> %s" % (scaled, a.weight, copied, a.out))


if __name__ == "__main__":
    main()
