"""Check, from files alone, how Halo's merge script folds a LoRA adapter into Gemma 4 26B-A4B. No model is loaded.

For a handful of tensors the script reads
  * the stock weight (a range read from the Hub, so the 52 GB stock model is not downloaded),
  * the same weight from a model merged by Halo's scripts/after_training/merge_peft_adapters.py,
  * the adapter's A and B matrices,
and reports how well these rules hold, with scale = lora_alpha / r from the adapter config:
    attention projection      merged - stock = scale * B @ A
    expert projection, each e merged[e] - stock[e] = scale * (A[e] @ B[e]).T
It prints the best-fitting scale, the cosine between the measured and the predicted change, and the share of
elements whose 16-bit pattern is reproduced exactly by bf16(stock + scale * predicted). It also checks that a few
tensors the adapter does not touch are byte-for-byte equal to the stock ones.

usage (from the project folder):
  python -I tools/verify_merge.py ADAPTER_DIR MERGED_DIR [--stock google/gemma-4-26B-A4B-it]
"""
import argparse, glob, hashlib, json, os, struct

import torch

PREFIX = "base_model.model."


def local_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


class LocalStore:
    """Tensors of one folder of safetensors files, read by name and optional leading-index slice."""

    def __init__(self, paths):
        self.where = {}
        for p in paths:
            h, base = local_header(p)
            for k, v in h.items():
                if k != "__metadata__":
                    self.where[k] = (p, base, v)

    def raw(self, path, start, n):
        with open(path, "rb") as f:
            f.seek(start)
            return f.read(n)

    def get(self, name, index=None):
        path, base, meta = self.where[name]
        return decode(meta, lambda a, n: self.raw(path, base + meta["data_offsets"][0] + a, n), index)


class HubStore(LocalStore):
    """The same for a model repository on the Hub, through range reads."""

    def __init__(self, repo):
        from huggingface_hub import HfFileSystem
        self.fs = HfFileSystem()
        self.where = {}
        for p in sorted(self.fs.glob(repo + "/*.safetensors")):
            with self.fs.open(p, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                h = json.loads(f.read(n))
            for k, v in h.items():
                if k != "__metadata__":
                    self.where[k] = (p, 8 + n, v)

    def raw(self, path, start, n):
        with self.fs.open(path, "rb") as f:
            f.seek(start)
            return f.read(n)


SIZES = {"BF16": (2, torch.bfloat16), "F32": (4, torch.float32), "F16": (2, torch.float16)}


def decode(meta, read, index):
    width, dtype = SIZES[meta["dtype"]]
    shape = list(meta["shape"])
    if index is None:
        count, start = 1, 0
        for s in shape:
            count *= s
    else:  # one entry along the first axis
        per = 1
        for s in shape[1:]:
            per *= s
        count, start, shape = per, index * per * width, shape[1:]
    buf = read(start, count * width)
    return torch.frombuffer(bytearray(buf), dtype=dtype).reshape(shape)


def compare(label, stock, merged, pred, scale):
    d = merged.float() - stock.float()
    c = pred.float()
    fit = float((d * c).sum() / (c * c).sum())
    cos = float((d * c).sum() / (d.norm() * c.norm()))
    again = (stock.float() + scale * c).to(torch.bfloat16)
    same = float((again.view(torch.int16) == merged.view(torch.int16)).float().mean())
    changed = float((stock.view(torch.int16) != merged.view(torch.int16)).float().mean())
    print("  %-58s fit scale %.4f  cosine %.4f  bits reproduced %.2f%%  (elements changed by the merge %.1f%%)"
          % (label, fit, cos, 100 * same, 100 * changed), flush=True)
    return fit, cos, same


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("adapter_dir")
    ap.add_argument("merged_dir")
    ap.add_argument("--stock", default="google/gemma-4-26B-A4B-it")
    ap.add_argument("--layers", default="0,14,29")
    ap.add_argument("--experts", default="0,63,127")
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.adapter_dir, "adapter_config.json"), encoding="utf-8"))
    scale = cfg["lora_alpha"] / cfg["r"]
    ex = cfg.get("ep_expert_lora") or {}
    ex_scale = ex.get("lora_alpha", cfg["lora_alpha"]) / ex.get("r", cfg["r"])
    print("adapter:", cfg.get("peft_type"), "| attention scale", scale, "| expert scale", ex_scale, "| rslora",
          cfg.get("use_rslora"), ex.get("use_rslora"))
    ad = LocalStore([os.path.join(a.adapter_dir, "adapter_model.safetensors")])
    mg = LocalStore(sorted(glob.glob(os.path.join(a.merged_dir, "*.safetensors"))))
    st = HubStore(a.stock)
    print("tensors: adapter", len(ad.where), "| merged", len(mg.where), "| stock", len(st.where),
          "| names only in one of merged/stock:", len(set(mg.where) ^ set(st.where)))

    rows = []
    layers = [int(x) for x in a.layers.split(",")]
    experts = [int(x) for x in a.experts.split(",")]
    print("attention projections")
    for L in layers:
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            base = "model.language_model.layers.%d.self_attn.%s" % (L, proj)
            ka, kb = PREFIX + base + ".lora_A.weight", PREFIX + base + ".lora_B.weight"
            if ka not in ad.where:
                print("  no adapter tensors for", base)
                continue
            A, B = ad.get(ka).float(), ad.get(kb).float()
            rows.append(compare("layer %d %s %s" % (L, proj, list(B.shape[:1]) + list(A.shape[1:])),
                                st.get(base + ".weight"), mg.get(base + ".weight"), B @ A, scale))
    print("expert projections")
    for L in layers:
        for proj in ("gate_up_proj", "down_proj"):
            base = "model.language_model.layers.%d.experts.%s" % (L, proj)
            lora = PREFIX + "model.language_model.layers.%d.experts.experts.%s" % (L, proj)
            if lora + ".lora_A" not in ad.where:
                print("  no adapter tensors for", base)
                continue
            for e in experts:
                A, B = ad.get(lora + ".lora_A", e), ad.get(lora + ".lora_B", e)
                rows.append(compare("layer %d %s expert %d" % (L, proj, e), st.get(base, e), mg.get(base, e),
                                    (A @ B).T, ex_scale))
    print("tensors the adapter does not touch (must be identical)")
    same_all = True
    for name in ("model.language_model.layers.0.mlp.gate_proj.weight", "model.language_model.layers.0.router.proj.weight",
                 "model.language_model.layers.29.mlp.down_proj.weight", "model.language_model.layers.14.router.per_expert_scale",
                 "model.vision_tower.encoder.layers.0.self_attn.q_proj.weight"):
        if name not in mg.where or name not in st.where:
            names = [k for k in mg.where if name.split(".")[-2] in k][:2]
            print("  not present:", name, "| similar:", names)
            continue
        pm, bm, mm = mg.where[name]
        ps, bs, ms = st.where[name]
        n = mm["data_offsets"][1] - mm["data_offsets"][0]
        hm = hashlib.sha256(mg.raw(pm, bm + mm["data_offsets"][0], n)).hexdigest()
        hs = hashlib.sha256(st.raw(ps, bs + ms["data_offsets"][0], n)).hexdigest()
        same_all &= hm == hs
        print("  %-62s %s" % (name, "identical" if hm == hs else "DIFFERENT"))
    fits = [r[0] for r in rows]
    print("summary: %d tensors | fit scale min %.4f max %.4f | cosine min %.4f | bits reproduced min %.2f%% | untouched identical: %s"
          % (len(rows), min(fits), max(fits), min(r[1] for r in rows), 100 * min(r[2] for r in rows), same_all))


if __name__ == "__main__":
    main()
