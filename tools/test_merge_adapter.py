"""Self-test of tools/merge_adapter.py on a tiny made-up model (3 layers, 2 experts): every weighting option is
compared, tensor by tensor, with the same sum worked out directly here. Needs only torch; takes a few seconds.

    python -I tools/test_merge_adapter.py
"""
import json, os, struct, subprocess, sys, tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
R, LAYERS, EXPERTS, HID, MID = 4, 3, 2, 8, 6


def save(path, tensors):
    """Write a safetensors file by hand: 8-byte header length, JSON header, raw data."""
    head, blobs, pos = {}, [], 0
    for name, t in tensors.items():
        if t.dtype == torch.bfloat16:
            raw, dt = t.contiguous().view(torch.int16).numpy().tobytes(), "BF16"
        else:
            raw, dt = t.contiguous().numpy().tobytes(), "F32"
        head[name] = {"dtype": dt, "shape": list(t.shape), "data_offsets": [pos, pos + len(raw)]}
        blobs.append(raw)
        pos += len(raw)
    h = json.dumps(head).encode("utf-8")
    h += b" " * ((8 - len(h) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)


def read(path):
    out = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
        base = 8 + n
        for name, m in head.items():
            f.seek(base + m["data_offsets"][0])
            raw = f.read(m["data_offsets"][1] - m["data_offsets"][0])
            out[name] = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(m["shape"])
    return out


def main():
    torch.manual_seed(0)
    d = tempfile.mkdtemp(prefix="merge_test_")
    stock, adapter = os.path.join(d, "stock"), os.path.join(d, "adapter")
    os.makedirs(stock)
    os.makedirs(adapter)
    model, lora = {"model.language_model.embed.weight": torch.randn(5, HID).to(torch.bfloat16)}, {}
    for l in range(LAYERS):
        pre = "model.language_model.layers.%d." % l
        model[pre + "self_attn.q_proj.weight"] = torch.randn(HID, HID).to(torch.bfloat16)
        model[pre + "experts.down_proj"] = torch.randn(EXPERTS, HID, MID).to(torch.bfloat16)
        lora["base_model.model." + pre + "self_attn.q_proj.lora_A.weight"] = torch.randn(R, HID).to(torch.bfloat16)
        lora["base_model.model." + pre + "self_attn.q_proj.lora_B.weight"] = torch.randn(HID, R).to(torch.bfloat16)
        lora["base_model.model." + pre + "experts.experts.down_proj.lora_A"] = torch.randn(EXPERTS, MID, R)
        lora["base_model.model." + pre + "experts.experts.down_proj.lora_B"] = torch.randn(EXPERTS, R, HID)
    save(os.path.join(stock, "model-00001-of-00001.safetensors"), model)
    save(os.path.join(adapter, "adapter_model.safetensors"), lora)
    json.dump({"r": R, "lora_alpha": 2 * R, "ep_expert_lora": {"r": R, "lora_alpha": 3 * R}},
              open(os.path.join(adapter, "adapter_config.json"), "w"))

    def expected(parts):
        """parts: list of (attention weight, expert weight, first layer, last layer)."""
        out = {k: v.float() for k, v in model.items()}
        for wa, we, lo, hi in parts:
            for l in range(lo, hi + 1):
                pre = "model.language_model.layers.%d." % l
                A = lora["base_model.model." + pre + "self_attn.q_proj.lora_A.weight"].float()
                B = lora["base_model.model." + pre + "self_attn.q_proj.lora_B.weight"].float()
                if wa:
                    out[pre + "self_attn.q_proj.weight"] = out[pre + "self_attn.q_proj.weight"] + (wa * 2.0) * (B @ A)
                A = lora["base_model.model." + pre + "experts.experts.down_proj.lora_A"]
                B = lora["base_model.model." + pre + "experts.experts.down_proj.lora_B"]
                if we:
                    for e in range(EXPERTS):
                        out[pre + "experts.down_proj"][e] = out[pre + "experts.down_proj"][e] + (we * 3.0) * (A[e] @ B[e]).T
        return {k: v.to(torch.bfloat16) for k, v in out.items()}

    cases = [
        ("full strength", ["@1.0"], [(1.0, 1.0, 0, LAYERS - 1)]),
        ("no weight given", [""], [(1.0, 1.0, 0, LAYERS - 1)]),
        ("three quarters", ["@0.75"], [(0.75, 0.75, 0, LAYERS - 1)]),
        ("attention only", ["@1.0/0"], [(1.0, 0.0, 0, LAYERS - 1)]),
        ("experts at half", ["@1.0/0.5"], [(1.0, 0.5, 0, LAYERS - 1)]),
        ("first two layers", ["@1.0:0-1"], [(1.0, 1.0, 0, 1)]),
        ("split by layer", ["@1.0:0-0", "@0.5/0.25:1-2"], [(1.0, 1.0, 0, 0), (0.5, 0.25, 1, 2)]),
        ("same adapter twice (an average)", ["@0.5", "@0.5"], [(0.5, 0.5, 0, LAYERS - 1), (0.5, 0.5, 0, LAYERS - 1)]),
    ]
    bad = 0
    for i, (label, specs, parts) in enumerate(cases):
        out = os.path.join(d, "out%d" % i)
        cmd = [sys.executable, "-I", os.path.join(HERE, "merge_adapter.py"), "--stock", stock, "--out", out, "--threads", "1"]
        for s in specs:
            cmd += ["--adapter", adapter + s]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            print("FAIL %-32s the tool exited %d: %s" % (label, p.returncode, (p.stderr or p.stdout).strip()[-200:]))
            bad += 1
            continue
        got, want = read(os.path.join(out, "model-00001-of-00001.safetensors")), expected(parts)
        # two adapters are added one after the other in float32, as the tool does; allow the last bit
        worst = max(int((got[k].view(torch.int16).int() - want[k].view(torch.int16).int()).abs().max()) for k in want)
        same = sum(bool(torch.equal(got[k].view(torch.int16), want[k].view(torch.int16))) for k in want)
        ok = set(got) == set(want) and worst <= (1 if len(parts) > 1 else 0)
        untouched = torch.equal(got["model.language_model.embed.weight"].view(torch.int16),
                                model["model.language_model.embed.weight"].view(torch.int16))
        print("%s %-32s %d of %d tensors identical, largest difference %d unit(s) in the last place, untouched tensor kept: %s"
              % ("ok  " if ok and untouched else "FAIL", label, same, len(want), worst, untouched))
        bad += not (ok and untouched)
    # tools/scale_adapter.py: a half-strength copy of the adapter, merged at full strength, equals the half-strength merge
    half, out = os.path.join(d, "adapter_half"), os.path.join(d, "out_scaled")
    p = subprocess.run([sys.executable, "-I", os.path.join(HERE, "scale_adapter.py"), adapter, half, "--weight", "0.5"],
                       capture_output=True, text=True)
    q = subprocess.run([sys.executable, "-I", os.path.join(HERE, "merge_adapter.py"), "--stock", stock, "--out", out,
                        "--threads", "1", "--adapter", half], capture_output=True, text=True) if p.returncode == 0 else p
    if p.returncode or q.returncode:
        print("FAIL scaled adapter: %s" % ((p.stderr or p.stdout or q.stderr or q.stdout).strip()[-200:]))
        bad += 1
    else:
        got, want = read(os.path.join(out, "model-00001-of-00001.safetensors")), expected([(0.5, 0.5, 0, LAYERS - 1)])
        same = sum(bool(torch.equal(got[k].view(torch.int16), want[k].view(torch.int16))) for k in want)
        print("%s %-32s %d of %d tensors identical to the half-strength merge" % ("ok  " if same == len(want) else "FAIL",
                                                                                   "adapter scaled by 0.5", same, len(want)))
        bad += same != len(want)
    print("ALL OK" if not bad else "%d CASE(S) FAILED" % bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
