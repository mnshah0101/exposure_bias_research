"""GPTQ / RTN weight-only quantization with *simulated* storage (quantize -> dequantize to bf16).

Numerically the forward pass equals a real W{bits}A16 kernel (up to kernel rounding); we save a
regular HF checkpoint so vLLM / PEFT work out of the box. Embeddings + lm_head stay 16-bit.

python -m src.quantize --model Qwen/Qwen3-1.7B --bits 2 --group 64 --method gptq --calib wikitext --out models/q1.7b_w2g64
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn as nn

from .common import read_jsonl

GROUPS = [["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"], ["self_attn.o_proj"],
          ["mlp.gate_proj", "mlp.up_proj"], ["mlp.down_proj"]]


# ---------------------------------------------------------------- quantizer primitives
def find_params(x, bits, mse=True, grid=40, maxshrink=0.75, norm=2.4):
    """Asymmetric per-row params for x [rows, g]. Returns scale, zero [rows,1]."""
    maxq = 2 ** bits - 1
    xmin = x.min(1, keepdim=True).values
    xmax = x.max(1, keepdim=True).values
    def params(lo, hi):
        s = ((hi - lo) / maxq).clamp(min=1e-8)
        z = torch.round(-lo / s)
        return s, z
    scale, zero = params(xmin, xmax)
    if not mse:
        return scale, zero
    best = torch.full_like(xmin, float("inf"))
    for i in range(int(maxshrink * grid)):
        p = 1 - i / grid
        s, z = params(p * xmin, p * xmax)
        q = (torch.clamp(torch.round(x / s) + z, 0, maxq) - z) * s
        err = (q - x).abs().pow(norm).sum(1, keepdim=True)
        better = err < best
        best = torch.where(better, err, best)
        scale = torch.where(better, s, scale)
        zero = torch.where(better, z, zero)
    return scale, zero


def qdq(x, scale, zero, bits):
    maxq = 2 ** bits - 1
    return (torch.clamp(torch.round(x / scale) + zero, 0, maxq) - zero) * scale


def rtn(W, bits, group, mse=True):
    out, inp = W.shape
    Wg = W.reshape(out, inp // group, group).reshape(-1, group)
    s, z = find_params(Wg, bits, mse)
    return qdq(Wg, s, z, bits).reshape(out, inp)


@torch.no_grad()
def gptq(W, H, bits, group, actorder=True, damp=0.01, blocksize=128, mse=True):
    W = W.clone().float()
    H = H.clone()
    cols = W.shape[1]
    assert blocksize % group == 0 or group % blocksize == 0
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    if actorder:
        perm = torch.argsort(torch.diag(H), descending=True)
        W, H = W[:, perm], H[perm][:, perm]
        invperm = torch.argsort(perm)
    H += damp * torch.mean(torch.diag(H)) * torch.eye(cols, device=W.device)
    L = torch.linalg.cholesky(H)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(L), upper=True)
    Q = torch.zeros_like(W)
    scale = zero = None
    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        E1 = torch.zeros_like(W1)
        Hi = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            c = i1 + i
            if c % group == 0:
                src = W1[:, i:i + group] if group <= blocksize else W[:, c:c + group]
                scale, zero = find_params(src, bits, mse)
            w = W1[:, i:i + 1]
            q = qdq(w, scale, zero, bits)
            Q1[:, i:i + 1] = q
            err = (w - q) / Hi[i, i]
            W1[:, i:] -= err @ Hi[i:i + 1, i:]
            E1[:, i:i + 1] = err
        Q[:, i1:i2] = Q1
        W[:, i2:] -= E1 @ Hinv[i1:i2, i2:]
    if actorder:
        Q = Q[:, invperm]
    return Q


# ---------------------------------------------------------------- calibration data
def calib_batches(tok, kind, nsamples, seqlen, seed=0):
    rng = random.Random(seed)
    if kind == "wikitext":
        from datasets import load_dataset
        d = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        ids = tok("\n\n".join(d["text"]), return_tensors="pt").input_ids[0]
        starts = [rng.randrange(0, len(ids) - seqlen) for _ in range(nsamples)]
        return torch.stack([ids[s:s + seqlen] for s in starts])
    if kind.startswith("selfgen:"):  # FP model's own chat-formatted reasoning traces, packed into a stream
        recs = read_jsonl(kind.split(":", 1)[1])
        rng.shuffle(recs)
        stream = []
        for r in recs:
            stream += tok(r["prompt"], add_special_tokens=False).input_ids + r["token_ids"]
        stream = torch.tensor(stream)
        assert len(stream) > seqlen * nsamples // 2, len(stream)
        starts = [rng.randrange(0, len(stream) - seqlen) for _ in range(nsamples)]
        return torch.stack([stream[s:s + seqlen] for s in starts])
    raise ValueError(kind)


# ---------------------------------------------------------------- driver
@torch.no_grad()
def quantize_model(model, calib, bits, group, method="gptq", bs=8, actorder=True, mse=True, skip_layers=()):
    dev = next(model.parameters()).device
    layers = model.model.layers
    cache = []

    class Catch(Exception):
        pass

    def pre_hook(mod, args, kwargs):
        hs = args[0] if args else kwargs.pop("hidden_states")
        kw = {k: v for k, v in kwargs.items() if k not in ("hidden_states",)}
        kw["past_key_values"] = None
        kw["use_cache"] = False
        cache.append((hs.detach(), kw))
        raise Catch

    if method == "rtn":
        for li, layer in enumerate(layers):
            for grp in GROUPS:
                for n in grp:
                    m = layer.get_submodule(n)
                    W = m.weight.data.float()
                    m.weight.data.copy_(rtn(W, bits, group, mse=mse).to(m.weight.dtype))
        return [dict(layer=0, mod="all", rel_err=0.0)]
    h = layers[0].register_forward_pre_hook(pre_hook, with_kwargs=True)
    for i in range(0, len(calib), bs):
        try:
            model(calib[i:i + bs].to(dev), use_cache=False)
        except Catch:
            pass
    h.remove()

    def run_layer(layer, hs, kw):
        o = layer(hs, **kw)
        return o[0] if isinstance(o, (tuple, list)) else o

    stats = []
    for li, layer in enumerate(layers):
        t0 = time.time()
        if li in skip_layers:
            cache = [(run_layer(layer, hs, kw), kw) for hs, kw in cache]
            continue
        for grp in GROUPS:
            mods = {n: layer.get_submodule(n) for n in grp}
            Hs = {n: torch.zeros(m.in_features, m.in_features, device=dev) for n, m in mods.items()}
            cnt = {"n": 0}
            hooks = []
            if method == "gptq":
                def mk(n):
                    def f(m, inp, out):
                        x = inp[0].reshape(-1, inp[0].shape[-1]).float()
                        Hs[n].addmm_(x.T, x)
                        if n == grp[0]:
                            cnt["n"] += x.shape[0]
                    return f
                hooks = [m.register_forward_hook(mk(n)) for n, m in mods.items()]
                for hs, kw in cache:
                    run_layer(layer, hs, kw)
                for hk in hooks:
                    hk.remove()
            for n, m in mods.items():
                W = m.weight.data.float()
                if method == "gptq":
                    Q = gptq(W, 2 * Hs[n] / cnt["n"], bits, group, actorder=actorder, mse=mse)
                else:
                    Q = rtn(W, bits, group, mse=mse)
                stats.append(dict(layer=li, mod=n, rel_err=float(((Q - W).norm() / W.norm()).item())))
                m.weight.data.copy_(Q.to(m.weight.dtype))
            del Hs
        cache = [(run_layer(layer, hs, kw), kw) for hs, kw in cache]
        print(f"layer {li} done {time.time() - t0:.1f}s  rel_err(mean)={sum(s['rel_err'] for s in stats[-7:]) / 7:.4f}",
              flush=True)
    return stats


def weight_bytes(model, bits, group, skip_layers=()):
    total = 0
    for name, p in model.named_parameters():
        is_q = any(name.endswith(g + ".weight") for grp in GROUPS for g in grp) and \
            not any(f"layers.{l}." in name for l in skip_layers)
        if is_q and bits < 16:
            total += p.numel() * bits / 8 + (p.numel() / group) * (2 + bits / 8)  # fp16 scale + zero
        else:
            total += p.numel() * 2
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--bits", type=int, default=2)
    ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--method", default="gptq", choices=["gptq", "rtn"])
    ap.add_argument("--calib", default="wikitext")
    ap.add_argument("--nsamples", type=int, default=128)
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--no_actorder", action="store_true")
    ap.add_argument("--no_mse", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .gpulock import gpu_startup_lock
    with gpu_startup_lock(need_gb=40):
        _quant_main(a, AutoModelForCausalLM, AutoTokenizer)


def _quant_main(a, AutoModelForCausalLM, AutoTokenizer):
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    t0 = time.time()
    calib = calib_batches(tok, a.calib, a.nsamples, a.seqlen) if a.method == "gptq" else None
    stats = quantize_model(model, calib, a.bits, a.group, a.method, actorder=not a.no_actorder, mse=not a.no_mse)
    out = Path(a.out)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    meta = vars(a) | dict(weight_bytes=weight_bytes(model, a.bits, a.group), quant_seconds=time.time() - t0,
                          fp_bytes=weight_bytes(model, 16, a.group),
                          mean_rel_err=sum(s["rel_err"] for s in stats) / len(stats))
    json.dump(meta, open(out / "q2r_meta.json", "w"), indent=1)
    json.dump(stats, open(out / "q2r_layer_stats.json", "w"))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
