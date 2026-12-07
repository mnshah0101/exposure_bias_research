"""LoRA SFT / KD of a (simulated) 2-bit student on teacher traces. Base weights frozen.

python -m src.sft --student models/q1.7b_w2g64 --traces runs/T_fp1.7b_train4k/gen.jsonl.gz \
    --loss ce --out models/lora_R1_sft --name R1_sft
--loss ce    : hard-label SFT on teacher tokens (R1)
--loss fkl   : full-vocab forward KL to teacher logits on teacher tokens (R1-KD; needs --teacher)
--traces may be any gen.jsonl.gz (teacher traces, or rescue traces for R5 with "train_from" offsets).
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

from .common import read_jsonl
from .losses import chunked_token_loss
from .track import TrainLogger

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_student(path, rank, alpha=None, dropout=0.0, adapter=None, grad_ckpt=True):
    from transformers import AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model, PeftModel
    m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda",
                                             attn_implementation="sdpa")
    if grad_ckpt:
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        m.enable_input_require_grads()
    if adapter:
        m = PeftModel.from_pretrained(m, adapter, is_trainable=True)
    else:
        cfg = LoraConfig(r=rank, lora_alpha=alpha or 2 * rank, lora_dropout=dropout,
                         target_modules=LORA_TARGETS, task_type="CAUSAL_LM")
        m = get_peft_model(m, cfg)
    return m


def load_teacher(path):
    from transformers import AutoModelForCausalLM
    t = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda",
                                             attn_implementation="sdpa")
    t.eval().requires_grad_(False)
    return t


def decoder_and_head(model):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.model, base.get_output_embeddings().weight


def build_examples(recs, tok, max_len, filt):
    from .metrics import LOOP_CFG
    from .detect import detect
    from .grade import grade
    end_id = tok.convert_tokens_to_ids("</think>")
    ex, stats = [], dict(total=len(recs), kept=0)
    for r in recs:
        ids = r["token_ids"]
        if filt:
            if r.get("finish") != "stop" or end_id not in ids:
                continue
            if not grade(r["text"], r["gold"])[1]:
                continue
            if detect(ids, **LOOP_CFG)[0]:
                continue
        p = tok(r["prompt"], add_special_tokens=False).input_ids
        full = (p + ids)[:max_len]
        start = len(p) + r.get("train_from", 0)  # R5 rescue: only train on teacher continuation
        if start >= len(full) - 1:
            continue
        ex.append(dict(ids=full, start=start, id=r["id"]))
    stats["kept"] = len(ex)
    return ex, stats


def batches(ex, tokens_per_batch, seed):
    rng = random.Random(seed)
    ex = sorted(ex, key=lambda e: len(e["ids"]))
    bs, cur, mx = [], [], 0
    for e in ex:
        L = len(e["ids"])
        if cur and max(mx, L) * (len(cur) + 1) > tokens_per_batch:
            bs.append(cur)
            cur, mx = [], 0
        cur.append(e)
        mx = max(mx, L)
    if cur:
        bs.append(cur)
    rng.shuffle(bs)
    return bs


def collate(b, pad_id):
    L = max(len(e["ids"]) for e in b)
    ids = torch.full((len(b), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(b), L), dtype=torch.long)
    lm = torch.zeros((len(b), L), dtype=torch.float32)
    for i, e in enumerate(b):
        n = len(e["ids"])
        ids[i, :n] = torch.tensor(e["ids"])
        att[i, :n] = 1
        lm[i, e["start"] - 1:n - 1] = 1  # position t predicts token t+1
    return ids.cuda(), att.cuda(), lm.cuda()


def forward_loss(student, teacher, ids, att, lm, kind, temp=1.0):
    dec, W = decoder_and_head(student)
    h = dec(input_ids=ids, attention_mask=att).last_hidden_state
    sel = lm.bool()
    tgt = torch.roll(ids, -1, dims=1)[sel]
    hs = h[sel]
    t_h = t_W = None
    if teacher is not None and kind != "ce":
        tdec, t_W = decoder_and_head(teacher)
        with torch.no_grad():
            t_h = tdec(input_ids=ids, attention_mask=att).last_hidden_state[sel]
    out = chunked_token_loss(hs, W, tgt, torch.ones_like(tgt, dtype=torch.float32), t_h, t_W, kind=kind, temp=temp)
    return out, sel.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--teacher", default=None)
    ap.add_argument("--traces", required=True, nargs="+")
    ap.add_argument("--loss", default="ce", choices=["ce", "fkl", "ce+fkl"])
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--tokens_per_batch", type=int, default=65536)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--max_len", type=int, default=12288)
    ap.add_argument("--no_filter", action="store_true")
    ap.add_argument("--max_examples", type=int, default=None)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.student)
    recs = [r for t in a.traces for r in read_jsonl(t)]
    ex, st = build_examples(recs, tok, a.max_len, not a.no_filter)
    if a.max_examples:
        random.Random(a.seed).shuffle(ex)
        ex = ex[:a.max_examples]
    print("examples", st, len(ex), flush=True)
    from .gpulock import gpu_startup_lock
    with gpu_startup_lock(need_gb=30):
        student = load_student(a.student, a.rank)
        teacher = load_teacher(a.teacher) if a.loss != "ce" else None
    student.print_trainable_parameters()
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.99))
    bl = batches(ex, a.tokens_per_batch, a.seed)
    total_steps = math.ceil(len(bl) * a.epochs / a.accum)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1, s / total_steps))))
    log = TrainLogger(a.name, vars(a) | dict(n_examples=len(ex), total_steps=total_steps, **st))
    step, micro, t0, ntok_all = 0, 0, time.time(), 0
    acc = dict(loss=0., kl=0., ent=0., tok=0)
    order = (bl * math.ceil(a.epochs))[:int(len(bl) * a.epochs)]
    student.train()
    for b in order:
        ids, att, lm = collate(b, tok.pad_token_id)
        out, ntok = forward_loss(student, teacher, ids, att, lm, a.loss)
        (out["loss"] / ntok / a.accum).backward()
        for k in ("loss", "kl", "ent"):
            acc[k] += float(out.get(k, 0))
        acc["tok"] += int(ntok)
        micro += 1
        if micro % a.accum == 0:
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            ntok_all += acc["tok"]
            m = {"train/loss": acc["loss"] / acc["tok"], "train/grad_norm": float(gn),
                 "train/lr": sched.get_last_lr()[0], "train/tokens": ntok_all,
                 "train/tok_per_s": ntok_all / (time.time() - t0)}
            if teacher is not None:
                m["train/kl"] = acc["kl"] / acc["tok"]
                m["train/entropy"] = acc["ent"] / acc["tok"]
            log.log(m, step)
            if step % 10 == 0 or step == 1:
                print(step, total_steps, {k: round(v, 4) for k, v in m.items()}, flush=True)
            acc = dict(loss=0., kl=0., ent=0., tok=0)
    out = Path(a.out)
    student.save_pretrained(out)
    json.dump(vars(a) | dict(steps=step, seconds=time.time() - t0, train_tokens=ntok_all, **st),
              open(out / "train_meta.json", "w"), indent=1)
    log.close()
    print("done", step, time.time() - t0)


if __name__ == "__main__":
    main()
