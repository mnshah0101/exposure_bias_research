"""Phase 3 diagnostics: exposure bias + pre-loop signatures (no paper measures these numerically).

(a) Per-position KL(student || teacher), full vocab, along TEACHER trajectories vs STUDENT trajectories.
    Exposure-bias prediction: divergence is larger, and grows with position, on the student's own states.
(b) Around loop onsets in student traces: student entropy, KL to teacher, and teacher log-prob of the
    student's sampled token, as a function of position relative to loop_start.

python -m src.diagnostics --student models/q1.7b_w2g32_sg --teacher Qwen/Qwen3-1.7B \
   --teacher_run runs/D_fp1.7b_dev400 --student_run runs/D_q1.7b_dev400 --out runs/E3_diag [--adapter X]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .common import read_jsonl
from .detect import detect
from .metrics import LOOP_CFG
from .sft import load_teacher, decoder_and_head

BIN = 256


@torch.no_grad()
def per_token(student, teacher, prompt_ids, ids, chunk=2048):
    x = torch.tensor([prompt_ids + ids], device="cuda")
    sd, sW = decoder_and_head(student)
    td, tW = decoder_and_head(teacher)
    hs = sd(input_ids=x).last_hidden_state[0, len(prompt_ids) - 1:-1]
    ht = td(input_ids=x).last_hidden_state[0, len(prompt_ids) - 1:-1]
    tgt = x[0, len(prompt_ids):]
    kl, ent, tlp, slp = [], [], [], []
    for s in range(0, hs.shape[0], chunk):
        ls = F.log_softmax((hs[s:s + chunk] @ sW.T).float(), -1)
        lt = F.log_softmax((ht[s:s + chunk] @ tW.T).float(), -1)
        p = ls.exp()
        kl.append((p * (ls - lt)).sum(-1))
        ent.append(-(p * ls).sum(-1))
        t = tgt[s:s + chunk].unsqueeze(-1)
        tlp.append(lt.gather(-1, t).squeeze(-1))
        slp.append(ls.gather(-1, t).squeeze(-1))
    return [torch.cat(v).cpu().numpy() for v in (kl, ent, tlp, slp)]


def binned(arrs, maxlen):
    nb = maxlen // BIN
    sums, cnts = np.zeros(nb), np.zeros(nb)
    for a in arrs:
        a = a[:maxlen]
        for b in range(min(nb, int(np.ceil(len(a) / BIN)))):
            seg = a[b * BIN:(b + 1) * BIN]
            sums[b] += seg.sum(); cnts[b] += len(seg)
    return (sums / np.maximum(cnts, 1)).tolist(), cnts.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--teacher_run", required=True)
    ap.add_argument("--student_run", required=True)
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--maxlen", type=int, default=8192)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from .gpulock import gpu_startup_lock
    tok = AutoTokenizer.from_pretrained(a.student)
    with gpu_startup_lock(need_gb=30):
        student = AutoModelForCausalLM.from_pretrained(a.student, dtype=torch.bfloat16, device_map="cuda").eval()
        if a.adapter:
            from peft import PeftModel
            student = PeftModel.from_pretrained(student, a.adapter).eval()
        teacher = load_teacher(a.teacher)
    res = {}
    for name, run in (("teacher_traj", a.teacher_run), ("student_traj", a.student_run)):
        recs = read_jsonl(Path(run) / "gen.jsonl.gz")[:a.n]
        KL, ENT, TLP = [], [], []
        pre = dict(kl=[], ent=[], tlp=[], slp=[])
        for r in recs:
            pids = tok(r["prompt"], add_special_tokens=False).input_ids
            ids = r["token_ids"][:a.maxlen]
            kl, ent, tlp, slp = per_token(student, teacher, pids, ids)
            KL.append(kl); ENT.append(ent); TLP.append(tlp)
            fired, t_fire, s = detect(r["token_ids"], **LOOP_CFG)
            if fired and s is not None and s >= 1024 and s + 512 <= len(ids):
                for k, v in (("kl", kl), ("ent", ent), ("tlp", tlp), ("slp", slp)):
                    pre[k].append(v[s - 1024:s + 512])  # window: 1024 before loop start .. 512 after
        res[name] = dict(n=len(recs), mean_kl=float(np.mean(np.concatenate(KL))),
                         mean_ent=float(np.mean(np.concatenate(ENT))),
                         mean_teacher_logp=float(np.mean(np.concatenate(TLP))),
                         kl_by_pos=binned(KL, a.maxlen), ent_by_pos=binned(ENT, a.maxlen),
                         tlp_by_pos=binned(TLP, a.maxlen))
        if pre["kl"]:
            res[name]["preloop"] = {k: np.mean(np.stack(v), 0).tolist() for k, v in pre.items()}
            res[name]["preloop_n"] = len(pre["kl"])
        print(name, {k: v for k, v in res[name].items() if k.startswith("mean") or k in ("n", "preloop_n")}, flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / "diag.json", "w"))


if __name__ == "__main__":
    main()
