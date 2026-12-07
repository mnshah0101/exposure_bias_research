"""Unified on-policy LoRA trainer for the 2-bit student: OPD (R2), GRPO (R3), OPD+GRPO (R4').

Each step:  save LoRA -> vLLM (colocated, hot-swapped LoRA) samples P prompts x G completions from
the *current student* at eval-time sampling settings -> loss on those student-generated tokens:
  opd : full-vocab reverse KL(student || FP teacher) at every student-visited position
  grpo: group-relative REINFORCE (fully on-policy, 1 update/batch => ratio=1), token-normalized
  both: opd + grpo_coef * grpo

python -m src.onpolicy --student models/q1.7b_w2g64 --teacher Qwen/Qwen3-1.7B --mode opd --name R2_opd --out models/lora_R2
"""
import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from .common import read_jsonl, SAMPLING
from .detect import detect
from .gen import Engine, build_prompt
from .grade import grade
from .losses import chunked_token_loss
from .metrics import LOOP_CFG
from .sft import load_student, load_teacher, decoder_and_head
from .track import TrainLogger


def reward_fn(text, ids, gold, finish, end_id, a):
    pred, ok = grade(text, gold)
    closed = end_id in ids
    loop = detect(ids, **LOOP_CFG)[0]
    r = float(ok)
    if a.shaped:
        r += a.r_closed * closed - a.r_loop * loop - a.r_len * len(ids) / a.max_new
    return r, dict(correct=ok, closed=closed, loop=loop, hit_max=finish == "length", len=len(ids))


def logp_tokens(h, W, tgt, temp, chunk=4096):
    """log pi(tgt) under softmax(hW/temp); differentiable, chunked + checkpointed."""
    from torch.utils.checkpoint import checkpoint
    outs = []
    def f(hh, tt):
        lg = (hh @ W.T).float() / temp
        return torch.log_softmax(lg, -1).gather(-1, tt.unsqueeze(-1)).squeeze(-1)
    for s in range(0, h.shape[0], chunk):
        outs.append(checkpoint(f, h[s:s + chunk], tgt[s:s + chunk], use_reentrant=False))
    return torch.cat(outs)


def rollout(eng, prompt_ids, n, max_new, lora, seed, temp, chunk=1024, keep_after_fire=256, max_model_len=None):
    """Chunked generation with the online loop detector: a sequence is stopped as soon as D* fires
    (kept up to t_fire + keep_after_fire tokens). Returns per-prompt lists of dicts."""
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt
    seqs = [dict(p=i, ids=[], done=False, finish=None) for i in range(len(prompt_ids)) for _ in range(n)]
    rnd = 0
    while True:
        room = lambda q: min(chunk, max_new - len(q["ids"]),
                             (max_model_len or 10**9) - len(prompt_ids[q["p"]]) - len(q["ids"]) - 1)
        for q in seqs:  # context exhausted (long prompt + long generation): treat as budget hit
            if not q["done"] and room(q) <= 0:
                q["done"], q["finish"] = True, "length"
        act = [q for q in seqs if not q["done"]]
        if not act:
            break
        sps = [SamplingParams(n=1, max_tokens=room(q), temperature=temp, top_p=1.0,
                              top_k=-1, seed=seed * 1000003 + j * 7919 + rnd) for j, q in enumerate(act)]
        outs = eng.llm.generate([TokensPrompt(prompt_token_ids=prompt_ids[q["p"]] + q["ids"]) for q in act], sps,
                                lora_request=lora, use_tqdm=False)
        for q, o in zip(act, outs):
            c = o.outputs[0]
            q["ids"] += list(c.token_ids)
            if c.finish_reason == "stop":
                q["done"], q["finish"] = True, "stop"
                continue
            fired, t_fire, _ = detect(q["ids"], **LOOP_CFG)
            if fired:
                q["ids"] = q["ids"][:t_fire + keep_after_fire]
                q["done"], q["finish"] = True, "loop_stop"
            elif len(q["ids"]) >= max_new:
                q["done"], q["finish"] = True, "length"
        rnd += 1
    res = [[] for _ in prompt_ids]
    for q in seqs:
        res[q["p"]].append(q)
    return res


def micro_batches(seqs, tokens_per_mb):
    seqs = sorted(seqs, key=lambda s: len(s["ids"]))
    mbs, cur, mx = [], [], 0
    for s in seqs:
        L = len(s["ids"])
        if cur and max(mx, L) * (len(cur) + 1) > tokens_per_mb:
            mbs.append(cur); cur, mx = [], 0
        cur.append(s); mx = max(mx, L)
    if cur:
        mbs.append(cur)
    return mbs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--teacher", default=None)
    ap.add_argument("--init_adapter", default=None, help="start from an SFT LoRA (R4)")
    ap.add_argument("--mode", default="opd", choices=["opd", "grpo", "both"])
    ap.add_argument("--prompts", default="data/train_mix4k.jsonl")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--P", type=int, default=32, help="prompts per step")
    ap.add_argument("--G", type=int, default=4, help="samples per prompt")
    ap.add_argument("--max_new", type=int, default=8192)
    ap.add_argument("--train_len", type=int, default=8192, help="truncate rollouts for loss")
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--grpo_coef", type=float, default=1.0)
    ap.add_argument("--shaped", type=int, default=1)
    ap.add_argument("--r_closed", type=float, default=0.1)
    ap.add_argument("--r_loop", type=float, default=0.5)
    ap.add_argument("--r_len", type=float, default=0.1)
    ap.add_argument("--rollout_temp", type=float, default=0.6)
    ap.add_argument("--tokens_per_mb", type=int, default=32768)
    ap.add_argument("--gpu_mem", type=float, default=0.3)
    ap.add_argument("--eval_every", type=int, default=10**9, help="in-loop eval (off by default: evals run as separate jobs on checkpoints)")
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--eval_data", default="data/dev_gsm8k.jsonl")
    ap.add_argument("--eval_max", type=int, default=8192)
    ap.add_argument("--eval_limit", type=int, default=None)
    ap.add_argument("--save_every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tmp = out / "_live"; tmp.mkdir(exist_ok=True)

    from vllm.lora.request import LoRARequest
    from vllm import SamplingParams
    eng = Engine(a.student, lora_rank=a.rank, gpu_mem=a.gpu_mem, max_model_len=a.max_new + 1024)
    tok = eng.tok
    end_id = tok.convert_tokens_to_ids("</think>")
    from .gpulock import gpu_startup_lock
    with gpu_startup_lock(need_gb=24):
        student = load_student(a.student, a.rank, adapter=a.init_adapter)
        teacher = load_teacher(a.teacher) if a.mode in ("opd", "both") else None
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / a.warmup))
    log = TrainLogger(a.name, vars(a))
    prompts = read_jsonl(a.prompts)
    random.shuffle(prompts)
    pidx = 0
    t_start = time.time()
    tot_rollout_tokens = 0

    def current_lora(step):
        d = tmp / f"s{step}"
        student.save_pretrained(d)
        return LoRARequest(f"s{step}", step + 1, str(d))

    def evaluate(step, lora):
        rows = read_jsonl(a.eval_data)[:a.eval_limit]
        sp = SamplingParams(n=1, max_tokens=a.eval_max, seed=1234, **SAMPLING)
        res = eng.llm.generate([build_prompt(tok, r["problem"]) for r in rows], sp, lora_request=lora, use_tqdm=False)
        st = [reward_fn(o.outputs[0].text, list(o.outputs[0].token_ids), r["answer"], o.outputs[0].finish_reason,
                        end_id, a)[1] for o, r in zip(res, rows)]
        m = {f"dev/{k}": float(np.mean([s[k] for s in st])) for k in ("correct", "loop", "closed", "hit_max", "len")}
        log.log(m, step)
        print("EVAL", step, m, flush=True)
        return m

    for step in range(a.steps + 1):
        t0 = time.time()
        student.eval()
        lora = current_lora(step)
        if step % a.eval_every == 0 and step > 0:
            evaluate(step, lora)
        if step % a.save_every == 0 or step == a.steps:
            student.save_pretrained(out / f"step{step}")
        if step == a.steps:
            break
        batch = []
        for _ in range(a.P):
            batch.append(prompts[pidx % len(prompts)]); pidx += 1
        ptxt = [build_prompt(tok, r["problem"]) for r in batch]
        pids_list = [tok(p, add_special_tokens=False).input_ids for p in ptxt]
        res = rollout(eng, pids_list, a.G, a.max_new, lora, a.seed * 100000 + step, a.rollout_temp, chunk=a.chunk,
                      max_model_len=a.max_new + 1024)
        t_roll = time.time() - t0
        seqs, stats, rewards = [], [], []
        for r, pids, outs in zip(batch, pids_list, res):
            grp = []
            for c in outs:
                ids = c["ids"]
                text = tok.decode(ids)
                rw, st = reward_fn(text, ids, r["answer"], c["finish"], end_id, a)
                if c["finish"] == "loop_stop":
                    st["loop"] = True
                    if a.shaped:
                        rw = float(st["correct"]) - a.r_loop - a.r_len * len(ids) / a.max_new
                stats.append(st); grp.append(rw)
                seqs.append(dict(ids=(pids + ids)[:len(pids) + a.train_len], start=len(pids), r=rw))
            g = np.array(grp)
            adv = (g - g.mean()) / (g.std() + 1e-4)
            for s_, ad in zip(seqs[-len(grp):], adv):
                s_["adv"] = float(ad)
            rewards += grp
        tot_rollout_tokens += sum(s["len"] for s in stats)
        if step % 5 == 0:  # dump a few rollouts for qualitative inspection
            with open(out / "samples.jsonl", "a") as fsm:
                for r_, outs_ in list(zip(batch, res))[:3]:
                    c_ = outs_[0]
                    fsm.write(json.dumps(dict(step=step, id=r_["id"], gold=r_["answer"], finish=c_["finish"],
                                              len=len(c_["ids"]), tail=tok.decode(c_["ids"][-600:]))) + "\n")
        # ---- loss
        student.train()
        ntok_total = sum(len(s["ids"]) - s["start"] for s in seqs)
        acc = dict(kl=0., ent=0., pg=0.)
        dec, W = decoder_and_head(student)
        oom = False
        try:
          for mb in micro_batches(seqs, a.tokens_per_mb):
              L = max(len(s["ids"]) for s in mb)
              ids = torch.full((len(mb), L), tok.pad_token_id, dtype=torch.long)
              att = torch.zeros_like(ids)
              msk = torch.zeros(len(mb), L)
              advt = torch.zeros(len(mb), L)
              for i, s in enumerate(mb):
                  n = len(s["ids"])
                  ids[i, :n] = torch.tensor(s["ids"]); att[i, :n] = 1
                  msk[i, s["start"] - 1:n - 1] = 1
                  advt[i, :] = s["adv"]
              ids, att, msk, advt = ids.cuda(), att.cuda(), msk.cuda(), advt.cuda()
              sel = msk.bool()
              tgt = torch.roll(ids, -1, 1)[sel]
              h = dec(input_ids=ids, attention_mask=att).last_hidden_state[sel]
              loss = 0.
              if a.mode in ("opd", "both"):
                  tdec, tW = decoder_and_head(teacher)
                  with torch.no_grad():
                      th = tdec(input_ids=ids, attention_mask=att).last_hidden_state[sel]
                  o = chunked_token_loss(h, W, tgt, torch.ones_like(tgt, dtype=torch.float32), th, tW, kind="rkl")
                  loss = loss + o["loss"]
                  acc["kl"] += float(o["kl"]); acc["ent"] += float(o["ent"])
              if a.mode in ("grpo", "both"):
                  lp = logp_tokens(h, W, tgt, a.rollout_temp)
                  pg = -(advt[sel] * lp).sum()
                  coef = a.grpo_coef if a.mode == "both" else 1.0
                  loss = loss + coef * pg
                  acc["pg"] += float(pg)
              (loss / ntok_total).backward()
        except torch.OutOfMemoryError:
            oom = True  # GPU contention: drop this step's gradient instead of crashing the run
            opt.zero_grad(set_to_none=True)
            h = th = o = lp = pg = loss = ids = att = msk = advt = None  # release activations
            torch.cuda.empty_cache()
            print(f"step {step}: OOM in loss, step skipped", flush=True)
        if not oom:
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        else:
            gn = torch.tensor(float("nan"))
        m = {"train/reward": float(np.mean(rewards)),
             "train/correct": float(np.mean([s["correct"] for s in stats])),
             "train/loop": float(np.mean([s["loop"] for s in stats])),
             "train/closed": float(np.mean([s["closed"] for s in stats])),
             "train/hit_max": float(np.mean([s["hit_max"] for s in stats])),
             "train/len": float(np.mean([s["len"] for s in stats])),
             "train/grad_norm": float(gn), "train/step_s": time.time() - t0, "train/rollout_s": t_roll,
             "train/rollout_tokens_total": tot_rollout_tokens,
             "train/gpu_hours": (time.time() - t_start) / 3600}
        if teacher is not None:
            m["train/rkl"] = acc["kl"] / ntok_total
            m["train/entropy"] = acc["ent"] / ntok_total
        if a.mode != "opd":
            m["train/pg"] = acc["pg"] / ntok_total
        log.log(m, step + 1)
        print(step + 1, {k: round(v, 4) for k, v in m.items()}, flush=True)
        shutil.rmtree(tmp / f"s{step}", ignore_errors=True)
        del seqs
        torch.cuda.empty_cache()
    student.save_pretrained(out / "final")
    json.dump(vars(a) | dict(seconds=time.time() - t_start, rollout_tokens=tot_rollout_tokens),
              open(out / "train_meta.json", "w"), indent=1)
    log.close()


if __name__ == "__main__":
    main()
