"""Stronger fallback baseline ("continue"): 2-bit decodes; when D* fires, the FP model CONTINUES from the
2-bit prefix truncated at the loop start (keeps the 2-bit model's useful reasoning), instead of
restarting from scratch. Optional commit rule (as in the restart variant): if a parseable answer already
appeared before the loop, commit to it and skip FP.

The FP continuation gets a fresh budget of --fp_max tokens (default = the 2-bit run's cap), which is
generous to the baseline. If FP does not close </think> within its budget, an answer is forced.
Compute = t_q(up to t_fire) * bytes_q + t_fp * bytes_fp.

python -m src.fallback_continue --q runs/D_q1.7b_dev400 --fp_model Qwen/Qwen3-1.7B --out runs/D_q1.7b_dev400/fallback_continue
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import read_jsonl, write_jsonl, FORCE_PHRASE
from .detect import detect
from .fallback import first_answer_before
from .grade import grade, is_equiv
from .metrics import LOOP_CFG, model_bytes_of, bootstrap_ci


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", required=True)
    ap.add_argument("--fp_model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fp_max", type=int, default=None)
    ap.add_argument("--commit", type=int, default=1)
    ap.add_argument("--gpu_mem", type=float, default=0.2)
    a = ap.parse_args()
    from .gen import Engine
    qcfg = json.load(open(Path(a.q) / "gen_config.json"))
    cap = a.fp_max or qcfg["max_tokens"]
    bq = model_bytes_of(qcfg["model"])
    bf = json.load(open(Path(qcfg["model"]) / "q2r_meta.json"))["fp_bytes"]
    Q = read_jsonl(Path(a.q) / "gen.jsonl.gz")
    Qdf = pd.read_csv(Path(a.q) / "records.csv").set_index(["id", "sample"])
    eng = Engine(a.fp_model, gpu_mem=a.gpu_mem, max_model_len=qcfg["max_tokens"] + cap + 2048)
    tok = eng.tok
    rows, jobs, jm = [], [], []
    for r in Q:
        ids = r["token_ids"]
        fired, t_fire, s = detect(ids, **LOOP_CFG)
        key = (r["id"], r["sample"])
        if not fired:
            rows.append(dict(id=r["id"], sample=r["sample"], correct=bool(Qdf.loc[key, "correct"]),
                             t_q=int(Qdf.loc[key, "n_tokens"]), t_fp=0, path="no_fire"))
            continue
        if a.commit:
            ans = first_answer_before(tok, ids, t_fire)
            if ans is not None:
                rows.append(dict(id=r["id"], sample=r["sample"], correct=is_equiv(ans, r["gold"]),
                                 t_q=t_fire, t_fp=0, path="commit"))
                continue
        pids = tok(r["prompt"], add_special_tokens=False).input_ids
        jobs.append(pids + ids[:s])
        jm.append(dict(r=r, s=s, t_fire=t_fire, n_prompt=len(pids)))
    print(f"{len(Q)} traces, {len(jobs)} FP continuations", flush=True)
    outs = eng.generate(jobs, n=1, max_tokens=cap, seed=11) if jobs else []
    end_id = tok.convert_tokens_to_ids("</think>")
    force_ids = tok.encode(FORCE_PHRASE, add_special_tokens=False)
    need_force, nf_idx = [], []
    for i, (m, o) in enumerate(zip(jm, outs)):
        o = o[0]
        m["cont"] = o["token_ids"]
        if end_id not in o["token_ids"] and o["finish"] != "stop":
            need_force.append(jobs[i] + o["token_ids"] + force_ids); nf_idx.append(i)
    if need_force:
        forced = eng.force_answer(need_force, max_tokens=512)
        for i, f in zip(nf_idx, forced):
            jm[i]["cont"] = jm[i]["cont"] + force_ids + f["token_ids"]
    for m in jm:
        r = m["r"]
        text = tok.decode(r["token_ids"][:m["s"]] + m["cont"])
        rows.append(dict(id=r["id"], sample=r["sample"], correct=bool(grade(text, r["gold"])[1]),
                         t_q=m["t_fire"], t_fp=len(m["cont"]), path="fp_continue"))
    df = pd.DataFrame(rows)
    df["compute_GBtok"] = (df.t_q * bq + df.t_fp * bf) / 1e9
    s = dict(acc=df.correct.mean(), fire_rate=(df.path != "no_fire").mean(),
             commit_rate=(df.path == "commit").mean(), fp_rate=(df.path == "fp_continue").mean(),
             mean_tok_q=df.t_q.mean(), mean_tok_fp=df.t_fp.mean(),
             compute_GBtok_per_problem=df.compute_GBtok.mean(), bytes_q=bq, bytes_fp=bf,
             fp_continue_acc=df[df.path == "fp_continue"].correct.mean() if (df.path == "fp_continue").any() else np.nan)
    s["acc_ci_lo"], s["acc_ci_hi"] = bootstrap_ci(df.correct)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "records.csv", index=False)
    json.dump({k: float(v) for k, v in s.items()} | dict(commit=a.commit, fp_max=cap), open(out / "metrics.json", "w"), indent=1)
    print(json.dumps({k: round(float(v), 4) for k, v in s.items()}))


if __name__ == "__main__":
    main()
