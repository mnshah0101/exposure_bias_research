"""Loop-detect -> full-precision fallback baselines, compute-accounted.

Variants (all use the same online-equivalent detector; it fires at token t_fire):
  restart  (Alimaskina +L): if a parseable answer appeared before t_fire -> commit it; else FP solves
           from scratch. FP-from-scratch == an independent FP trace for that problem, so we reuse the FP
           run's records (no new generation needed).
  continue : FP continues from the 2-bit prefix truncated at the loop start (needs FP generation).

Compute (GB*tok) = t_2bit * bytes_2bit + t_fp * bytes_fp   (prefill ignored: compute-bound & cheap)

python -m src.fallback --q runs/E1.1_q1.7b_w2g64_gsm200 --fp runs/E1.0_fp1.7b_gsm200 --variant restart
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import read_jsonl, write_jsonl, FORCE_PHRASE
from .data import last_boxed
from .detect import detect
from .grade import is_equiv, split_think
from .metrics import LOOP_CFG, candidates, char_to_tok, get_tok, model_bytes_of, bootstrap_ci


def first_answer_before(tok, ids, t):
    """Last parseable candidate answer in the thinking text before token t (commit rule)."""
    text = tok.decode(ids[:t])
    th = split_think(text)[0]
    c = [a for p, a in candidates(th)]
    b = last_boxed(text)
    if b is not None:
        return b
    return c[-1] if c else None


def simulate_restart(qdir, fpdir, budget=None, det=LOOP_CFG, q_bytes=None, commit=True):
    """Alimaskina-style loop rescue at total generation budget B (None = run's own cap).
    2-bit decodes; if D* fires at t_fire <= B: commit to an answer already present before the loop,
    else restart in FP (FP's own outcome at budget B). If no fire by B: 2-bit outcome at budget B."""
    tok = get_tok()
    qcfg = json.load(open(Path(qdir) / "gen_config.json"))
    bq = q_bytes or model_bytes_of(qcfg["model"])
    bf = json.load(open(Path(qcfg["model"]) / "q2r_meta.json"))["fp_bytes"]
    Q = read_jsonl(Path(qdir) / "gen.jsonl.gz")
    Fdf = pd.read_csv(Path(fpdir) / "records.csv").set_index(["id", "sample"])
    Qdf = pd.read_csv(Path(qdir) / "records.csv").set_index(["id", "sample"])
    accB = (lambda df, k: df.loc[k, f"acc@{budget}"]) if budget else (lambda df, k: df.loc[k, "correct"])
    tokB = (lambda df, k: df.loc[k, f"tok@{budget}"]) if budget else (lambda df, k: df.loc[k, "n_tokens"])
    rows = []
    for r in Q:
        key = (r["id"], r["sample"])
        ids = r["token_ids"]
        fired, t_fire, _ = detect(ids, **det)
        if not fired or (budget and t_fire > budget):
            rows.append(dict(id=r["id"], sample=r["sample"], correct=bool(accB(Qdf, key)),
                             t_q=int(tokB(Qdf, key)), t_fp=0, path="no_fire"))
            continue
        ans = first_answer_before(tok, ids, t_fire) if commit else None
        if ans is not None:
            rows.append(dict(id=r["id"], sample=r["sample"], correct=is_equiv(ans, r["gold"]),
                             t_q=t_fire, t_fp=0, path="commit"))
        else:
            fkey = key if key in Fdf.index else (r["id"], 0)
            rows.append(dict(id=r["id"], sample=r["sample"], correct=bool(accB(Fdf, fkey)),
                             t_q=t_fire, t_fp=int(tokB(Fdf, fkey)), path="fp_restart"))
    df = pd.DataFrame(rows)
    df["compute_GBtok"] = (df.t_q * bq + df.t_fp * bf) / 1e9
    s = dict(acc=df.correct.mean(), fire_rate=(df.path != "no_fire").mean(),
             commit_rate=(df.path == "commit").mean(), fp_rate=(df.path == "fp_restart").mean(),
             mean_tok_q=df.t_q.mean(), mean_tok_fp=df.t_fp.mean(),
             compute_GBtok_per_problem=df.compute_GBtok.mean(), bytes_q=bq, bytes_fp=bf)
    s["acc_ci_lo"], s["acc_ci_hi"] = bootstrap_ci(df.correct)
    return df, {k: float(v) for k, v in s.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", required=True)
    ap.add_argument("--fp", required=True)
    ap.add_argument("--variant", default="restart")
    ap.add_argument("--out", default=None)
    ap.add_argument("--budget", type=int, default=None)
    a = ap.parse_args()
    df, s = simulate_restart(a.q, a.fp, budget=a.budget)
    out = Path(a.out or (Path(a.q) / f"fallback_{a.variant}_B{a.budget}"))
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "records.csv", index=False)
    json.dump(s, open(out / "metrics.json", "w"), indent=1)
    print(json.dumps({k: round(v, 4) for k, v in s.items()}))


if __name__ == "__main__":
    main()
