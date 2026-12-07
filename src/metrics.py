"""Per-trace analysis (failure taxonomy, overthinking, budget curves) + aggregation + MLflow logging.

python -m src.metrics runs/E1_fp [--model_bytes 3.4e9] [--name E1_fp] [--tags k=v,...]
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .common import FORCE_PHRASE, read_jsonl
from .detect import detect
from .grade import is_equiv, extract_answer, split_think
from .data import last_boxed

LOOP_CFG = dict(n=32, k=6, window=1024)    # D*: calibrated in E1.D (0% FPR on FP, 97.5% TPR on runaways)
LOOP_CFG_A = dict(n=20, k=4, window=1024)  # D_A: Alimaskina et al. (2026), reported for comparability
_TOK = {}


def get_tok(name="Qwen/Qwen3-1.7B"):
    if name not in _TOK:
        from transformers import AutoTokenizer
        _TOK[name] = AutoTokenizer.from_pretrained(name)
    return _TOK[name]


_CAND = re.compile(r"\\boxed\{|answer is[:\s]*\$?\\?\(?\s*([^\s\$\.,]+)|=\s*\$?([\-\d\.,/\\{}a-z]+)\$?\s*(?:\.|\n)")


def candidates(text):
    """(char_pos, answer_str) candidate answers in order of appearance."""
    out = []
    for m in _CAND.finditer(text):
        if m.group(0).startswith("\\boxed"):
            b = last_boxed(text[m.start():m.start() + 400])
            if b is not None:
                out.append((m.start(), b))
        else:
            v = m.group(1) or m.group(2)
            if v:
                out.append((m.start(), v.rstrip(".,")))
    return out


def char_to_tok(tok, ids):
    pieces = tok.batch_decode([[t] for t in ids])
    return np.cumsum([len(p) for p in pieces])


def analyze_record(r, tok, budgets=()):
    ids = r["token_ids"]
    text = r["text"]
    end_id = tok.convert_tokens_to_ids("</think>")
    closed = end_id in ids
    close_pos = ids.index(end_id) if closed else None
    fired, t_fire, loop_start = detect(ids, **LOOP_CFG)
    loop_A = detect(ids, **LOOP_CFG_A)[0]
    pred = extract_answer(text)
    correct = is_equiv(pred, r["gold"])
    hit_max = r["finish"] == "length"
    if fired:
        cat = "loop"
    elif hit_max:
        cat = "budget_exhausted"
    elif not closed:
        cat = "unclosed"
    elif correct:
        cat = "closed_correct"
    else:
        cat = "closed_wrong"
    think_text = split_think(text)[0]
    cands = candidates(think_text)
    first_any = cands[0][0] if cands else None
    first_ok = next((p for p, a in cands if is_equiv(a, r["gold"])), None)
    cum = None
    ttfa = t_first_correct = None
    if first_any is not None:
        cum = char_to_tok(tok, ids[:close_pos] if closed else ids)
        ttfa = int(np.searchsorted(cum, first_any))
        if first_ok is not None:
            t_first_correct = int(np.searchsorted(cum, first_ok))
    think_len = close_pos if closed else len(ids)
    out = dict(id=r["id"], sample=r["sample"], gold=r["gold"], pred=pred, correct=bool(correct),
               n_tokens=len(ids), think_len=think_len, closed=closed, hit_max=hit_max,
               loop=fired, loop_A=loop_A, t_fire=t_fire, loop_start=loop_start, category=cat,
               ttfa=ttfa, t_first_correct=t_first_correct,
               overthink=(think_len - t_first_correct) if t_first_correct is not None else None,
               commit_gap=((think_len - ttfa) / max(think_len, 1)) if ttfa is not None else None,
               loop_before_answer=bool(fired and (ttfa is None or t_fire < ttfa)))
    # budget curve
    forced = r.get("forced", {})
    for B in budgets:
        if len(ids) <= B:
            ok, used = correct, len(ids)
        elif closed and close_pos < B:
            ok, used = is_equiv(extract_answer(tok.decode(ids[:B])), r["gold"]), B
        elif str(B) in forced:
            f = forced[str(B)]
            ok, used = is_equiv(last_boxed(f["text"]), r["gold"]), B + f["n_tokens"]
        else:
            ok, used = False, B
        out[f"acc@{B}"] = bool(ok)
        out[f"tok@{B}"] = used
        out[f"loop@{B}"] = bool(fired and t_fire <= B)
    return out


def bootstrap_ci(x, n=2000, seed=0):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def summarize(df, model_bytes=None, budgets=()):
    s = dict(n=len(df), acc=df.correct.mean(), loop_rate=df.loop.mean(), loop_rate_A=df.loop_A.mean(), hit_max_rate=df.hit_max.mean(),
             think_closed_rate=df.closed.mean(), mean_tokens=df.n_tokens.mean(),
             median_tokens=df.n_tokens.median(), mean_think=df.think_len.mean(),
             loop_before_answer_rate=df.loop_before_answer.mean())
    s["acc_ci_lo"], s["acc_ci_hi"] = bootstrap_ci(df.correct)
    s["loop_ci_lo"], s["loop_ci_hi"] = bootstrap_ci(df.loop)
    for c in ["loop", "budget_exhausted", "unclosed", "closed_wrong", "closed_correct"]:
        s[f"cat_{c}"] = (df.category == c).mean()
    ov = df.overthink.dropna()
    s["overthink_mean"] = ov.mean() if len(ov) else np.nan
    s["overthink_median"] = ov.median() if len(ov) else np.nan
    cg = df.commit_gap.dropna()
    s["commit_gap_mean"] = cg.mean() if len(cg) else np.nan
    if model_bytes:
        s["model_GB"] = model_bytes / 1e9
        s["compute_GBtok_per_problem"] = df.n_tokens.mean() * model_bytes / 1e9
    for B in budgets:
        if f"acc@{B}" in df:
            s[f"acc@{B}"] = df[f"acc@{B}"].mean()
            s[f"tok@{B}"] = df[f"tok@{B}"].mean()
            s[f"loop@{B}"] = df[f"loop@{B}"].mean()
    return {k: (float(v) if isinstance(v, (np.floating, np.integer, float, int, bool, np.bool_)) else v)
            for k, v in s.items()}


def model_bytes_of(path):
    p = Path(path) / "q2r_meta.json"
    if p.exists():
        return json.load(open(p))["weight_bytes"]
    return None


def analyze_run(run_dir, budgets=None, model_bytes=None, log=True, name=None, tags=None):
    run_dir = Path(run_dir)
    cfg = json.load(open(run_dir / "gen_config.json"))
    recs = read_jsonl(run_dir / "gen.jsonl.gz")
    tok = get_tok()
    if budgets is None:
        budgets = [int(b) for b in cfg.get("budgets", "").split(",") if b]
    rows = [analyze_record(r, tok, budgets) for r in recs]
    df = pd.DataFrame(rows)
    df.to_csv(run_dir / "records.csv", index=False)
    mb = model_bytes or model_bytes_of(cfg["model"])
    s = summarize(df, mb, budgets)
    s.update({k: cfg[k] for k in ("gen_seconds", "gen_tokens", "tok_per_s") if k in cfg})
    json.dump(s, open(run_dir / "metrics.json", "w"), indent=1)
    if log:
        from .track import log_eval
        log_eval(name or run_dir.name, cfg, s, run_dir, tags=tags)
    return df, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--model_bytes", type=float, default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--tags", default="")
    ap.add_argument("--no_log", action="store_true")
    a = ap.parse_args()
    tags = dict(kv.split("=", 1) for kv in a.tags.split(",") if kv)
    df, s = analyze_run(a.run_dir, model_bytes=a.model_bytes, log=not a.no_log, name=a.name, tags=tags)
    keys = ["n", "acc", "acc_ci_lo", "acc_ci_hi", "loop_rate", "loop_rate_A", "hit_max_rate", "think_closed_rate",
            "mean_tokens", "overthink_median", "commit_gap_mean", "cat_loop", "cat_budget_exhausted",
            "cat_unclosed", "cat_closed_wrong", "cat_closed_correct"]
    print(json.dumps({k: round(s[k], 4) if isinstance(s.get(k), float) else s.get(k) for k in keys}))


if __name__ == "__main__":
    main()
