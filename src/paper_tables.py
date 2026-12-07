"""Builds the paper's main test table (GSM8K-test, MATH-500) from run records -> figures/table_main.csv + .tex rows."""
import json
import pandas as pd
from .common import RUNS, FIGS
from .metrics import model_bytes_of
from .fallback import simulate_restart

LB = 69730304 * 2
ROWS = [  # label, gsm run, math run, bytes key, adapter
    ("FP16", "P2_fp1.7b_gsm8k", "P2_fp1.7b_math500", "fp", False),
    ("2-bit", "P2_q1.7b_gsm8k", "P2_q1.7b_math500", "models/q1.7b_w2g32_sg", False),
    ("2-bit + fallback (commit)", "FB:1", "FB:1", None, False),
    ("2-bit + fallback (always FP)", "FB:0", "FB:0", None, False),
    ("2-bit + SFT", "P5_R1sft_ep3_gsm8k", "P5_R1sft_ep3_math500", "models/q1.7b_w2g32_sg", True),
    ("2-bit + Rescue-mix", "P5_R5mix_ep3_gsm8k", "P5_R5mix_ep3_math500", "models/q1.7b_w2g32_sg", True),
    ("2-bit + SFT→GRPO", "P5_R4b_gsm8k", "P5_R4b_math500", "models/q1.7b_w2g32_sg", True),
    ("3-bit", "P2_q1.7b_w3g128_sg_gsm8k", "P2_q1.7b_w3g128_sg_math500", "models/q1.7b_w3g128_sg", False),
    ("3-bit + SFT", "P5_w3_R1ep3_gsm8k", "P5_w3_R1ep3_math500", "models/q1.7b_w3g128_sg", True),
    ("3-bit + Rescue-mix", "P5_w3_R5mix_ep3_gsm8k", "P5_w3_R5mix_ep3_math500", "models/q1.7b_w3g128_sg", True),
    ("4-bit", "P2_q1.7b_w4g128_sg_gsm8k", "P2_q1.7b_w4g128_sg_math500", "models/q1.7b_w4g128_sg", False),
    ("4-bit + SFT", "P5_w4_R1ep3_gsm8k", "P5_w4_R1ep3_math500", "models/q1.7b_w4g128_sg", True),
]
FB = {"gsm": ("P2_q1.7b_gsm8k", "P2_fp1.7b_gsm8k"), "math": ("P2_q1.7b_math500", "P2_fp1.7b_math500")}


def cell(run, bk, ad, which):
    if run.startswith("FB:"):
        q, f = FB[which]
        _, s = simulate_restart(RUNS / q, RUNS / f, commit=run.endswith("1"))
        return dict(acc=s["acc"] * 100, loop=float("nan"), tok=s["mean_tok_q"] + s["mean_tok_fp"], gbtok=s["compute_GBtok_per_problem"] / 1e3)
    if not (RUNS / run / "metrics.json").exists():
        return None
    m = json.load(open(RUNS / run / "metrics.json"))
    b = 3441149952 if bk == "fp" else model_bytes_of(bk) + (LB if ad else 0)
    return dict(acc=m["acc"] * 100, lo=m["acc_ci_lo"] * 100, hi=m["acc_ci_hi"] * 100, loop=m["loop_rate"] * 100,
                tok=m["mean_tokens"], gbtok=m["mean_tokens"] * b / 1e12, gb=b / 1e9)


def main():
    out = []
    for lab, g, mth, bk, ad in ROWS:
        r = dict(method=lab)
        for k, run in (("gsm", g), ("math", mth)):
            c = cell(run, bk, ad, k)
            for kk, v in (c or {}).items():
                r[f"{k}_{kk}"] = v
        out.append(r)
    df = pd.DataFrame(out)
    df.to_csv(FIGS / "table_main.csv", index=False)
    f = lambda v, d=1: "--" if pd.isna(v) else f"{v:.{d}f}"
    for _, r in df.iterrows():
        print(f"{r['method']} & {f(r.get('gsm_acc'))} & {f(r.get('gsm_loop'),0)} & {f(r.get('gsm_gbtok'))} & "
              f"{f(r.get('math_acc'))} & {f(r.get('math_loop'),0)} & {f(r.get('math_gbtok'))} \\\\")


if __name__ == "__main__":
    main()
