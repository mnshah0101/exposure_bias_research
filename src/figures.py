"""Paper figures. python -m src.figures [fig1 fig2 ...]"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .common import RUNS, FIGS
from .vizstyle import setup, save, PAL, METHOD, TEXT2


def M(run):
    p = RUNS / run / "metrics.json"
    return json.load(open(p)) if p.exists() else None


def fig1():
    """Damage + calibration dial on GSM8K-test200 (16k): accuracy / loop rate / hit-max / mean length."""
    from .common import read_jsonl
    ids200 = {r["id"] for r in read_jsonl("data/gsm8k_test200.jsonl")}

    def sub(run):  # metrics of a full GSM8K-test run restricted to the same 200 problems
        d = pd.read_csv(RUNS / run / "records.csv"); d = d[d.id.isin(ids200)]
        return dict(acc=d.correct.mean(), loop_rate=d.loop.mean(), hit_max_rate=d.hit_max.mean(), mean_tokens=d.n_tokens.mean())
    rows = [("FP", "E1.0_fp1.7b_gsm200", "FP"),
            ("W4 g128", "E1.1_q1.7b_w4g128_gsm200", "wikitext"), ("W4 g128", "SUB:P2_q1.7b_w4g128_sg_gsm8k", "selfgen"),
            ("W3 g128", "E1.1_q1.7b_w3g128_gsm200", "wikitext"), ("W3 g128", "SUB:P2_q1.7b_w3g128_sg_gsm8k", "selfgen"),
            ("W2 g64", None, "wikitext"), ("W2 g64", "E1.3_q1.7b_w2g64_sg_gsm200", "selfgen"),
            ("W2 g32", None, "wikitext"), ("W2 g32", "E1.3_q1.7b_w2g32_sg_gsm200", "selfgen")]
    collapse = {"acc": 0.0, "loop_rate": np.nan, "hit_max_rate": 1.0, "mean_tokens": np.nan}
    data = []
    for lab, run, cal in rows:
        m = (sub(run[4:]) if run.startswith("SUB:") else M(run)) if run else collapse
        data.append(dict(label=lab, calib=cal, **{k: m[k] for k in ("acc", "loop_rate", "hit_max_rate", "mean_tokens")}))
    df = pd.DataFrame(data)
    setup()
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.1))
    x = np.arange(len(df))
    col = {"FP": PAL[0], "wikitext": "#9c9c9c", "selfgen": PAL[1]}
    panels = [("acc", "Accuracy (%)", 100), ("loop_rate", "Loop rate, D* (%)", 100), ("mean_tokens", "Mean tokens (k)", 1e-3)]
    for ax, (k, title, sc) in zip(axs, panels):
        ax.set_ylim(0, {"acc": 100, "loop_rate": 60, "mean_tokens": 8}[k])
        for i, r in df.iterrows():
            v = r[k] * sc
            if np.isnan(v) or (k == "acc" and r.calib == "wikitext" and v == 0):
                ax.text(i, ax.get_ylim()[1] * 0.02 if k != "acc" else 1.5, "collapse", rotation=90,
                        ha="center", va="bottom", fontsize=6, color=TEXT2)
                continue
            ax.bar(i, v, width=0.7, color=col[r.calib], edgecolor="white", linewidth=1)
        ax.set_title(title, loc="left")
        ax.set_xticks(x, [f"{l}" for l in df.label], rotation=45, ha="right")
        ax.grid(axis="x", visible=False)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=col["FP"], label="FP (bf16)"), Patch(color=col["wikitext"], label="GPTQ, WikiText calib."),
                        Patch(color=col["selfgen"], label="GPTQ, self-generated reasoning calib.")],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.2))
    fig.suptitle("Qwen3-1.7B, GPTQ, GSM8K (200), 16k budget", x=0.01, ha="left", fontsize=8.5, y=1.04)
    save(fig, "fig1_dial")




# ----------------------------------------------------------------------------- result figures
CATS = [("closed_correct", "Closed, correct", "#257de0"), ("closed_wrong", "Closed, wrong", "#9c9c9c"),
        ("unclosed", "Unclosed", "#f2a600"), ("budget_exhausted", "Budget exhausted (no loop)", "#6a4ce2"),
        ("loop", "Repetition loop", "#f47230")]


def fig_failure(methods, name, title):
    """methods: list of (label, run_dir). 100%-stacked failure-mode bars."""
    setup()
    fig, ax = plt.subplots(figsize=(3.4, 0.32 * len(methods) + 0.9))
    for i, (lab, run) in enumerate(methods[::-1]):
        df = pd.read_csv(RUNS / run / "records.csv")
        left = 0
        for c, cl, colr in CATS:
            v = (df.category == c).mean() * 100
            ax.barh(i, v, left=left, color=colr, edgecolor="white", linewidth=1, height=0.7)
            if v >= 8:
                ax.text(left + v / 2, i, f"{v:.0f}", ha="center", va="center", fontsize=6, color="white")
            left += v
    ax.set_yticks(range(len(methods)), [m[0] for m in methods[::-1]])
    ax.set_xlim(0, 100); ax.set_xlabel("% of traces"); ax.grid(axis="y", visible=False)
    ax.set_title(title, loc="left")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=c, label=l) for _, l, c in CATS], loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.32 + 0.025 * len(methods)), fontsize=6)
    save(fig, name)


def fig_survival(methods, name, title, maxtok=8192):
    """P(no loop detected by token t) — Kaplan-Meier style (traces that end are censored)."""
    setup()
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    t = np.arange(0, maxtok + 1, 64)
    for lab, run in methods:
        df = pd.read_csv(RUNS / run / "records.csv")
        ev = df.t_fire.fillna(np.inf).values
        end = np.minimum(df.n_tokens.values, maxtok)
        surv, S = [], 1.0
        prev = 0
        for x in t:
            at_risk = ((ev > prev) & (end > prev)).sum()
            d = ((ev > prev) & (ev <= x)).sum()
            if at_risk > 0:
                S *= 1 - d / at_risk
            surv.append(S); prev = x
        c, mk = METHOD.get(lab, ("#666666", "o"))
        ax.plot(t, np.array(surv) * 100, color=c, label=lab)
    ax.set_xlabel("tokens generated"); ax.set_ylabel("% traces not yet looping")
    ax.set_ylim(0, 102); ax.set_title(title, loc="left"); ax.legend(loc="lower left")
    save(fig, name)


def fig_pareto(points, name, title, budgets=(2048, 4096, None)):
    """points: list of (label, kind, path, bytes). kind='run' (budget curve from records) or
    'fallback' (path = (qrun, fprun)). x = mean compute per problem (GB·tok), y = accuracy."""
    from .fallback import simulate_restart
    setup()
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    rows = []
    for lab, kind, path, by in points:
        xs, ys = [], []
        for B in budgets:
            if kind == "run":
                df = pd.read_csv(RUNS / path / "records.csv")
                acc = df[f"acc@{B}"].mean() if B else df.correct.mean()
                tok = df[f"tok@{B}"].mean() if B else df.n_tokens.mean()
                x = tok * by / 1e9
            else:
                _, s = simulate_restart(RUNS / path[0], RUNS / path[1], budget=B)
                acc, x = s["acc"], s["compute_GBtok_per_problem"]
            xs.append(x / 1e3); ys.append(acc * 100)
            rows.append(dict(method=lab, budget=B or "full", acc=acc, compute_kGBtok=x / 1e3))
        c, mk = METHOD.get(lab, ("#666666", "o"))
        ax.plot(xs, ys, color=c, marker=mk, markersize=5, label=lab, markeredgecolor="white", markeredgewidth=0.8)
        ax.annotate(lab, (xs[-1], ys[-1]), xytext=(4, 0), textcoords="offset points", fontsize=6, color=TEXT2, va="center")
    ax.set_xlabel("compute per problem (10³ GB·token; budgets 2k → 4k → full)")
    ax.set_ylabel("accuracy (%)"); ax.set_title(title, loc="left")
    ax.legend(loc="lower right", fontsize=6)
    pd.DataFrame(rows).to_csv(FIGS / f"{name}.csv", index=False)
    save(fig, name)


def dev_baselines():
    from .metrics import model_bytes_of
    qb = model_bytes_of("models/q1.7b_w2g32_sg"); fb = 3441149952
    fig_failure([("FP (bf16)", "D_fp1.7b_dev400"), ("2-bit", "D_q1.7b_dev400")], "dev_failure", "dev400, 8k budget")
    fig_survival([("FP (bf16)", "D_fp1.7b_dev400"), ("2-bit", "D_q1.7b_dev400")], "dev_survival", "Loop onset, dev400")
    fig_pareto([("FP (bf16)", "run", "D_fp1.7b_dev400", fb), ("2-bit", "run", "D_q1.7b_dev400", qb),
                ("2-bit + fallback", "fallback", ("D_q1.7b_dev400", "D_fp1.7b_dev400"), qb)],
               "dev_pareto", "Accuracy vs compute, dev400")



DEV = [  # (label, run, adapter?)  -- dev400 unless noted
    ("FP (bf16)", "D_fp1.7b_dev400", False), ("2-bit", "D_q1.7b_dev400", False),
    ("R1 SFT", "D_R1sft_dev400", True), ("R1-KD", "D_R1kd_dev400", True),
    ("R5 Rescue", "D_R5rescue_dev400", True), ("R5 Rescue+SFT", "D_R5mix_dev400", True),
]


def dev_table():
    from .metrics import model_bytes_of, analyze_run
    from .fallback import simulate_restart
    qb = model_bytes_of("models/q1.7b_w2g32_sg"); fb = 3441149952; lora_b = 69730304 * 2
    rows = []
    for lab, run, ad in DEV:
        if not (RUNS / run / "gen_config.json").exists():
            continue
        if not (RUNS / run / "records.csv").exists():
            analyze_run(RUNS / run, log=False)
        df = pd.read_csv(RUNS / run / "records.csv")
        by = fb if lab.startswith("FP") else qb + (lora_b if ad else 0)
        rows.append(dict(method=lab, acc=df.correct.mean() * 100, loop=df.loop.mean() * 100, hit_max=df.hit_max.mean() * 100,
                         closed=df.closed.mean() * 100, tok=df.n_tokens.mean(), compute=df.n_tokens.mean() * by / 1e12,
                         acc2k=df["acc@2048"].mean() * 100, acc4k=df["acc@4096"].mean() * 100))
    _, s = simulate_restart(RUNS / "D_q1.7b_dev400", RUNS / "D_fp1.7b_dev400")
    rows.insert(2, dict(method="2-bit + fallback", acc=s["acc"] * 100, loop=np.nan, hit_max=np.nan, closed=np.nan,
                        tok=s["mean_tok_q"] + s["mean_tok_fp"], compute=s["compute_GBtok_per_problem"] / 1e3, acc2k=np.nan, acc4k=np.nan))
    t = pd.DataFrame(rows)
    t.to_csv(FIGS / "dev_table.csv", index=False)
    print(t.round(1).to_string(index=False))
    return t



def fig_diag(run="E3_diag_base", name="fig_diag"):
    """Exposure-bias diagnostic: (a) KL(student||teacher) by position along teacher vs student trajectories;
    (b) around loop onset: KL and teacher log-prob of the student's token."""
    d = json.load(open(RUNS / run / "diag.json"))
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.3))
    trajc = {"teacher_traj": (PAL[0], "o", "FP-teacher trajectories"), "student_traj": (PAL[1], "s", "2-bit-student trajectories")}
    for k, (c, mk, lab) in trajc.items():
        kl, cnt = d[k]["kl_by_pos"]
        kl, cnt = np.array(kl, float), np.array(cnt, float)
        ok = cnt >= 10
        x = (np.arange(len(kl)) * 256 + 128)[ok]
        ax[0].plot(x, kl[ok], color=c, marker=mk, markevery=4, ms=4, label=lab)
    ax[0].set_xlabel("position in reasoning trace (tokens)"); ax[0].set_ylabel("KL(student || teacher) per token")
    ax[0].set_title("(a) divergence along trajectories"); ax[0].legend(loc="upper right"); ax[0].set_ylim(bottom=0)
    pre = d["student_traj"]["preloop"]
    x = np.arange(len(pre["kl"])) - 1024
    sm = lambda a: np.convolve(np.array(a, float), np.ones(64) / 64, mode="same")
    ax[1].plot(x[32:-32], sm(pre["kl"])[32:-32], color=PAL[4], label="KL(student || teacher)")
    ax[1].plot(x[32:-32], -sm(pre["tlp"])[32:-32], color=PAL[6], label="teacher surprisal of student token")
    ax[1].axvline(0, color=TEXT2, lw=1, ls="--"); ax[1].text(8, ax[1].get_ylim()[1] * 0.92, "loop onset", fontsize=7, color=TEXT2)
    ax[1].set_xlabel("tokens relative to loop onset"); ax[1].set_ylabel("nats per token")
    ax[1].set_title(f"(b) around loop onset (n={d['student_traj']['preloop_n']} loops)"); ax[1].legend(loc="lower left"); ax[1].set_ylim(bottom=0)
    fig.tight_layout(); save(fig, name)


FRONTIER_MODELS = [  # (label, color idx, marker, linestyle, {bench: run}, bytes key, adapter)
    ("FP16 (3.44 GB)", 0, "o", "-", {"gsm8k": "P2_fp1.7b_gsm8k", "math500": "P2_fp1.7b_math500"}, "fp", False),
    ("4-bit (1.35 GB)", 2, "D", "-", {"gsm8k": "P2_q1.7b_w4g128_sg_gsm8k", "math500": "P2_q1.7b_w4g128_sg_math500"}, "models/q1.7b_w4g128_sg", False),
    ("3-bit (1.18 GB)", 6, "s", "--", {"gsm8k": "P2_q1.7b_w3g128_sg_gsm8k", "math500": "P2_q1.7b_w3g128_sg_math500"}, "models/q1.7b_w3g128_sg", False),
    ("3-bit + repair", 6, "s", "-", {"gsm8k": "P5_w3_R1ep3_gsm8k", "math500": "P5_w3_R1ep3_math500"}, "models/q1.7b_w3g128_sg", True),
    ("4-bit + repair", 2, "D", ":", {"gsm8k": "P5_w4_R1ep3_gsm8k", "math500": "P5_w4_R1ep3_math500"}, "models/q1.7b_w4g128_sg", True),
    ("2-bit (1.07 GB)", 1, "^", "--", {"gsm8k": "P2_q1.7b_gsm8k", "math500": "P2_q1.7b_math500"}, "models/q1.7b_w2g32_sg", False),
    ("2-bit + repair", 1, "^", "-", {"gsm8k": "P5_R5mix_ep3_gsm8k", "math500": "P5_R5mix_ep3_math500"}, "models/q1.7b_w2g32_sg", True),
]


def frontier_points(bench):
    from .metrics import model_bytes_of
    out = {}
    for lab, ci, mk, ls, runs, bk, ad in FRONTIER_MODELS:
        r = runs.get(bench)
        if not r or not (RUNS / r / "records.csv").exists():
            continue
        b = 3441149952 if bk == "fp" else model_bytes_of(bk) + (69730304 * 2 if ad else 0)
        d = pd.read_csv(RUNS / r / "records.csv")
        cfg = json.load(open(RUNS / r / "gen_config.json"))
        B = sorted(int(x) for x in cfg["budgets"].split(",") if x)
        pts = [(B_, d[f"tok@{B_}"].mean() * b / 1e12, d[f"acc@{B_}"].mean() * 100) for B_ in B]
        pts.append(("full", d.n_tokens.mean() * b / 1e12, d.correct.mean() * 100))
        out[lab] = pts
    return out


def fig_frontier(name="fig_frontier"):
    from .fallback import simulate_restart
    benches = [("gsm8k", "GSM8K-test", ("P2_q1.7b_gsm8k", "P2_fp1.7b_gsm8k")),
               ("math500", "MATH-500", ("P2_q1.7b_math500", "P2_fp1.7b_math500"))]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.7))
    rows = []
    for ax, (bk, title, fbr) in zip(axes, benches):
        P = frontier_points(bk)
        for lab, ci, mk, ls, *_ in FRONTIER_MODELS:
            if lab not in P:
                continue
            pts = sorted(P[lab], key=lambda t: t[1])
            x = [p[1] for p in pts]; y = [p[2] for p in pts]
            ax.plot(x, y, color=PAL[ci], ls=ls, marker=mk, ms=3.5, lw=1.6, label=lab,
                    mfc="white" if ls == "--" else PAL[ci], mew=1.2)
            rows += [dict(bench=bk, model=lab, budget=p[0], gbtok_k=p[1], acc=p[2]) for p in pts]
        for commit, mk in ((True, "X"), (False, "P")):
            _, s = simulate_restart(RUNS / fbr[0], RUNS / fbr[1], commit=commit)
            lab = "fallback (commit)" if commit else "fallback (always FP)"
            ax.scatter([s["compute_GBtok_per_problem"] / 1e3], [s["acc"] * 100], marker=mk, s=40, color=PAL[3],
                       edgecolor="white", linewidth=0.8, zorder=5, label=lab)
            rows.append(dict(bench=bk, model=lab, budget="full", gbtok_k=s["compute_GBtok_per_problem"] / 1e3, acc=s["acc"] * 100))
        ax.set_xscale("log"); ax.set_title(title)
        from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
        ax.xaxis.set_major_locator(FixedLocator([0.25, 0.5, 1, 2, 4, 8, 16]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}k"))
        ax.set_xlabel("compute per problem (GB·tok, log)")
        ax.set_ylim(0, 100) if bk == "math500" else ax.set_ylim(30, 95)
    axes[0].set_ylabel("accuracy (%)")
    seen = {}
    for ax in axes:
        for h_, l_ in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l_, h_)
    order = [m[0] for m in FRONTIER_MODELS] + ["fallback (commit)", "fallback (always FP)"]
    l = [x for x in order if x in seen]; h = [seen[x] for x in l]
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.16), fontsize=6.5)
    fig.tight_layout(); save(fig, name)
    pd.DataFrame(rows).to_csv(FIGS / f"{name}.csv", index=False)

if __name__ == "__main__":
    for f in (sys.argv[1:] or ["fig1"]):
        globals()[f]()
    print("ok")
