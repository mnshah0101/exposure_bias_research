"""E1.D: calibrate loop detector. Negatives: FP closed-correct traces. Positives: quantized traces that
hit the token budget (unambiguous runaway generations). Reports FPR/TPR over (n,k,W,quote-filter)."""
import itertools, json, sys
import pandas as pd
from .common import read_jsonl
from .detect import detect, prompt_quote_filter
from .metrics import get_tok
tok = get_tok()
probs = {r["id"]: r["problem"] for f in ["data/gsm8k_test.jsonl", "data/math500.jsonl"] for r in read_jsonl(f)}
fp_dir, q_dirs = sys.argv[1], sys.argv[2:]
neg = [r for r in read_jsonl(f"{fp_dir}/gen.jsonl.gz") if r["finish"] == "stop"]
pos = [r for d in q_dirs for r in read_jsonl(f"{d}/gen.jsonl.gz") if r["finish"] == "length"]
qcl = [r for d in q_dirs for r in read_jsonl(f"{d}/gen.jsonl.gz") if r["finish"] == "stop"]
print(len(neg), "neg", len(pos), "pos", len(qcl), "quant-closed")
rows = []
for n, k, W, qf in itertools.product([20, 32, 64], [4, 6, 10], [1024, 2048], [0, 1]):
    def rate(R):
        c = 0
        for r in R:
            ids = r["token_ids"]
            ig = prompt_quote_filter(tok, ids, probs[r["id"]], n=n) if qf else None
            c += detect(ids, n=n, k=k, window=W, ignore=ig)[0]
        return c / max(1, len(R))
    rows.append(dict(n=n, k=k, W=W, quote_filter=qf, fpr=rate(neg), tpr=rate(pos), q_closed_rate=rate(qcl)))
    print(rows[-1], flush=True)
df = pd.DataFrame(rows)
df.to_csv("runs/E1.D_detector_sweep.csv", index=False)
