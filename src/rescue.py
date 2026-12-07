"""R5 "amortized rescue" data: run the fallback offline on TRAIN prompts and keep its outputs as LoRA
training data, so the FP model is not needed at serve time.

For each student (2-bit) rollout where the loop detector fires, truncate the student's own trace at the
loop start s and let the FP teacher continue from (prompt + student_prefix[:s]). Keep continuations that
are correct, closed and loop-free. SFT then trains ONLY on the teacher continuation tokens
(train_from = s): DAgger-style supervision exactly at the states the student actually reaches.

python -m src.rescue --student_run runs/S_q1.7b_train2k --teacher Qwen/Qwen3-1.7B --out runs/R5_rescue_data
"""
import argparse
import json
from pathlib import Path

from .common import read_jsonl, write_jsonl
from .detect import detect
from .gen import Engine
from .grade import grade
from .metrics import LOOP_CFG


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student_run", required=True)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=2, help="teacher continuations per rescue point")
    ap.add_argument("--max_new", type=int, default=8192)
    ap.add_argument("--min_prefix", type=int, default=64)
    ap.add_argument("--also_budget", type=int, default=1, help="also rescue runaway (hit-max) traces w/o loop")
    ap.add_argument("--gpu_mem", type=float, default=0.2)
    a = ap.parse_args()
    recs = read_jsonl(Path(a.student_run) / "gen.jsonl.gz")
    eng = Engine(a.teacher, gpu_mem=a.gpu_mem, max_model_len=8192 + a.max_new + 1024)
    tok = eng.tok
    jobs, meta = [], []
    n_loop = n_budget = 0
    for r in recs:
        ids = r["token_ids"]
        fired, t_fire, s = detect(ids, **LOOP_CFG)
        if fired:
            n_loop += 1
        elif a.also_budget and r["finish"] == "length":
            n_budget += 1
            s = len(ids) // 2  # runaway without a detectable loop: rescue from the midpoint
        else:
            continue
        s = max(s, a.min_prefix)
        pids = tok(r["prompt"], add_special_tokens=False).input_ids
        jobs.append(pids + ids[:s])
        meta.append((r, s))
    print(f"{len(recs)} student traces: {n_loop} loops, {n_budget} runaways -> {len(jobs)} rescue points", flush=True)
    outs = eng.generate(jobs, n=a.n, max_tokens=a.max_new, seed=7)
    end_id = tok.convert_tokens_to_ids("</think>")
    keep, stats = [], dict(points=len(jobs), cont=0, correct=0, kept=0)
    for (r, s), os_ in zip(meta, outs):
        for o in os_:
            stats["cont"] += 1
            full = r["token_ids"][:s] + o["token_ids"]
            text = tok.decode(full)
            ok = grade(text, r["gold"])[1]
            stats["correct"] += ok
            if not ok or o["finish"] != "stop" or end_id not in full or detect(full, **LOOP_CFG)[0]:
                continue
            stats["kept"] += 1
            keep.append(dict(id=r["id"], sample=0, gold=r["gold"], prompt=r["prompt"], token_ids=full,
                             text=text, finish="stop", n_tokens=len(full), train_from=s))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "gen.jsonl.gz", keep)
    json.dump(vars(a) | stats | dict(n_loop=n_loop, n_budget=n_budget), open(out / "gen_config.json", "w"), indent=1)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
