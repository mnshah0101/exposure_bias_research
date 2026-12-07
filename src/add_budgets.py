"""Add forced-answer budgets to an existing run (no regeneration of traces: only the short forced answers).
Used to extend Pareto curves to small budgets (e.g. FP + budget forcing at 256/512/1024 tokens).

python -m src.add_budgets runs/P2_fp1.7b_gsm8k --budgets 256,512,1024
"""
import argparse
import json
import shutil
from pathlib import Path

from .common import read_jsonl, write_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--budgets", required=True)
    ap.add_argument("--gpu_mem", type=float, default=0.15)
    a = ap.parse_args()
    run = Path(a.run)
    cfg = json.load(open(run / "gen_config.json"))
    old = [int(b) for b in cfg.get("budgets", "").split(",") if b]
    new = [int(b) for b in a.budgets.split(",") if int(b) not in old]
    if not new:
        print("nothing to add"); return
    from .gen import Engine, add_forced
    recs = read_jsonl(run / "gen.jsonl.gz")
    eng = Engine(cfg["model"], lora_rank=cfg.get("lora_rank", 64) if cfg.get("lora") else 0, gpu_mem=a.gpu_mem,
                 max_model_len=max(new) + 4096)
    lora = None
    if cfg.get("lora"):
        from vllm.lora.request import LoRARequest
        lora = LoRARequest("ad", 1, str(Path(cfg["lora"]).resolve()))
    recs = add_forced(eng, recs, new, lora=lora)
    bak = run / "gen.jsonl.gz.bak"
    if not bak.exists():
        shutil.copy(run / "gen.jsonl.gz", bak)
    write_jsonl(run / "gen.jsonl.gz", recs)
    cfg["budgets"] = ",".join(str(b) for b in sorted(old + new))
    json.dump(cfg, open(run / "gen_config.json", "w"), indent=1)
    from .metrics import analyze_run
    analyze_run(run, log=False)
    print("added", new, "->", cfg["budgets"])


if __name__ == "__main__":
    main()
