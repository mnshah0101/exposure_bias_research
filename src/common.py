"""Shared constants, paths, IO helpers."""
import gzip
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
RUNS = ROOT / "runs"
FIGS = ROOT / "figures"
for p in (DATA, MODELS, RUNS, FIGS):
    p.mkdir(exist_ok=True)

os.environ.setdefault("HF_HOME", str(ROOT / ".hf"))

MATH_INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."
THINK_END = "</think>"
# Qwen3's official "thinking budget" early-stop phrase (used when forcing an answer at budget).
FORCE_PHRASE = ("\n\nConsidering the limited time by the user, I have to give the solution "
                "based on the thinking directly now.\n</think>\n\n")

# Qwen3 recommended thinking-mode sampling
SAMPLING = dict(temperature=0.6, top_p=0.95, top_k=20)


def read_jsonl(path):
    path = Path(path)
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
