"""Download & normalize benchmarks into data/<name>.jsonl with fields {id, problem, answer}.

python -m src.data   # builds everything
"""
import random
import re

from datasets import load_dataset

from .common import DATA, write_jsonl, read_jsonl


def _gsm8k_answer(s):
    return s.split("####")[-1].strip().replace(",", "")


def last_boxed(s):
    idx = s.rfind("\\boxed")
    if idx < 0:
        idx = s.rfind("\\fbox")
        if idx < 0:
            return None
    i = s.find("{", idx)
    if i < 0:
        return None
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j]
    return None


def build():
    g = load_dataset("openai/gsm8k", "main")
    write_jsonl(DATA / "gsm8k_test.jsonl",
                [dict(id=f"gsm8k-test-{i}", problem=r["question"], answer=_gsm8k_answer(r["answer"]))
                 for i, r in enumerate(g["test"])])
    train = [dict(id=f"gsm8k-train-{i}", problem=r["question"], answer=_gsm8k_answer(r["answer"]))
             for i, r in enumerate(g["train"])]

    m5 = load_dataset("HuggingFaceH4/MATH-500", split="test")
    write_jsonl(DATA / "math500.jsonl",
                [dict(id=f"math500-{i}", problem=r["problem"], answer=r["answer"], level=r["level"],
                      subject=r["subject"], unique_id=r["unique_id"]) for i, r in enumerate(m5)])
    m500_ids = set(r["unique_id"] for r in m5)

    # MATH train (exclude anything in MATH-500)
    mt = load_dataset("EleutherAI/hendrycks_math", "algebra")  # probe availability
    subjects = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra",
                "number_theory", "prealgebra", "precalculus"]
    mtrain = []
    for sub in subjects:
        d = load_dataset("EleutherAI/hendrycks_math", sub, split="train")
        for i, r in enumerate(d):
            a = last_boxed(r["solution"])
            if a is None:
                continue
            mtrain.append(dict(id=f"math-train-{sub}-{i}", problem=r["problem"], answer=a,
                               level=r["level"], subject=sub))
    # MATH-500 is drawn from MATH *test*, so train is disjoint by construction; keep the guard anyway.
    probs500 = set(r["problem"] for r in m5)
    mtrain = [r for r in mtrain if r["problem"] not in probs500]

    aime = []
    a24 = load_dataset("HuggingFaceH4/aime_2024", split="train")
    for i, r in enumerate(a24):
        aime.append(dict(id=f"aime24-{i}", problem=r["problem"], answer=str(r["answer"])))
    try:
        a25 = load_dataset("yentinglin/aime_2025", split="train")
        for i, r in enumerate(a25):
            aime.append(dict(id=f"aime25-{i}", problem=r["problem"], answer=str(r["answer"])))
    except Exception as e:  # noqa
        print("AIME25 unavailable:", e)
    write_jsonl(DATA / "aime.jsonl", aime)

    # train pool + held-out dev (for detector tuning & quick training evals)
    rng = random.Random(0)
    rng.shuffle(train)
    rng.shuffle(mtrain)
    write_jsonl(DATA / "dev_gsm8k.jsonl", train[:200])
    write_jsonl(DATA / "dev_math.jsonl", mtrain[:200])
    write_jsonl(DATA / "train_pool.jsonl", train[200:] + mtrain[200:])
    # fixed 200-problem GSM8K-test subset for Phase-1 dial (as in proposal)
    test = read_jsonl(DATA / "gsm8k_test.jsonl")
    rng2 = random.Random(1)
    write_jsonl(DATA / "gsm8k_test200.jsonl", rng2.sample(test, 200))
    for f in sorted(DATA.glob("*.jsonl")):
        print(f.name, sum(1 for _ in open(f)))


if __name__ == "__main__":
    build()
