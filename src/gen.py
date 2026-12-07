"""vLLM generation: thinking-mode traces with token ids, plus budget-forced answers.

python -m src.gen --model Qwen/Qwen3-1.7B --data data/gsm8k_test200.jsonl --n 1 --max_tokens 16384 --out runs/E1_fp
"""
import argparse
import json
import os
import time
from pathlib import Path

from .common import MATH_INSTRUCTION, FORCE_PHRASE, SAMPLING, read_jsonl, write_jsonl, ROOT


def build_prompt(tok, problem):
    msgs = [{"role": "user", "content": f"{problem}\n{MATH_INSTRUCTION}"}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)


def _weights_gb(model):
    import glob, os
    from pathlib import Path
    d = Path(model)
    if not d.exists():
        from huggingface_hub import snapshot_download
        d = Path(snapshot_download(model, allow_patterns=["*.json"]))
    files = glob.glob(str(d / "*.safetensors"))
    return sum(os.path.getsize(os.path.realpath(f)) for f in files) / 2**30


class Engine:
    def __init__(self, model, lora_rank=0, gpu_mem=0.85, max_model_len=34816, tokenizer=None, **kw):
        from vllm import LLM
        self.lora = lora_rank > 0
        extra = dict(enable_lora=True, max_lora_rank=lora_rank, max_loras=2) if self.lora else {}
        from .gpulock import gpu_startup_lock, free_gb
        # Pin KV-cache size explicitly => vLLM skips memory profiling, which is racy with other lanes.
        total = free_gb()[1]
        kv_gb = max(6.0, gpu_mem * total - _weights_gb(model) * (1.0 + 0.1 * self.lora) - 8.0)
        with gpu_startup_lock(need_frac=gpu_mem):
            self.llm = LLM(model=model, tokenizer=tokenizer or model, dtype="bfloat16",
                           kv_cache_memory_bytes=int(kv_gb * 2**30), gpu_memory_utilization=gpu_mem, max_model_len=max_model_len,
                           enable_prefix_caching=True, seed=0, **extra, **kw)
        self.tok = self.llm.get_tokenizer()

    def generate(self, prompts, n=1, max_tokens=16384, seed=0, lora=None, greedy=False, **samp):
        """prompts: list[str] or list[list[int]] (token ids). Returns list (per prompt) of list (per sample) of dict."""
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        sp = dict(SAMPLING)
        sp.update(samp)
        if greedy:
            sp = dict(temperature=0.0)
        params = SamplingParams(n=n, max_tokens=max_tokens, seed=seed, **sp)
        inp = [TokensPrompt(prompt_token_ids=p) if isinstance(p, list) else p for p in prompts]
        outs = self.llm.generate(inp, params, lora_request=lora, use_tqdm=True)
        res = []
        for o in outs:
            res.append([dict(token_ids=list(c.token_ids), text=c.text, finish=c.finish_reason,
                             n_tokens=len(c.token_ids)) for c in o.outputs])
        return res

    def force_answer(self, prompt_ids_list, max_tokens=1024, lora=None):
        """Greedy-ish answer completion after injected FORCE_PHRASE (for budget-truncated traces)."""
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        params = SamplingParams(n=1, max_tokens=max_tokens, temperature=0.6, top_p=0.95, top_k=20, seed=0)
        outs = self.llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompt_ids_list], params,
                                 lora_request=lora, use_tqdm=True)
        return [dict(token_ids=list(o.outputs[0].token_ids), text=o.outputs[0].text) for o in outs]


def run_gen(engine, data_path, n, max_tokens, seed=0, lora=None, limit=None, greedy=False, shard=None, out=None, **samp):
    rows = read_jsonl(data_path)[:limit]
    if shard:  # generate in shards, writing each to disk so a kill loses at most one shard
        recs, st = [], dict(gen_seconds=0.0, gen_tokens=0)
        for k in range(0, len(rows), shard):
            sp = Path(out) / f"shard{k // shard:03d}.jsonl.gz"
            if sp.exists():
                part = read_jsonl(sp)
            else:
                part, s_ = _gen_rows(engine, rows[k:k + shard], n, max_tokens, seed + k, lora, greedy, **samp)
                write_jsonl(sp, part)
                st["gen_seconds"] += s_["gen_seconds"]; st["gen_tokens"] += s_["gen_tokens"]
            recs += part
            print(f"shard {k // shard} done ({len(recs)} recs)", flush=True)
        st["tok_per_s"] = st["gen_tokens"] / max(st["gen_seconds"], 1e-9)
        return recs, st
    return _gen_rows(engine, rows, n, max_tokens, seed, lora, greedy, **samp)


def _gen_rows(engine, rows, n, max_tokens, seed=0, lora=None, greedy=False, **samp):
    prompts = [build_prompt(engine.tok, r["problem"]) for r in rows]
    t0 = time.time()
    outs = engine.generate(prompts, n=n, max_tokens=max_tokens, seed=seed, lora=lora, greedy=greedy, **samp)
    dt = time.time() - t0
    recs = []
    for r, p, os_ in zip(rows, prompts, outs):
        for si, o in enumerate(os_):
            recs.append(dict(id=r["id"], sample=si, gold=r["answer"], prompt=p, **o))
    ntok = sum(x["n_tokens"] for x in recs)
    return recs, dict(gen_seconds=dt, gen_tokens=ntok, tok_per_s=ntok / dt)


def add_forced(engine, recs, budgets, lora=None):
    """For each record and budget B where the trace has not closed </think> within B tokens,
    truncate to B tokens, append FORCE_PHRASE and let the model answer. Stores rec['forced'][B]."""
    tok = engine.tok
    force_ids = tok.encode(FORCE_PHRASE, add_special_tokens=False)
    end_id = tok.convert_tokens_to_ids("</think>")
    jobs, keys = [], []
    for i, r in enumerate(recs):
        r.setdefault("forced", {})
        ids = r["token_ids"]
        close = ids.index(end_id) if end_id in ids else None
        pids = tok.encode(r["prompt"], add_special_tokens=False)
        for B in budgets:
            if close is not None and close < B and (len(ids) <= B or r["finish"] == "stop"):
                continue  # closed in budget: answer segment already present (may be cut if len>B, handled in metrics)
            jobs.append(pids + ids[:B] + force_ids)
            keys.append((i, B))
    if jobs:
        outs = engine.force_answer(jobs, lora=lora)
        for (i, B), o in zip(keys, outs):
            recs[i]["forced"][str(B)] = dict(text=o["text"], n_tokens=len(o["token_ids"]))
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--max_tokens", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--rep_penalty", type=float, default=None)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--budgets", default="")
    ap.add_argument("--lora", default=None)
    ap.add_argument("--lora_rank", type=int, default=64)
    ap.add_argument("--gpu_mem", type=float, default=0.15)
    ap.add_argument("--shard", type=int, default=None)
    a = ap.parse_args()
    samp = {}
    if a.rep_penalty:
        samp["repetition_penalty"] = a.rep_penalty
    if a.temperature is not None:
        samp["temperature"] = a.temperature
    eng = Engine(a.model, lora_rank=a.lora_rank if a.lora else 0, gpu_mem=a.gpu_mem,
                 max_model_len=a.max_tokens + 2048)
    lora = None
    if a.lora:
        from vllm.lora.request import LoRARequest
        lora = LoRARequest("adapter", 1, a.lora)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    recs, stats = run_gen(eng, a.data, a.n, a.max_tokens, a.seed, lora, a.limit, a.greedy, shard=a.shard, out=a.out, **samp)
    if a.budgets:
        add_forced(eng, recs, [int(b) for b in a.budgets.split(",")], lora=lora)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "gen.jsonl.gz", recs)
    cfg = vars(a) | stats
    json.dump(cfg, open(out / "gen_config.json", "w"), indent=1)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
