"""Wikitext-2 test perplexity sanity check: python -m src.ppl model1 model2 ..."""
import sys, json, torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
d = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
ids = tok("\n\n".join(d["text"]), return_tensors="pt").input_ids[0][: 2048 * 40]
res = {}
for p in sys.argv[1:]:
    m = AutoModelForCausalLM.from_pretrained(p, dtype=torch.bfloat16, device_map="cuda").eval()
    nll = 0.0
    with torch.no_grad():
        for i in range(0, len(ids), 2048):
            x = ids[i:i + 2048].unsqueeze(0).cuda()
            nll += m(x, labels=x).loss.item()
    res[p] = round(float(torch.tensor(nll / (len(ids) // 2048)).exp()), 2)
    print(p, res[p], flush=True)
    del m; torch.cuda.empty_cache()
