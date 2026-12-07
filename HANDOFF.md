# Handoff: resuming q2r on a new machine (written 2026-12-07 ~18:00 UTC)

The original 1× B300 machine was shut down mid-way through the scaling track. Every result so far is recorded in
`LEDGER.md` (newest entries at the bottom) and in `runs/*/records.csv` + `metrics.json`.
The paper draft is `report/main.tex` / `main.pdf`.

## What is tracked and what is not
- **Tracked:** code (`src/`), queue tooling, `LEDGER.md`, `RESEARCH_PLAN.md`, `runs/` (generations, records, metrics,
  logs, teacher/calibration/rescue traces), `figures/`, `report/`, `mlruns/`, `tb/`, `data/`.
- **Not tracked:**
  - `models/` (115 GB): quantized models + LoRA adapters.
    - The quantized models are deterministic from code + the tracked calibration traces: run `scripts/rebuild_models.sh`.
    - The LoRA adapters (267 MB each; GitHub's per-file limit is 100 MB) are only needed to *re-evaluate* finished
      repairs, since their results are already in `runs/`. To keep them, upload to a private HF Hub repo or use
      Git LFS. Otherwise retrain them (SFT-ep3 ≈ 1.5 h each at 1.7B).
  - `.hf/` (HF cache, re-downloads automatically) and `.venv/`.

## Setup
```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.lock.txt   # exact versions from the B300 box
source env.sh                     # sets HF_HOME=./.hf, PATH, etc. Paths are now relative to the repo
scripts/rebuild_models.sh         # ~30-40 min: 1.7B W2/W3/W4, 4B W2/W3/W4, 8B W2 (selfgen)
```
- Original box: NVIDIA B300 (275 GB), driver 580.196.07, Python 3.12.3. vLLM version is pinned in `requirements.lock.txt`.
- We ran with **MPS enabled** and 5 queue lanes. ⚠ Under MPS, killing one job mid-kernel can crash every other
  co-resident job (sticky CUDA_ERROR_ILLEGAL_ADDRESS). This is what killed the last two 4B MATH evals.
  Stop lanes and let jobs finish, or accept that all running jobs die together.
- With less GPU memory, use fewer lanes. Six lanes on 275 GB caused OOMs; 8B jobs need more headroom.

## Resume the queue
```bash
cp scripts/resume_queue.txt queue.txt && echo 0 > queue.ptr && : > queue.log
for l in 1 2 3 4 5; do nohup ./qrun.sh $l > /dev/null 2>&1 & done
nohup ./watchdog.sh > /dev/null 2>&1 &    # restarts dead lanes; logs to runs/watchdog.log
```
`scripts/resume_queue.txt` (51 jobs, DEP-gated, so the order is not critical) contains:
1. **4B (in flight when stopped):** W2 and W4 MATH-500 base evals; SFT-ep3 repair at W2/W3/W4 using the tracked FP-4B
   teacher traces `runs/T_fp4b_train4k`; their GSM8K/MATH-500 evals.
2. **1.7B:** rank-16 repair at W4, plus a MATH-500 eval (does a smaller adapter keep the +2.0?).
3. **0.6B (full pipeline):** calibration → W2g32/W3g128/W4g128 → teacher traces → base evals → repair → evals.
4. **8B:** W3/W4 quantization → FP/W2/W3/W4 evals → teacher traces → repair at W2/W3 → evals. Slowest tier; ~20 h on the B300.

The generator scripts are `scripts/queue_scale_{4b,0.6b,8b}.sh`. Every eval now chains `python -m src.metrics`.
(Earlier runs did not, so run `analyze_run` on any `runs/X` lacking `metrics.json`.)

## Where the story stands
See LEDGER E5.5–E6.5 and the "4B" entry at the bottom. In short:
- Repair beats the loop-detect fallback by +30.0 [27.1, 33.0] on GSM8K and +12.7 [8.4, 17.0] on MATH-500 (1.7B, 2-bit).
- Budget-forced FP dominates the fallback and every 2-bit model. **4-bit is the bit-optimal choice.**
  Repair gains shrink with bits (MATH +42.6 / +7.3 / +2.0 at W2/W3/W4). Repaired W4 is the best model below
  FP-level compute. (F12, "repaired 3-bit owns the frontier", was **retracted**.)
- **4B tier (base only so far):**
  - FP: GSM8K 95.1, MATH 95.3.
  - W3 (2.21 GB): GSM8K 93.6, MATH 91.1.
  - W4 (2.67 GB): GSM8K 94.5.
  - W2 (1.81 GB): GSM8K 74.4 (23% loops).
  - Low-bit 4B beats FP 1.7B at half the compute. The cross-size frontier is the scaling headline to build.
- Open TODOs:
  - cross-size frontier figure
  - scaling section in the paper (make room by moving the dev table/failure figure to the appendix)
  - real-kernel latency check of the GB·tok proxy
  - video link
