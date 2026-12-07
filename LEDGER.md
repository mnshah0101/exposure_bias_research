# Research Ledger — 2-bit reasoning repair

Format: one entry per experiment or decision. **ID · date · what · config · result · interpretation · next.**
Machine-readable metrics live in MLflow (`MLFLOW_ALLOW_FILE_STORE=true mlflow ui --backend-store-uri file:./mlruns`) and training curves in TensorBoard (`tensorboard --logdir tb`). Run dirs are `runs/<ID>_*` (gen.jsonl.gz, records.csv, metrics.json).

Conventions: T=0.6 / top_p 0.95 / top_k 20, thinking mode, `\boxed{}` + math_verify grading. "Loop" = detector D_A (Alimaskina: 20-gram ≥4× in last 1024 tokens) unless noted otherwise.

---

## Status board

| Phase | State |
|---|---|
| 0 Infra | ✅ venv, vLLM 0.34 / torch 2.14 cu130 on B300, data, grader, detector, GPTQ, MLflow+TB, 4-lane GPU queue |
| 1 Failure reproduction (damage dial) | 🔄 running |
| 2 Baselines at scale | ⏳ |
| 3 Diagnostics (exposure bias) | ⏳ |
| 4 Repairs (SFT / OPD / GRPO / combo) | ⏳ |
| 5 Final eval + figures | ⏳ |
| 6 Report | ⏳ |

---

## Literature anchors (from reading the 3 core papers, 2026-12-06)

- **Alimaskina et al. (2606.02011):** Qwen3-8B/32B, GPTQ W2A16 (kaitchup checkpoints), 32k budget, T=0.6, 1 sample. 8B-2bit: MATH-500 17.2% (FP 92.4%), **90% loop rate, 93% hit-max, mean length 28.8k**; GSM8K 52.7% (FP 96.1%). Loop rescue (+L) restarts in FP from scratch, or commits if an answer already appeared: 8B MATH 74.2%. Detector: 20-gram ≥4× in last 1024 tokens. Code: github.com/brain-lab-research/quantized-reasoning.
- **Chen et al. (2609.26708):** Qwen3-0.6/1.7/4B, ternary/INT4 mixed QAT (EdgeRazor), *not* GPTQ. Full-parameter OPD = GRPO advantage + sampled-token reverse KL (β=1), non-thinking mode, short budgets. Loop = response *ends* in a repeated 8-gram, greedy. 0.6B GSM8K loop 30%→2%. ~820 GPU-h QAT + 57 GPU-h OPD.
- **Lv et al. (2601.14888):** Qwen3-4B **W2G128 GPTQ is ~dead (MATH 4.8%, GSM8K 5.3%)**. Repair (full QAT): KD (6k steps) → GRPO (250 steps) gives MATH 78.3%. KD > SFT. No loop metrics.
- **Gaps we fill:** (1) LoRA-only repair (no paper uses LoRA); (2) loop/failure-mode metrics before and after training repair (Lv doesn't measure them; Chen measures them in non-thinking, short-budget mode); (3) compute-matched comparison against the FP fallback; (4) quantitative exposure-bias measurement (no paper measures it).

---

## Entries

### E0 · 2026-12-06 · Infrastructure
- vLLM needed `python3.12-dev` (Triton JIT) and `ninja` on PATH. Two vLLM engines can't start while another process changes GPU memory (profiling assertion), so a cross-process flock serializes engine startup and quantization (`src/gpulock.py`).
- In-house GPTQ (act-order, true-sequential per sub-block, MSE-grid clipping, asymmetric, g∈{32,64,128}): Qwen3-1.7B quantizes in ~2 min. W2G128 mean relative weight error is **0.49**.
- Simulated quantization: dequantized bf16 checkpoints, served by vLLM. Bytes accounting in `q2r_meta.json`: 1.7B FP = 3.44 GB.

### E1.0 · 2026-12-06 · FP Qwen3-1.7B, GSM8K-test200, 16k budget
- **Acc 91.0% [87, 95]**, mean 2507 tokens, think-closed 100%, hit-max 0%. Overthinking: median **685 tokens after the first correct answer appears**; commit gap 0.64 (64% of the trace comes after the first candidate answer). FP already overthinks a lot.
- Budget curve: acc@1k 88.0%, @2k 88.5%, @4k 90.5%, @8k 91.0%.
- Throughput: 9.0k tok/s for a single 200-prompt engine (tail-bound: the GPU idles while the last long traces finish). This motivated the multi-lane queue.
- ⚠️ **Detector D_A flags 21.5% of FP traces as "loops"** even though every one closes and none hits the budget. Those are false positives on legitimate re-verification. → Detector must be refined (E1.D) before any loop numbers are trusted. Candidate: distinguish *transient repetition* from *terminal/degenerate loops* (repetition persisting to budget, or a short-period loop with ≥X repeats).

### E1.D · 2026-12-06 · Loop-detector calibration ✅
- Inspected the 43 FP traces D_A flagged. Main cause: **the model re-quoting the problem statement** ("the problem says '…' So,") ≥4× within 1024 tokens while verifying.
- Added a quote filter: ignore an n-gram if ≥50% of its text is a verbatim slice of the problem (longest common substring). FP flag rate 21.5% → **13.5%**.
- The remaining flags are *re-verification* (restating "36,000 − 1200 = 34,800" several times). That's overthinking, not degeneration.
- Plan: calibrate on 2-bit traces. Negatives = FP closed-correct traces, positives = 2-bit budget-exhausted traces. Sweep (n, k, W) and pick an operating point with ≤2% FP false-positive rate. Report D_A for comparability with the literature as well.

### E1.1 · 2026-12-06 · Damage dial, Qwen3-1.7B, GPTQ wikitext-calibrated
- Wikitext-2 PPL (sanity check that GPTQ works): FP 15.58 · w4g128 16.13 · w3g128 19.13 · w2g32 25.31 · w2g64 30.69 · w2g128 50.41. For 8B: FP 9.01 · w2g64 13.32 · w2g128 14.30. 4B w2g64: 17.01. GPTQ behaves as expected (w4 ≈ lossless).
- **But on chat prompts, 2-bit 1.7B is in total collapse:** w2g128 never opens `<think>` and degenerates to "1111…" (all 200 traces run to the 16k cap). w2g32 emits `<|im_end|>` immediately on most prompts. Runs killed early to free lanes; no point measuring 0%.
- Consistent with Lv et al. (4B W2G128 ≈ 5%, 0.6B ≈ 0%). **2-bit 1.7B is in Alimaskina's "collapse" regime, not the loopy "process-degraded" regime we want to repair.**
- **Hypothesis H1:** wikitext calibration never exercises chat/`<think>` tokens, so GPTQ's Hessian doesn't protect them. PPL survives (25 at g32) while instruction/thinking format dies. Test: calibrate on the FP model's own chat-formatted reasoning traces on *train* prompts ("selfgen"), as E1.3.
- Decision: generate calibration traces for 1.7B/4B/8B (400 train prompts, 4k cap) and re-quantize 1.7B w2g64/w2g32, 4B w2g64 and 8B w2g128 with selfgen calibration. Wikitext 8B/4B runs continue as the literature-style reference point.

**E1.D result (sweep: `runs/E1.D_detector_sweep.csv`).** Negatives: 200 FP closed traces. Positives: 40 budget-exhausted traces from 1.7B w3/w4.
| detector | FPR (FP) | TPR (runaways) | fires on quant-closed |
|---|---|---|---|
| D_A 20-gram ×4 /1024 (Alimaskina) | **21.5%** | 100% | 60% |
| D_A + quote filter | 13.5% | 100% | 53% |
| 20-gram ×10 /1024 | 0% | 97.5% | 4.7% |
| **D\* 32-gram ×6 /1024 (adopted)** | **0%** | **97.5%** | 8.6% |
| 64-gram ×4 /1024 | 0.5% | 97.5% | 2.2% |
- **Finding F1: the literature detector overcounts loops ~3–10×** on a healthy model, mostly through verification-style restatement. Longer n-grams or more repeats separate degenerate loops from re-verification almost perfectly. All loop numbers from here on use D\* (D_A reported alongside as `loop_rate_A`).
- Caveat: positives come from 1.7B at 3/4 bits only. Re-check on 8B 2-bit traces.

### E1.1b · 1.7B w3/w4 under D\*
| model | acc | loop (D\*) | loop (D_A) | hit-max | closed | mean tok | overthink med |
|---|---|---|---|---|---|---|---|
| FP | 91.0 [87,95] | 0% | 21.5% | 0% | 100% | 2507 | 685 |
| w4g128 | 88.5 [84,93] | 5% | 53.5% | 1% | 99% | 3392 | 1113 |
| w3g128 | 71.5 [65,78] | **30%** | 74.5% | **19%** | 83% | **4760** | 893 |
- **w3g128 1.7B is in the process-degraded regime** (accuracy drops 20 points, loops 30%, length 1.9×). Backup primary if no 2-bit config is alive.

### E1.2 / E1.3 · 2026-12-06 · Scale + calibration-domain dial (GSM8K-test200, 16k, D\*)
| model | calib | acc | loop D\* | loop D_A | hit-max | closed | mean tok |
|---|---|---|---|---|---|---|---|
| FP 1.7B | – | 91.0 | 0% | 21.5% | 0% | 100% | 2507 |
| FP 4B | – | 95.0 | 0.5% | 16% | 0.5% | 99.5% | 2329 |
| FP 8B | – | 98.0 | 0% | 11% | 0% | 100% | 2238 |
| 1.7B w2g64 | wikitext | ~0 (collapse: "1111…") | – | – | 100% | 0% | 16k |
| 1.7B w2g32 | wikitext | ~0 (instant `<|im_end|>`) | – | – | – | – | ~0 |
| **1.7B w2g64** | **selfgen** | **22.0 [16.5,28]** | 41.5% | 89.5% | 16% | 84% | 5257 |
| **1.7B w2g32** | **selfgen** | **37.5 [31,44.5]** | **51.5%** | 93% | 23.5% | 77.5% | **7162** |
- **Finding F2 (H1 confirmed): calibration domain decides between collapse and the process-degraded regime at 2 bits.** Same quantizer, bits and group size. Swapping wikitext for 400 of the FP model's own chat-formatted reasoning traces (train prompts only) takes w2g64 from 0% to 22% and w2g32 from 0% to 37.5%. Wikitext PPL hides this completely (w2g32 PPL 25 vs FP 15.6, yet unusable for chat). Echoes Lv et al.'s domain-calibration finding, but far more extreme for a thinking model at 2 bits.
- **DECISION: primary student = Qwen3-1.7B GPTQ w2g32, selfgen calibration (`models/q1.7b_w2g32_sg`, ≈2.56 effective bits/weight).** Reasons: loops dominate (51.5%) with a large accuracy gap (37.5 vs 91), it's the proposal's model, and it's the fastest to iterate on. Scale replication: Qwen3-8B w2g128 (wikitext = Alimaskina-style, plus selfgen).
- Infra incidents (fixed): (1) killing a parent vLLM process orphans its EngineCore (53 GB each), and the resulting OOM cascade failed ~10 queued jobs → jobs now run in their own process group (`qkill.sh`). (2) vLLM memory profiling races with other lanes → KV-cache size is now pinned (`kv_cache_memory_bytes`) so profiling is skipped. (3) Dependency-gated jobs no longer hold a lane, and fast failures auto-retry once.

### Protocol for Phase 4 iteration (fast loop)
- **Dev set `data/dev400`** = 200 GSM8K-train + 200 MATH-train held out from all training, 8k cap, 1 sample, budgets {2k, 4k} forced. One eval of 1.7B ≈ minutes. Test sets are touched only in Phase 5.
- Every repair is reported on dev400 as acc / loop D\* / hit-max / closed / mean tokens / compute, next to the FP and 2-bit dev baselines.
- **E1.2 addendum:** Qwen3-8B w2g128 with *wikitext* calibration also collapses on GSM8K-200: **0.5% acc, 99% loops, 100% hit-max**, mean 16k tokens. That's worse than Alimaskina's third-party W2 checkpoint (52.7%). Strengthens F2: at 2 bits, calibration data decides collapse vs degradation even at 8B. 8B selfgen quant queued (scale replication).

### E4.0 · 2026-12-06 · Trainer smoke tests ✅
- SFT/KD path (`src/sft.py`): runs. KL(teacher‖student) on teacher traces ≈ 1.9 nats/token for 1.7B w2g128-wikitext.
- On-policy path (`src/onpolicy.py`, mode=both, 2 steps, 512 tokens): LoRA hot-swap into the colocated vLLM works. **Reverse KL on student-visited states ≈ 0.93–1.06 nats/token** for the primary student. GRPO advantage is 0 when all rewards tie (expected at 512 tokens).

### E4.1 / E4.2 · launched 18:51 · R2 OPD and R3 GRPO (primary student)
- Common: LoRA r=64 (α=128) on all linear layers, rollouts T=0.6 / no truncation, max_new 8192, train on the first 8192 generated tokens, in-loop eval on dev200mix (100 GSM8K-dev + 100 MATH-dev, 8k) every 20 steps.
- R2 OPD: full-vocab reverse KL(student‖FP teacher) on student samples. P=32 prompts × G=2, lr 5e-5, 100 steps.
- R3 GRPO: shaped reward 1[correct] + 0.1·1[closed] − 0.5·1[loop D\*] − 0.1·len/8192. P=16 × G=8, lr 2e-5, 100 steps, std-normalized group advantage, single on-policy update per batch (ratio ≡ 1, no clipping needed).

### E4.1b · 19:30 · Rollout cost analysis → loop early-stop in on-policy training (decision)
- First R2/R3 launch was impractically slow: each step waits for its slowest rollout, and with a looping student many rollouts run the full 8k tokens.
- **Finding F3: in the 2-bit student's GSM8K traces (16k cap), 61.6% of all generated tokens are produced *after* the loop detector has already fired.** Loop onset (D\* fire) quantiles p10/p25/p50/p75/p90 = 926/1240/1857/3284/4945 tokens. 17.5% of looping traces still end correct (they escape or answer late).
- Decision: on-policy rollouts are generated in 1k-token chunks. After each chunk D\* runs, and a looping sequence is **stopped**, keeping its tokens up to t_fire + 256. OPD still gets teacher signal on the start of the repetition, and GRPO assigns the loop penalty (correct = 0 unless an answer was already given). This mirrors what a deployed detector would do, and it only changes *training* rollouts. All evaluations still generate in full.
- In-trainer evals removed. Checkpoints every 20 steps are evaluated by separate queued jobs (dev200mix, 8k) at steps 20/60/100, so evaluation never blocks training.
- Compute triage: the GPU was oversubscribed (6 engines) and the critical path (teacher traces, student rollouts, training) was starved. Phase-2 baselines moved to the back of the queue. **The 2-bit Phase-2/5 eval budget is now 16k (proposal allows 8k/16k).** FP still runs at 32k, and FP acc@16k comes from the budget-forced answers, so comparisons are at equal budget.

### P2/D · 19:50 · Baselines in hand
| run | n | acc [95% CI] | loop D\* | loop D_A | hit-max | closed | mean tok | acc@2k | acc@4k |
|---|---|---|---|---|---|---|---|---|---|
| FP, dev400 (8k) | 400 | 86.3 [82.8, 89.5] | 1.3% | 22.8% | 11.8% | 88.8% | 3390 | 84.3 | 86.5 |
| **2-bit, dev400 (8k)** | 400 | **27.0 [22.5, 31.5]** | **58.5%** | 94.3% | 54.8% | 46.8% | 6043 | **28.5** | 31.5 |
| FP, GSM8K-test full (32k) | 1319 | 90.4 [88.9, 92.0] | 0.8% | 19.6% | 0.1% | 99.9% | 2304 | 89.2 | 89.7 |
- **Finding F4: for the 2-bit model, forcing an answer early beats letting it think.** acc@2k = 28.5% and acc@4k = 31.5%, both above the full 8k run (27.0%). Extra tokens are net harmful. → **Budget forcing** (truncate at B and force `</think>`) is a cheap runtime baseline that repairs must also beat. It comes free from the budget curves.

### Throughput model (19:55)
- Decode on Qwen3-1.7B is **KV-bandwidth bound**: 28 layers × 8 KV heads × 128 dims × 2 × 2 B ≈ 114 KB/token. At ~4k average context, the whole B300 tops out at roughly 15–20k generated tok/s *shared across all jobs* (measured single engine: 9k tok/s). **Rule of thumb: 1M generated tokens ≈ 1 GPU-minute.** All experiment design is now budgeted in tokens.
- Without MPS, separate processes time-slice the GPU. Enabled the MPS daemon at 19:41 (jobs started after that share via MPS).
- R3 (first try at P=16×G=8 = 128 rollouts/step): 10.7 min/step under contention (491k rollout tokens/step). Restarted at P=8×G=8. R2 restarted at P=16×G=2.

### E3.1 · 20:15 · Exposure-bias / pre-loop diagnostics (base 2-bit student vs FP teacher, dev400 traces, n=120 each)
| trajectories | mean KL(student‖teacher) | student entropy | teacher log p(sampled token) |
|---|---|---|---|
| teacher-generated | 0.72 | 0.33 | −0.16 |
| student-generated | **0.30** | 0.21 | **−0.40** |
- **The naive exposure-bias prediction ("divergence is larger on the student's own states") is NOT supported pointwise.** KL by 256-token bin along student trajectories decays monotonically, 1.06 → 0.70 → 0.57 → … → 0.16 by 4k tokens. Along teacher trajectories it plateaus around 0.5.
- Pre-loop window (36 loops with ≥1024 tokens of prefix), relative to loop start:
  | quantity | [−1024, −512] | [−256, 0] | [0, 128] | [256, 512] |
  |---|---|---|---|---|
  | KL(s‖t) | 0.52 | 0.41 | 0.35 | 0.25 |
  | student entropy | 0.32 | 0.30 | 0.28 | 0.26 |
  | teacher log p(student token) | −0.68 | −0.56 | −0.47 | −0.39 |
- **Finding F5: loops are absorbing states that the FP teacher also endorses** (in-context copying). As the student enters a loop, both models grow confident and the teacher increasingly agrees with the repetition. The teacher disagrees most with the student's tokens well *before* the loop (log p −0.68). So loops are a sequence-level symptom of earlier divergence, and **per-token distillation signal is concentrated before loop onset and nearly vanishes inside loops.** Implications: (i) early-stopping loops in OPD rollouts loses little signal; (ii) per-token KL detectors can't detect loops (consistent with Alimaskina's entropy-detector result); (iii) to test whether the FP teacher itself escapes when placed in the student's pre-loop state, use the R5 rescue continuations.

### E4.1 progress · 20:47 · R2 OPD training dynamics (rollouts, 32 per step, early-stopped loops)
| step | correct | loop | closed | hit-8k | rKL | len |
|---|---|---|---|---|---|---|
| 1 | .25 | .56 | .34 | .12 | .46 | 3926 |
| 5 | .56 | .19 | .75 | .06 | .56 | 2003 |
| 7 | .50 | .09 | .72 | .19 | .45 | 3488 |
| 9 | .25 | .12 | .28 | .59 | .38 | 6540 |
| 11 | .22 | .06 | .22 | .72 | .37 | 6920 |
- Exact loops collapse quickly (56% → 6%) and rKL falls, but after ~step 7 **non-terminating rambling rises** (hit-8k 12% → 72%, closed falls). Hypothesis (from F5): per-token reverse KL removes literal repetition and makes tokens locally teacher-like, but carries almost no signal about *terminating*. The teacher's preference for `</think>` is a sparse, sequence-level event. **"OPD trades loops for rambling"** (paraphrase loops that evade an n-gram detector). Awaiting the step-20 dev eval (full, untruncated generation) to confirm. Motivates R4 = OPD + sequence-level reward.
- R3 GRPO: slow start (grad-norm ~0.1, step 4: correct .11, loop .52). Learns slowly, as expected for sparse reward from a weak base.
- Added rollout-sample dumping (every 5 steps) to the trainer for future runs.

### E4.5a · 20:50 · R5 rescue data (amortized fallback)
- 2000 student rollouts on train prompts (8k) → **1291 rescue points** (D\* loops + runaways). FP teacher continues from the student prefix truncated at loop start (2 samples each).
- **Teacher continuation from the student's loop-onset state is correct 76.6% of the time** (1979/2582; FP from scratch on these prompts ≈ 90%). 1893 continuations kept (correct, closed, loop-free).
- **Refines F5:** the teacher endorses continuing a loop once *inside* it (copying), but placed at the loop *onset* it almost always escapes. The student's pre-loop reasoning is largely salvageable, and the loop is a local failure at identifiable states. That's the DAgger premise for R5.
- Queued: R5 (SFT on rescue continuations only, loss only on teacher tokens after the student prefix) and R5mix (rescue + 2220 teacher traces).

### E4.3 · 21:40 · R1 SFT result (dev400, 8k cap, n=1) ★
| method | acc [95% CI] | loop (D\*) | hit-8k | closed | mean tok | GB·tok/problem |
|---|---|---|---|---|---|---|
| FP | 86.2 | 1.2 | 11.8 | 88.8 | 3390 | 11.7k |
| 2-bit | 27.0 | 58.5 | 54.8 | 46.8 | 6044 | 6.5k |
| 2-bit + fallback (target) | 49.0 | – | – | – | 4363 | 7.4k |
| **R1 SFT (LoRA r64, 2.2k FP traces, 1 epoch, 15 min)** | **49.5 [44.7, 54.5]** | 31.3 | 36.5 | 65.0 | 4731 | **5.7k** |
| R1 SFT + budget force @2k | **54.7** | – | – | – | ≤2.1k | ~2.6k |
| R1 SFT + budget force @4k | 54.2 | – | – | – | 3311 | ~4.0k |
| R1 SFT + fallback | 55.0 | (fires 31%, FP 6.8%) | | | | 5.5k |
| R1 SFT + fallback @4k | 57.0 | | | | | 4.3k |
- **Finding F6: 15 minutes of off-policy LoRA SFT already matches the FP fallback at 23% less compute, with no FP model at serve time.** With 2k budget forcing it beats the fallback by +5.7 pts at about 1/3 of the compute. Loops halve (58.5 → 31%) but remain the main failure. The residual waste is still "doesn't stop thinking", so budget forcing stays valuable after repair.
- The repair and the fallback are complementary: fallback on top of R1 reaches 57% @4.3k.

### E4.3b · 21:56 · R1-KD (full-vocab forward KL on teacher traces, same data/steps as R1)
| method | acc [95% CI] | loop D\* | hit-8k | closed | mean tok | acc@2k | acc@4k |
|---|---|---|---|---|---|---|---|
| R1 SFT | 49.5 [44.7, 54.5] | 31.3 | 36.5 | 65.0 | 4731 | 54.7 | 54.2 |
| **R1-KD** | **52.3 [47.3, 57.3]** | **14.8** | 35.8 | 65.5 | 4743 | 53.0 | 56.5 |
- Soft labels **halve exact loops again** (31 → 15%). The freed mass mostly becomes budget exhaustion (14.5 → 25.5%), i.e. non-terminating, non-repeating reasoning. Accuracy +2.8 (within CI). Same pattern as R2 early training: **distillation removes literal repetition faster than it teaches termination.** The open problem after repair is "stopping", not "looping".

### E4.1c · 22:15 · R2 OPD step-20 checkpoint (dev200mix; all rows on the same 200 problems)
| method | train cost | acc | loop D\* | hit-8k | mean tok | acc@2k | acc@4k |
|---|---|---|---|---|---|---|---|
| 2-bit | – | 27.0 | 61.0 | 54.5 | 6083 | 30.0 | 32.0 |
| R1 SFT | 15 min (+teacher traces) | 47.0 | 30.5 | 38.0 | 4798 | 54.0 | 53.0 |
| R1-KD | 18 min | 50.0 | 16.0 | 37.5 | 4797 | 50.5 | 54.5 |
| **R2 OPD @ step 20** | ~1.6 h (20 steps × 32 rollouts) | **51.5** | **6.0** | **29.0** | **4334** | 52.5 | 55.5 |
- **OPD @ 20 steps (640 rollouts) gives the lowest loop rate (6%) and the fewest tokens.** Accuracy is comparable to the distillation methods (all within ±7 CI on n=200). It matches the exposure-bias story: on-policy training removes loops much more effectively than off-policy training (61 → 30 SFT, → 16 KD, → 6 OPD).
- Wall-clock is ~5× SFT, inflated by GPU contention (5–6 concurrent jobs). Training continues to step 100; step-60/100 evals are queued.
- Budget exhaustion (29%) is still the dominant residual failure for every method.

### E3.1-correction · 22:30 · Scoping F5 against Chen et al. (2609.26708), re-read
- **Our diagnostic is on Qwen3-1.7B only** (GPTQ w2g32 selfgen student vs its own bf16 teacher, thinking mode, T=0.6, 120 dev traces each). No 8B diagnostic has been run.
- **Chen et al. never measure per-token KL along trajectories.** Their exposure-bias evidence is *behavioural*: survival / budget-exhaustion and repeated-8-gram curves that separate from BF16 as generation proceeds. It comes from Qwen3-0.6B W2.79 after QAD, greedy, non-thinking mode, with main experiments on 0.6B/1.7B/4B + Falcon3-1B (no 8B students; 8B only as a teacher). The prediction "KL is larger and grows on student trajectories" was **our operationalisation in RESEARCH_PLAN.md**, not their claim.
- So F5 contradicts the *pointwise-divergence* reading of exposure bias. It does not contradict their behavioural finding, which our data replicate (loop/exhaustion grows with length). Paper wording: "the accumulated-deviation story does not show up as growing per-token divergence. Instead, the student drifts into states where teacher and student agree on repetition."
- Useful comparison: their Qwen3-1.7B W2.79 (QAD ~44 h × 8 GPUs, then OPD) reaches GSM8K 54.3 / MATH-500 45.6 vs BF16 68.8 / 54.4 (lm-eval, non-thinking). Different protocol from ours, so not directly comparable numbers.
- TODO: rerun diagnostics on 8B selfgen (if it is alive) and on the R2 adapter.

### E3.2 · 22:35 · Diagnostics after repair (Qwen3-1.7B; each student evaluated on its own dev traces, n=120)
| model | KL on FP-teacher trajectories | KL on own trajectories | teacher log p(own token) | loops (dev) |
|---|---|---|---|---|
| 2-bit base | 0.72 | 0.30 | −0.40 | 61% |
| R1-KD (off-policy, teacher traces) | **0.35** | 0.31 | −0.42 | 16% |
| R2 OPD @20 (on-policy) | 0.38 | 0.33 | −0.49 | 6% |
- **Finding F7: neither repair lowers per-token divergence on the student's own trajectories (0.30–0.33 for all three), yet loops fall 4–10×.** Off-policy KD halves divergence on *teacher* states, where it was trained, as expected. OPD, trained on its own states, does about the same there and no better on its own states.
- So repair acts on **which states the model visits** (sequence-level dynamics), not on pointwise teacher-matching where it already goes. The effect sizes in per-token KL (≈0.03) are far too small to explain a 10× loop reduction pointwise. This is consistent with F5: loops are absorbing basins, so small changes in where trajectories go matter far more than local agreement.
- Pre-loop windows after repair rest on only 6–8 loops and are not interpreted.
- Caveat: "own trajectories" differ per model, so this is not the same state distribution across rows.

### Novelty check · 22:50 · literature vs our findings (alphaXiv search + reading)
- **F5 (teacher escapes at loop onset, endorses once inside) is NOT conceptually new.** Pipis et al. 2512.12895 "Why do reasoning models loop?" show exactly this qualitatively for FP distilled students (OpenThinker3-1.5B vs QwQ-32B). The teacher continuing from the pre-loop prefix escapes (50/50 at T=0.7), and from a later, already-looped prefix it loops too. They also note the repetition "catalyst" (cf. Xu et al. 2022). **Our contribution here = the quantitative, systematic version** (1291 rescue points, 76.6% teacher escape at onset; per-token KL / teacher log p around onset) in the *quantized* setting. Must cite and frame as confirmation + quantification.
- **"OPD trades loops for non-termination" is known.** Length inflation in OPD is widely reported (Luo 2026; Li 2026; Zhao 2026; Yang et al. 2609.20511 "When EOS tokens disagree"). Their EOS-mismatch cause is base→post-trained-specific and does not apply to us (same-model quantized student). Our version is about `</think>` termination. Cite; not a contribution.
- **Early-stopping OPD rollouts** ≈ Prefix-OPD / Prune-OPD / ADWIN (truncate to the early segment where teacher supervision is reliable). Cite as related; ours is detector-triggered.
- **R5 amortized rescue** is close to Relay-OPD (Xu 2026, teacher takes over where the student first goes wrong; online) and SWITCH (Koo 2025). Our distinct angle: offline SFT that *distils the deployed loop→FP fallback system itself*, evaluated at serve-time compute parity in low-bit. Novelty is moderate; framing must be precise.
- **Likely novel (no direct prior found; not exhaustively verified):** (i) LoRA repair vs runtime fallback at serve-compute parity for 2-bit reasoning; (ii) calibration-domain decides collapse vs degradation for thinking models; (iii) the standard loop detector's 21.5% FP false-positive rate; (iv) F7: loops drop 4–10× after repair while per-token KL on own trajectories is unchanged.
- TODO: skim 2604.13016 and 2611.08016 (OPD dynamics) for an F7-like result before claiming it.

### E4.5b · 23:05 · R5 amortized rescue results (dev400) ★
| method | acc [95% CI] | loop | hit-8k | mean tok | acc@2k | acc@4k | GB·tok |
|---|---|---|---|---|---|---|---|
| 2-bit + fallback | 49.0 | – | – | 4363 | – | – | 7.4k |
| R1 SFT (2.2k teacher traces) | 49.5 [44.7, 54.5] | 31.2 | 36.5 | 4731 | 54.8 | 54.2 | 5.7k |
| R1-KD | 52.2 [47.3, 57.3] | 14.8 | 35.8 | 4743 | 53.0 | 56.5 | 5.8k |
| **R5 rescue only** (1.9k FP continuations from student loop onsets; loss on continuation only) | **54.2 [49.3, 59.0]** | 24.2 | 34.8 | 4475 | 57.5 | 58.8 | 5.4k |
| **R5mix** (rescue + teacher traces) | **56.0 [51.3, 61.0]** | 20.2 | 33.5 | 4585 | **61.5** | **63.5** | 5.6k |
- Training on the teacher's *repair of the student's own failure states* beats training on the teacher's own trajectories, with less supervised data (R5 vs R1: +4.7). Combining the two gives the best result so far: **R5mix + 4k budget = 63.5% vs fallback 49% at about half the compute.** Paired bootstrap vs R1 pending.
- Infra: R3 GRPO had OOM'd at 21:57 (step ~17) without requeue. Relaunched as R3_grpo_v5 (60 steps, tokens_per_mb 16k). Released the ALLOW_P2 gate (baseline test evals + 8B selfgen check) to fill idle lanes.

### 00:55 UTC 12-07 · Status, incidents, test evals launched
- **R2 OPD crashed at 23:11 (step 49)** with a vLLM context-length error: long MATH prompt + 8192 generated > max_model_len 9216 during chunked rollout. Fixed: `rollout` caps each chunk by the remaining context and marks exhausted sequences "length". Resumed from step40 as R2_opd_v3_resume40 (60 more steps → 100 total; Adam state reset, warmup 1). Evals at total steps 60/100 = `lora_R2_opd_c/step20/step60`.
- R4 (R1 SFT → GRPO, 60 steps) finished at 00:39. Dev evals at steps 40 and 60 queued.
- R3 GRPO v5 at step 43/60. **Step-20 dev200: 33.0% [26, 39.5]**, loop 22%, closed 81%, mean 3494 tok. It learns slowly from the weak base (27 → 33), as expected for sparse-reward RL on a policy at 27% (cf. Lv et al.: RL on a degraded low-bit model needs a distillation cold start).
- **Phase-2 test baselines:** FP AIME'24+25 (n=4, 32k) = **40.8%**. **2-bit AIME = 0.0%** (98% loops, 91% hit 16k). On AIME the 2-bit model is entirely broken, so any fallback there reduces to the FP model.
- Launched P5 test evals (GSM8K-test n=1, MATH-500 n=3, 16k, budgets 2/4/8k) for R5mix, R1-KD, R5, R1 SFT, plus R5mix on AIME. Added lane 5.

### E4.3c · 01:20 · Epochs matter: R1 SFT ×3 epochs (dev400) ★
| method | epochs | acc [95% CI] | loop | hit-8k | mean tok | acc@2k | acc@4k |
|---|---|---|---|---|---|---|---|
| R1 SFT | 1 | 49.5 [44.7, 54.5] | 31.2 | 36.5 | 4731 | 54.8 | 54.2 |
| **R1 SFT** | **3** | **59.0 [54.2, 63.8]** | 17.5 | 30.5 | 4404 | 63.2 | **64.5** |
| R5mix | 1 | 56.0 [51.3, 61.0] | 20.2 | 33.5 | 4585 | 61.5 | 63.5 |
- **All 1-epoch repairs were undertrained.** Three epochs on the same 2.2k traces give +9.5 points (75 min of training under contention). Comparisons *among* 1-epoch arms are still matched controls, but the final recipe and test table must use converged adapters.
- Decision: train R5mix and R5 for 3 epochs (matched to R1-ep3), and run the test evals on R1-ep3 and R5mix-ep3. Dropped the 1-epoch test evals of R1, R1-KD and R5. R5mix 1-epoch test evals stay (already running) as the epoch control.

### E4.4 · 01:25 · R4 = R1 SFT (1 ep) → GRPO 60 steps (dev400) ★
| model | acc [95% CI] | loop | hit-8k | closed | mean tok | acc@2k | acc@4k | GB·tok |
|---|---|---|---|---|---|---|---|---|
| R1 SFT (init) | 49.5 | 31.2 | 36.5 | 65.0 | 4731 | 54.8 | 54.2 | 5.7k |
| R4 @ step 40 | 54.3 [49.3, 59.0] | 16.8 | 18.5 | 82.3 | 3256 | 52.7 | 55.0 | 3.9k |
| **R4 @ step 60** | **55.0 [50.3, 59.8]** | **12.0** | **15.3** | **86.0** | **2713** | 53.5 | 54.5 | **3.3k** |
| 2-bit + fallback | 49.0 | – | – | – | 4363 | – | – | 7.4k |
- **Finding F8: GRPO with closing/length shaping fixes what distillation leaves broken, namely termination.** Budget exhaustion halves (36 → 15%), closure rises to 86%, mean length falls 43%. The result **beats the fallback by 6 points at 45% of its compute.** acc@2k/4k ≈ full accuracy, so the model no longer needs external budget forcing: it has internalized stopping.
- **R3 GRPO alone** (from base) learns slowly (27 → 33% at step 20). Together with R4 this replicates Lv et al.: RL on a degraded low-bit policy needs a distillation cold start.
- Queued **R4b = R1-ep3 (59%) → GRPO 60 steps** as the candidate final recipe, with dev + test evals.

### E5.1 · 02:40 · First TEST result: GSM8K-test (1319, n=1, 2-bit cap 16k, FP cap 32k) ★
| method | acc [95% CI] | loop | hit-cap | mean tok | GB·tok/problem | acc@2k | acc@4k |
|---|---|---|---|---|---|---|---|
| FP bf16 | 90.4 [88.9, 92.0] | 0.8 | 0.1 | 2304 | 7.9k | 89.2 | 89.7 |
| 2-bit | 40.9 [38.1, 43.6] | 50.4 | 21.8 | 6847 | 7.4k | 43.2 | 42.9 |
| fallback (restart, **commit** rule; Alimaskina) | 51.9 [49.1, 54.7] | – | – | – | 4.9k | – | – |
| fallback (restart, **no commit**: always FP on fire) | 75.4 | – | – | – | 7.85k | – | – |
| **R5mix (1 epoch)** | **75.4 [73.0, 77.6]** | 16.8 | 5.1 | 3321 | **4.0k** | 76.6 | 77.5 (2.8k) |
- **Dev → test transfer holds and is stronger.** Paired: R5mix − fallback(commit) = **+23.5 pts [+20.3, +26.7]** at 17% less compute. R5mix ties fallback(no-commit) at **half** its compute.
- **Finding F9 (baseline audit): the loop→FP fallback is Pareto-dominated by FP alone in our setting.** Without the commit rule it costs ≈ FP (7.85k vs 7.93k) at lower accuracy (75 vs 90). The commit rule makes it cheap but commits to pre-loop answers that are often wrong (dev: fire 58%, commit 31%). Same pattern on dev (commit 49.0% @7.4k, no-commit 70.8% @11.7k ≈ FP 86.2% @11.7k). This is consistent with Alimaskina's "no end-to-end speedup".
- **Implication for the paper's comparison:** "beats the fallback" is necessary but not sufficient. The honest question is whether the repaired 2-bit model **extends the FP Pareto frontier** at low compute, i.e. FP + budget forcing must be included as a baseline at small budgets (≤1k tokens). Adding forced-answer budgets 256/512/1024 to FP and all 2-bit runs.
- **Scale check:** 8B w2g128 selfgen GSM-200 = **87.0%, loops 7.5%** (FP 98%). At 8B, selfgen-calibrated 2-bit barely loops, so there is little to repair. 4B w2g64 selfgen = 67.0%, loops 26% (FP 95%), so **4B is the scale-replication target.**

### E5.2 · 03:00 · Pareto with budget-forced FP: the honest frontier (forced answers at 256/512/1024 added)
GSM8K-test, acc% @ GB·tok/problem:
| budget | FP | 2-bit | R5mix-1ep |
|---|---|---|---|
| 256 | **83.9 @ 1.91k** | 34.4 @ 0.91k | 67.5 @ 0.72k |
| 512 | 85.4 @ 2.77k | 37.8 @ 1.09k | 71.0 @ 1.01k |
| 1024 | 87.7 @ 4.16k | 39.7 @ 1.57k | 75.6 @ 1.51k |
| 2048 | 89.2 @ 5.73k | 43.2 @ 2.47k | 76.6 @ 2.15k |
| 4096 | 89.7 @ 7.04k | 42.9 @ 3.72k | 77.5 @ 2.82k |
| full | 90.4 @ 7.93k | 40.9 @ 7.35k | 75.4 @ 4.03k |
| fallback (commit) | | | 51.9 @ 4.88k |
Dev400: FP@256 77.5 @ 2.46k vs R5mix@2048 61.5 @ 2.63k; R4@full 55.0 @ 3.29k.
- **Finding F10 (negative, important): under the bytes×tokens proxy, budget-forced FP Pareto-dominates every 2-bit model, repaired or not, wherever FP can operate (≥1.9k GB·tok).** Qwen3-1.7B FP keeps 84% on GSM8K with only 256 thinking tokens. The repaired 2-bit is only on the frontier below ~1.9k GB·tok, and that depends on FP at budget 0/64/128 (queued).
- So the paper's claim must be scoped: repair **beats the runtime fallback** (the question posed, +23.5 on test) and **fixes 2-bit failure modes**, but on a pure bandwidth proxy **a budget-forced FP model is the stronger baseline** that neither the fallback literature nor we initially compared against. 2-bit retains a footprint advantage (1.2 vs 3.4 GB), which matters when memory, not bandwidth, is the constraint.
- Caveats being checked: MATH-500 (harder; budget forcing should hurt FP more), FP at budgets 0/64/128, and whether a byte-proxy that ignores KV-cache traffic favours FP.

### E5.3 · 03:35 · Extreme budgets + MATH-500 FP + equal-memory check: F10 confirmed
- **FP at budget 0 (immediately forced answer ≈ non-thinking):** GSM8K-test **81.0% @ 0.95k GB·tok**; dev 74.5% @ 1.47k; MATH-500 65.6% @ 2.02k.
- Repaired 2-bit (R5mix-1ep) GSM8K-test: 0: 60.9 @ 0.39k · 256: 67.5 @ 0.72k · 1024: 75.6 @ 1.51k · max 77.5 @ 2.82k. Dev max 63.5 @ 3.93k.
- **Frontier:** FP + budget forcing dominates all 2-bit points ≥ 0.95k GB·tok. Repaired 2-bit is on the frontier only in the sliver below FP's minimum cost (0.4–0.9k), at 61–71% on GSM8K vs FP's 81% at 0.95k.
- MATH-500 FP: 0: 65.6 @ 2.0k · 256: 67.7 @ 3.0k · 1024: 73.9 @ 5.5k · 4096: 82.0 @ 12.0k · full 91.0 @ 20.1k (2-bit / repaired MATH pending).
- **Equal-memory alternative also loses:** 2-bit 4B selfgen = 1.81 GB (embeddings stay 16-bit), GSM-200 67–73.5% at 2.3–4.9k vs FP-1.7B (3.44 GB) 81.5% @ 0.92k on the same 200 problems. 2-bit 8B = 4.35 GB, i.e. bigger than FP-1.7B.
- A KV-aware cost proxy would penalise the 2-bit model's longer traces further, so the proxy is not what makes FP win.
- **Conclusion (scoping the paper):** the posed question (training vs runtime fallback) has a robust positive answer. But under a bandwidth proxy, *budget-forced FP of the same model* is the real bar, and at 1.7B no 2-bit model clears it, repaired or not. This mirrors k-bit inference scaling laws (Dettmers & Zettlemoyer 2023: ~4-bit is bit-optimal; 2-bit is past the cliff) and extends them to long-trace reasoning with budget control.
- Next: crossover analysis. Where do 3-/4-bit (existing E1.1 runs) and *repaired* 3-bit sit relative to the FP budget-forcing curve?

### Plan change · 03:50 · Crossover study replaces 4B scale replication (agreed with user)
- New question: **does cheap repair move the viable bit width (the point where a quantized model beats budget-forced FP on the bandwidth Pareto) from 4 to 3 bits?**
- Queued: selfgen W3g128 and W4g128 quantization of 1.7B; base dev + GSM8K-test curves (budgets 0–8k); W3 repair pipeline = R1-ep3 SFT, student rollouts → rescue data → R5mix-ep3; dev/test (GSM8K + MATH-500) evals at full budget grid.
- Kept: seeds of the final recipe, stronger fallback (continue variant), R4b (2-bit SFT-ep3 → GRPO).
- 04:00 · R2 resume #1 OOM'd at step 22 (total 62) under 6-lane contention. Resuming again from lora_R2_opd_c/step20 (total 60) for 40 steps → lora_R2_opd_d/step40 = total 100. tokens_per_mb 16k. Lane 6 retired.

### E6.1 · 04:05 · Selfgen W3g128 base (dev400) — close to the FP frontier
| model (bytes) | 0 | 256 | 1024 | 2048 | 4096 | full |
|---|---|---|---|---|---|---|
| W3 selfgen (1.18 GB) | 61.3 @ 0.53k | 64.0 @ 0.86k | 70.0 @ 1.64k | 73.0 @ 2.36k | 75.0 @ 3.25k | 73.5 @ 4.18k |
| FP (3.44 GB) | 74.5 @ 1.47k | 77.5 @ 2.46k | 83.2 @ 4.83k | 84.2 @ 7.01k | 86.5 @ 9.60k | 86.2 @ 11.67k |
| W2g32 selfgen (1.07 GB) | 43.0* | 50.2* | 56.8* | 61.5* | 63.5* | (*R5mix-repaired; base 27.0) |
- Selfgen W3 loops only **5.8%** (wikitext W3 on GSM: 30%) and reaches 73.5% unrepaired. Calibration again decides a lot.
- Frontier: W3@1024 70.0 @ 1.64k vs FP@0 74.5 @ 1.47k; W3@2048 73.0 @ 2.36k vs FP@128 77.2 @ 2.03k. **FP still dominates, but by only ~4–5 points at matched compute.** Repair gains at 2-bit were +22–32 points, so a few points at 3-bit would cross the frontier. This is exactly the hypothesis the queued W3 repair tests.
- Bytes note: 3-bit (1.18 GB) is barely larger than 2-bit (1.07 GB) because the 16-bit tied embedding/LM head (0.62 GB) dominates the footprint at 1.7B. Quantizing the head is an obvious next lever (future work).

### 05:15 · Overnight setup
- R2 OOM'd a 3rd time (resume #2, before step 1). **Decision: stop extending R2.** Checkpoints at total steps 20/40/60 suffice for the training curve; queued dev400 evals of step40 and step60 (budget grid 0–4k).
- `onpolicy.py`: an OOM during the loss now skips that step (zero grad, free activations) instead of killing the run.
- Queued overnight: R1-ep3 seeds 1 & 2 (+dev evals); continue-fallback (no commit) on GSM8K-test and MATH-500; W3 repair pipeline; R4b evals and test evals; R5mix-ep3 / R5-ep3 dev + test evals.
- `watchdog.sh` keeps lanes 1–5 alive and logs health to runs/watchdog.log every 3 min.

### E5.4 / E6.2 · 07:00 · Overnight batch: converged 2-bit repairs, W3/W4 test, stronger fallback, frontier
**2-bit repairs, dev400 (all converged):**
| method | acc [95% CI] | loop | hit-8k | mean tok |
|---|---|---|---|---|
| R1 SFT ep3 | 59.0 [54.2, 63.8] | 17.5 | 30.5 | 4404 |
| R5 rescue ep3 | 61.0 [56.0, 65.5] | 11.2 | 29.2 | 4320 |
| **R5mix ep3** | **62.0 [57.2, 66.8]** | 11.2 | 28.2 | 4320 |
| R2 OPD total step 40 | 59.0 [54.2, 63.8] | 8.2 | 33.0 | 4796 |
| R2 OPD total step 60 | 60.0 [55.2, 65.0] | 9.2 | 30.0 | 4695 |
| R3 GRPO alone, step 60 (dev200) | 34.5 [27.5, 41.5] | 3.0 | 2.0 | **889** |
- Once converged, **the distillation variants converge to ~59–62% (all CIs overlap).** R5's 1-epoch edge (+4.7) shrinks to +2–3. OPD reaches the same accuracy with the fewest loops. Honest summary: *data source and on/off-policy matter much less than training to convergence.*
- **R3 GRPO from the base collapses to brevity** (889 tokens, 3% loop, 2% hit-max, 34.5%): the length/loop shaping is satisfied by stopping early, not by solving. That is reward hacking without a distillation cold start, and the contrast with R4 makes the cold-start point concrete.
**Stronger fallback (FP *continues* from loop start), dev400:** commit = 49.0 @ 7.4k (same as restart: commit fires first); no-commit = 69.2 @ 11.5k (restart no-commit: 70.8 @ 11.7k). FP's continuation from the loop onset is correct 78–79% of the time (cf. the 76.6% teacher rescue rate on train), yet **continuing is no better than restarting**. The fallback conclusion (F9) is robust to the variant.
**Test sets:**
| model (bytes) | GSM8K-test | MATH-500 |
|---|---|---|
| FP (3.44 GB) | 90.4 | 91.0 |
| W4 selfgen (1.35 GB) | 89.4 (loop 1.2) | pending |
| W3 selfgen (1.18 GB) | 85.0 (loop 5.4) | 73.9 (loop 13.9, hit 14.2) |
| W2 selfgen (1.07 GB) | 40.9 | **17.1** (loop 74.8) |
| W2 + R1 SFT ep3 (1.21 GB) | 76.5 | (queued) |
| W2 + R5mix 1ep | 75.4 | (running) |
**GSM8K-test Pareto frontier (bandwidth proxy; budgets 0–16k), cost ascending:** W3@0 70.7 @ 0.33k → **W4@0 77.5 @ 0.37k** → W3@256 78.5 @ 0.65k → **W4@256 82.8 @ 0.75k** → FP@64 83.7 @ 1.30k → FP@128 83.9 @ 1.48k → **W4@1024 87.4 @ 1.69k → W4@2048 88.0 → W4@4096 88.6 → W4@8192 89.5 @ 3.52k** → FP@4096+ (89.7–90.4 @ 7.0–7.9k).
- **Finding F11: selfgen-calibrated 4-bit + budget forcing owns almost the entire frontier. 3-bit owns the extreme-low end. 2-bit, even repaired, is never on it.** FP is on the frontier only at 64–128 thinking tokens and at the very top (+0.9 pts for 2× compute).
- This refines F10: the bar for low-bit reasoning is budget-forced *4-bit*, not just FP. The open question for the paper's positive contribution is whether **repaired 3-bit** joins the frontier, especially on MATH-500 where unrepaired W3 loses 17 points to FP. W3 repair is training now (R1-ep3 done; R5mix pipeline in progress).

### E6.3 · 07:20 · Repaired W3 (R1 SFT ep3 on selfgen W3g128), dev400 ★
| model | 0 | 256 | 1024 | 2048 | 4096 | full |
|---|---|---|---|---|---|---|
| FP | 74.5 @ 1.47k | 77.5 @ 2.46k | 83.2 @ 4.83k | 84.2 @ 7.01k | 86.5 @ 9.60k | 86.2 @ 11.67k |
| W4 base | 74.5 @ 0.59k | 74.5 @ 0.96k | 79.5 @ 1.94k | 81.0 @ 2.89k | 84.0 @ 4.07k | 83.2 @ 5.00k |
| W3 base | 61.3 @ 0.53k | 64.0 @ 0.86k | 70.0 @ 1.64k | 73.0 @ 2.36k | 75.0 @ 3.25k | 73.5 @ 4.18k |
| **W3 + R1ep3** | **72.2** @ 0.58k | 71.8 @ 0.96k | **76.2** @ 1.88k | **78.5** @ 2.72k | **81.8** @ 3.77k | 77.0 @ 4.74k |
- Repair adds **+11 pts at budget 0, +6–8 at small budgets, +3.5 at full** (77.0 [73.0, 81.3]). Loops unchanged (5.8%); the gain is accuracy/commitment, not loop removal.
- **vs FP at matched compute, repaired W3 now crosses the FP frontier:** W3R@1024 76.2 @ 1.88k > FP@64 74.8 @ 1.83k; W3R@2048 78.5 @ 2.72k > FP@256 77.5 @ 2.46k and ≈ FP@512 78.0 @ 3.29k; W3R@4096 81.8 @ 3.77k > FP@512. Unrepaired W3 never does.
- **But unrepaired W4 still sits above repaired W3** (W4@1024 79.5 @ 1.94k). So repair moves 3-bit past FP but not past 4-bit. Queued W4 + R1-ep3 (does repair push W4 onto/above FP everywhere?).

### E5.5 / E6.4 · 10:45 · Test results: converged repairs + repaired W3 on MATH-500 ★★
**Test accuracy (16k cap; n=1 GSM8K, n=3 MATH-500, n=4 AIME):**
| model | GSM8K-test | MATH-500 | mean tok (GSM / MATH) |
|---|---|---|---|
| FP (3.44 GB) | 90.4 | 91.0 | 2304 / ~5.9k |
| W2 base | 40.9 | 17.1 | 6847 / 12591 |
| W2 + R1 SFT ep3 | 76.5 | 51.4 | 3387 / 9352 |
| **W2 + R5mix ep3** | **81.9** [79.8, 83.9] | **59.7** [57.3, 62.2] | 2899 / 8659 |
| W2 + R5mix 1ep | 75.4 | 48.7 | |
| W2 + R4b (SFT-ep3 → GRPO) | 75.9 | pending | **1477** / – |
| W3 base (1.18 GB) | 85.0 | 73.9 | 2238 / 6293 |
| **W3 + R1 SFT ep3** | **87.6** [85.9, 89.5] | **81.3** [79.3, 83.2] | 2455 / 6223 |
| W4 + R1 SFT ep3 | pending | pending | dev: 82.0 vs W4 base 83.2 (**repair does not help W4**) |
| fallback restart, commit | 51.9 | 47.0 @ 12.8k | |
| fallback restart, no commit | 75.4 @ 7.85k | 81.1 @ 21.8k | |
| fallback continue, no commit | 73.7 @ 7.98k | 76.9 @ 19.8k | |
| W2 + R5mix 1ep on AIME | 0.8 (FP 40.8; 2-bit 0.0) | | |
- 2-bit: converged R5mix **+41 points on GSM8K and +42.6 on MATH-500 over the 2-bit base**, and +30 / +12.7 over the fallback (commit). Off-policy SFT on FP traces alone gives +35.6 / +34.3. R5 rescue data is worth +5.4 (GSM) and +8.3 (MATH) over R1 at equal epochs on test (larger than the dev gap).
- **MATH-500 Pareto frontier (bandwidth proxy):** W3@0 50.9 @ 0.73k → **W3R@0 57.1 @ 0.80k → W3R@256 58.7 @ 1.17k** → W3@1024 59.3 @ 1.90k → FP@0 65.6 @ 2.02k → **W3R@1024 67.0 @ 2.14k** → FP@256 67.7 @ 2.97k → **W3R@2048 70.1 @ 3.24k → W3R@4096 74.1 @ 4.74k → W3R@8192 79.3 @ 6.51k → W3R@full 81.3 @ 8.19k** → FP@4096+ (82.0 @ 12.0k … 91.0 @ 20.1k).
- **Finding F12 (the positive headline): on MATH-500, repaired 3-bit owns the frontier from ~3k to ~8k GB·tok.** Matched-compute comparisons: W3R full **81.3 @ 8.19k vs FP@2048 77.7 @ 8.39k** (+3.6); W3R@8192 79.3 @ 6.51k vs FP@1024 73.9 @ 5.52k. Unrepaired W3 is dominated there (73.9 @ 7.41k ≈ FP@1024 73.9 @ 5.52k). **Repair moves 3-bit from dominated to Pareto-optimal on the harder benchmark.** (W4 MATH-500 base/repaired pending; it may still dominate.)
- **GSM8K:** W3R 87.6 @ 3.23k; W4 base stays slightly above W3R at ≥1k (87.4 @ 1.69k vs W3R 85.3 @ 1.59k). Easy benchmark, little headroom.
- **Repair helps exactly where the quantized model is broken:** big at W2, moderate at W3, none at W4 (dev 82.0 vs 83.2; FP-trace SFT can't add to a near-lossless model and slightly hurts it).
- **AIME is out of reach at 1.7B/2-bit** even after repair (0.8%).

### 10:55 · Paper draft v1 + figures
- `report/main.pdf`: full draft. The body ends on page 5, with references and an appendix after it. Contents: Figs. calib (fig1_dial, now including selfgen W3/W4), frontier (fig_frontier), failure (fig_failure_dev) and diag (fig_diag); Tables main and dev.
- New scripts: `src/paper_tables.py` → `figures/table_main.csv` (rerun when pending tests land); `figures.fig_frontier()` → `figures/fig_frontier.{pdf,png,csv}`.
- Remaining TODOs in the tex: video link; 2-bit SFT→GRPO MATH; 4-bit MATH; paired-CI numbers; seed variation; appendix tables.
- Still running/queued (11 pending): W4 MATH, W4+R tests, W3 Rescue-mix dev+test, R4b MATH, SFT-ep3 seeds s1/s2, small-budget points on the 2-bit test runs.

### E6.5 · 15:10 · 4-bit MATH-500 lands → **F12 RETRACTED**; seeds; W3 Rescue-mix
(The overnight queue had drained by 13:02. Gens finished but metrics weren't computed, because `src.gen` doesn't call analyze. Fixed for new jobs: each eval now chains `python -m src.metrics`.)
| model | GSM8K-test | MATH-500 |
|---|---|---|
| W4 base | 89.4 | **85.3** [83.5, 87.1] @ 6055 tok |
| W4 + SFT ep3 | 89.5 | **87.3** [85.7, 89.0] @ 5511 tok |
| W3 + Rescue-mix ep3 | 87.9 | 81.1 (= W3 + SFT 81.3) |
| W2 + SFT→GRPO (R4b) | 75.9 | 52.9 @ 6660 tok, loops 17% |
- **Paired (by problem):** W4R−W4 on MATH **+2.0 [+0.4, +3.7]**; on GSM +0.15 [−1.3, +1.4]. W3R−W3 on MATH +7.3 [+4.9, +9.8].
- **F12 retracted.** The 4-bit curve dominates repaired 3-bit at every MATH budget (e.g. 82.4 @ 6.75k vs 79.3 @ 6.51k; 85.3 @ 8.20k vs 81.3 @ 8.19k). F12 only held because W4 MATH was missing. **New MATH frontier:** W4/W4R from 0.79k to 8.2k (W4R on top, with a small margin, at most budgets), then FP beyond 16k. 4-bit is bit-optimal for reasoning under budget forcing (consistent with Dettmers & Zettlemoyer 2023).
- **Revised F12':** repair's gain shrinks with bit width (W2 +43, W3 +7.3, W4 +2.0 on MATH) but stays significant at 4-bit on the hard benchmark. Repaired 4-bit is the best model below FP compute.
- **Head-quant check (analytic):** even with a 4-bit tied head, W3R costs 0.86 GB vs W4 0.90 GB, so no flip is possible. Not run.
- **Seeds (2-bit SFT ep3, dev):** 59.0 / 58.8 / 58.8 → seed std ≈ 0.1 pt. The converged-method spread (59–62) is above seed noise but within the sampling CI.
- **Next (queued 15:12):** 4B scale track. Quantize 4B W3/W4 (selfgen); FP-4B teacher traces; FP/W2/W3/W4 4B test evals; SFT-ep3 repair at 4B W2/W3/W4 plus test evals. Question: at equal bytes, does a repaired low-bit 4B beat 1.7B at 4-bit/FP (cross-size frontier)? Also a rank-16 repair at W4 1.7B (the LoRA is 10% of W4 bytes).

### Plan · 15:35 · Scaling track: 0.6B / 1.7B / 4B / 8B (user: GPU for ≥30 more h)
- The same pipeline runs at every size: selfgen calibration → GPTQ W2/W3/W4 → own-FP teacher traces (2000×2 train prompts) → base test evals (GSM8K-test n=1, MATH-500 n=3, with budget forcing) → SFT-ep3 r64 repair → test evals.
- Queue priority: 4B (running) → 0.6B → 8B (8B repair only at W2/W3; W4 is near-lossless). Evals now chain `src.metrics`.
- Questions:
  - (a) How does repair gain vary with size × bits?
  - (b) Does the bit-optimal choice move with scale? (The embedding share of bytes is 26% at 0.6B FP, 18% at 1.7B, 10% at 4B and 15% at 8B; Qwen3-8B has an untied embedding and LM head.)
  - (c) Cross-size frontier: at equal bytes, which (size, bits, repair) wins? E.g. repaired 2-bit 4B (1.95 GB) vs W4 1.7B (1.35 GB) vs FP 1.7B (3.44 GB).

### E7.1 · 17:50 · 4B base results (scaling tier) + machine shutdown
| 4B model | bytes | GSM8K-test | MATH-500 |
|---|---|---|---|
| FP | 8.04 GB | 95.1 [93.9, 96.2] @ 2263 tok | 95.3 [94.2, 96.3] @ 5322 tok |
| W4g128 sg | 2.67 GB | 94.5 @ 2285 | (killed, rerun) |
| W3g128 sg | 2.21 GB | 93.6 @ 2136, loops 0.5% | 91.1 [89.6, 92.6] @ 4796, loops 1.2% |
| W2g64 sg | 1.81 GB | 74.4 @ 4104, loops 23% | (killed, rerun) |
- **Cross-size result:** 4B-W3 at 10.6k GB·tok matches 1.7B-FP on MATH (91.0 @ 20.1k) at about half the compute, and beats 1.7B-W4R (87.3 @ 8.2k). On GSM: 4B-W3 93.6 @ 4.7k vs 1.7B-FP 90.4 @ 7.9k. Quantizing a bigger model beats running a smaller one at FP. 4B-W2 is still in the loopy regime (23%), so it is the 4B repair target.
- 18:00: GPU prices rose, so the machine is being shut down. Killed the 4B SFT ×3 (≈30 min in). Under MPS this also crashed the W2/W4 4B MATH evals (sticky ILLEGAL_ADDRESS). All unfinished work is in `scripts/resume_queue.txt`; see `HANDOFF.md`.
