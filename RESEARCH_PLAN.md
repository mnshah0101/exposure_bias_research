# Research Plan — Repairing 2-Bit Reasoning Models with Training, Not Runtime Workarounds

**Core question.** Can a cheap LoRA adapter on a frozen 2-bit reasoning model remove its long-trace failure modes (loops, budget exhaustion, delayed commitment, unclosed `</think>`) well enough to **match or beat the loop-detect → full-precision-fallback system at equal compute**, without the FP model at serve time?

**Hardware:** 1× B300 (275 GB HBM), 340 GB RAM, 1.2 TB SSD. Everything is sized to fit this box.

Living document. Changes to the plan go in `LEDGER.md` with a reason, and get reflected here.

---

## 0. Guiding principles (how we keep the science honest)

1. **Get to a real number fast.** First milestone: a baseline table on 200 GSM8K problems within the first session. No training code until we know the failure exists in our setup.
2. **One metric that settles it.** Primary metric: **accuracy at matched compute**, where compute = Σ generated tokens × weight-bytes of the model that generated them (counted for both models in fallback). Everything else (loop rate, length, overthinking tokens) is diagnostic.
3. **Pareto curves, not points.** Every method is evaluated at several budgets (2k/4k/8k/16k/32k, with forced answer at budget), which gives an accuracy-vs-compute *curve*. Claims are made about curves, so no method can win just by writing more or less.
4. **Variance is reported.** ≥3 seeds for sampling on small sets (MATH-500, AIME), with bootstrap 95% CIs over problems. Report a difference only if the CI excludes 0 (paired bootstrap on the same problems).
5. **Held-out discipline.** Train on GSM8K-train / MATH-train only. Eval on GSM8K-test, MATH-500 and AIME'24/'25. Loop-detector thresholds are tuned on a dev split carved from *train* and then frozen.
6. **Ablate one thing at a time.** Every repair has a matched control (same data, tokens and steps).
7. **Everything tracked.** MLflow (`./mlruns`) for params/metrics/artifacts of every eval and training run, TensorBoard (`./tb`) for training curves, and `LEDGER.md` for the human-readable story, including negative results.

---

## 1. Setup decisions

| Decision | Choice | Rationale / fallback |
|---|---|---|
| Model | **Qwen3-1.7B** (thinking mode), scale-up check on **Qwen3-4B/8B** | As proposed. If 2-bit 1.7B is dead (≈0% acc), move to 4B/8B, which tolerate quantization better. |
| Quantizer | **GPTQ (in-house implementation, act-order, MSE-clipped scales), w2 with group size g∈{128,64,32}** + RTN control. AQLM 2-bit as a robustness check if time allows | Own GPTQ = no kernel/dependency risk on sm_103 and minutes per model. QTIP needs custom CUDA kernels (risky on B300). AQLM via official repo runs in the background later. |
| Inference of 2-bit | **Simulated quantization**: quantize→dequantize to bf16, serve with vLLM | Numerically identical to the real 2-bit forward pass (up to kernel rounding). Gives fast evals. Speed is reported through the bytes-based compute model, not wall-clock. The proposal explicitly allows this. |
| LoRA on 2-bit | LoRA on the frozen dequantized weights (all linear layers, r=64 default) | Same as QLoRA-style training on the real quantized base. vLLM serves base+LoRA natively for fast rollouts. |
| Sampling | Qwen3 recommended thinking settings: T=0.6, top_p=0.95, top_k=20 | Matches the official card. Greedy is a secondary check (it is known to loop more). |
| Budgets | 16k for dev iteration, **32k for final tables** | 1.7B on B300 with vLLM gives very high throughput, so 32k is affordable. |
| Grading | `\boxed{}` extraction + `math_verify` equivalence | Standard and robust. |
| Compute unit | **GB·tok** = tokens × weight bytes (incl. embeddings, scales and LoRA) | Decode is memory-bandwidth bound, so bytes read per token is the honest cost proxy. Raw tokens × params is also reported as the proposal's literal definition. |

---

## 2. Metrics and failure taxonomy (precise definitions)

For each trace: thinking segment `T` (up to `</think>`), answer segment `A`.

- **Accuracy**: extracted final answer (from `A`, or a forced answer at budget) is equivalent to gold.
- **Loop**: the streaming n-gram detector fires. Definition (frozen after dev tuning): within a sliding window of the last W=2048 tokens, some n-gram (n=32) occurs ≥ k=4 times, *or* the gzip compression ratio of the window falls below a threshold. Also recorded: **loop onset** t_loop = first token where the detector fires.
- Mutually exclusive outcome categories (hierarchical):
  1. **Loop** (detector fired)
  2. **Budget exhaustion** (hit max tokens, no loop)
  3. **Unclosed reasoning** (EOS or answer emitted without ever closing `</think>`)
  4. **Closed, wrong**
  5. **Closed, correct**
- **Delayed commitment / overthinking tokens**: for traces whose thinking contains the correct answer, `T_len − t*`, where t* is the first position where the gold answer appears as a candidate (a boxed or "answer is" pattern, or a final-number match in a sentence). Also reported as a fraction of trace length.
- **Length**: mean/median thinking tokens, total tokens.
- **Compute**: Σ tokens × bytes (per method, per problem).

---

## 3. Phases

### Phase 0 — Infrastructure (day 0)
- venv, vLLM on B300 smoke test, data loaders (GSM8K, MATH-500, MATH-train, AIME24/25), grader, loop detector, MLflow/TB logging, generation-record schema (jsonl with token ids, text, finish reason).
- **Unit tests** on grader + detector using hand-made traces.

### Phase 1 — Does the failure reproduce? (E1.x)
- **E1.1 Damage dial**: Qwen3-1.7B × {bf16, w4g128, w3g128, w2g128, w2g64, w2g32} × GPTQ (+RTN at w2g64 control) on 200 GSM8K, 16k budget.
  *Fig 1:* accuracy, loop rate and mean length vs bits/weight. Goal: pick a "loopy-but-alive" config (acc substantially > 0, loop rate ≫ FP).
- **E1.2 Scale**: same for Qwen3-4B (and 8B if needed). Decide the primary model.
- **E1.3 Decoding sensitivity**: greedy vs T=0.6 vs T=1.0, with and without repetition penalty. This is the strongest *runtime* baseline that needs no FP model; we must beat it too.
- *Decision gate:* if no config shows meaningful looping, fall back to the configuration closest to Alimaskina et al. and report that newer quantizers reduce the problem (a finding in itself).

### Phase 2 — Baselines at full scale (E2.x)
- FP, 2-bit, 2-bit + rep-penalty, **2-bit + loop-detect fallback** (2-bit generates; on detector fire at t_loop, the FP model continues from the prefix truncated to the loop start; compute counts both). Also a "restart" fallback variant (FP from scratch).
- GSM8K-test (1319), MATH-500 (×3 seeds), AIME24+25 (×4 seeds), at 32k.
- *Fig 2:* failure-mode stacked bars per method/benchmark.
- *Fig 3:* survival curve P(not yet looped | t tokens) per method.
- *Fig 4:* accuracy vs compute Pareto (budget sweep) — **the money plot**.

### Phase 3 — Diagnostics: why does it loop? (E3.x, cheap, runs alongside training)
- **Exposure-bias test**: per-position KL(student‖teacher) along (a) teacher traces and (b) student traces. Prediction from Chen et al.: KL is much larger, and grows, on the student's own trajectories. *Fig 5.*
- **Pre-loop signatures**: student entropy and teacher-vs-student log-prob gap in the 512 tokens before loop onset vs matched non-loop positions. If the teacher strongly disagrees just before loops, that motivates on-policy distillation directly. *Fig 6.*

### Phase 4 — Repairs (LoRA on frozen 2-bit) (E4.x)
Training prompts: GSM8K-train + MATH-train (levels 1–5), held out from all evals.
- **R1 SFT distillation (off-policy).** FP teacher samples 4 traces per train prompt (≤16k). Keep correct, loop-free, closed traces (shortest correct per prompt as a variant). LoRA SFT on student.
  - Ablation R1-KD: full-vocab forward-KL to teacher logits on the same traces (vs hard-label SFT).
- **R2 On-policy distillation.** Student (2-bit+LoRA) samples via vLLM with live LoRA. Teacher (FP) scores. Loss = full-vocab reverse KL(student‖teacher) per token on student-generated sequences (truncated to L_max=8k for training). Trains exactly where the student goes, including loop states, where the teacher assigns low probability to repetition.
- **R3 GRPO.** Reward = 1[correct] + 0.1·1[closed `</think>`] − 0.5·1[loop] − λ·max(0, len−L_target)/L_max. Group size G=8, no KL to reference (or small), clip 0.2, token-level loss normalization (Dr.GRPO-style).
  - Ablation R3-acc: correctness-only reward. Is the shaping necessary?
- **R4 Best distillation → GRPO**, and R4' joint loss (OPD-KL + GRPO advantage).
- **Compute-matched controls**: all repairs are compared at equal *training* GPU-hours as well (a secondary axis). Report GPU-h per method vs the 800 GPU-h QAT in Chen et al.

One unified on-policy trainer serves R2/R3/R4: vLLM (colocated, LoRA hot-swap) for rollouts, plus an HF/PEFT model for the loss. Only the advantage source differs (teacher log-ratio vs reward).

### Phase 5 — Final evaluation (E5.x)
- All repaired models through the identical Phase-2 eval (32k, same seeds, same detector).
- *Fig 7:* the Pareto plot with repairs overlaid on FP / 2-bit / fallback.
- *Fig 8:* failure-mode bars before/after each repair.
- *Fig 9:* training curves (accuracy, loop rate, length vs step) for R2/R3.
- *Table 1:* acc / loop % / budget-exhausted % / unclosed % / mean len / overthinking tokens / compute per problem, all methods × benchmarks, with 95% CIs.
- **Success criterion (pre-registered):** the repaired 2-bit model's accuracy ≥ fallback's accuracy at equal mean compute (on the Pareto curve), on GSM8K and MATH-500, with paired-bootstrap CI.

### Phase 6 — Robustness and stretch goals (if time)
- Repeat the best repair on a second quantizer (AQLM or RTN) and/or Qwen3-4B.
- LoRA rank sweep (r ∈ {8, 32, 128}): how much capacity does repair need?
- Does the repair transfer out of domain (train on GSM8K only → eval on MATH/AIME)?
- Real-kernel wall-clock check for one config, to validate the bytes-based compute proxy.

---

## 4. Risks and mitigations

| Risk | Mitigation |
|---|---|
| 2-bit 1.7B is completely broken | Damage dial picks g32 or 4B/8B; mixed-precision (keep first/last layers at 4-bit) as a last resort, documented. |
| Loops are rare under T=0.6 | Also report greedy (loops are much more common there); choose the primary decode setting before seeing repair results. |
| vLLM/torch incompatibility on sm_103 | Pin versions; fallback to HF generate with static cache (slower, but fine for 200-problem dev sets). |
| On-policy/GRPO instability | Small lr (1e-5 to 5e-5 for LoRA), grad clip 1.0, monitor KL and entropy, early checkpoints every 25 steps with quick 200-problem evals. |
| Detector tuning leaks into results | Freeze the detector after Phase 1 on train-dev, and report sensitivity of results to thresholds (appendix fig). |
| Reward hacking (short wrong answers) | Accuracy is in the reward; track overthinking tokens and accuracy together; Pareto evaluation. |

---

## 5. Directory layout
```
q2r/
  RESEARCH_PLAN.md   LEDGER.md
  src/        quantize.py gen.py grade.py detect.py metrics.py fallback.py
              sft.py onpolicy.py (OPD+GRPO) diagnostics.py figures.py track.py
  data/       benchmarks + train prompts + teacher traces
  models/     quantized checkpoints (dequantized bf16), LoRA adapters
  runs/       generations (jsonl), per-run summaries
  mlruns/     MLflow store      tb/  TensorBoard
  figures/    final figures (png+pdf)
```
