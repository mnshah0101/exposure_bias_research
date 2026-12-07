# exposure_bias_research

**Repairing low-bit reasoning models with training, not runtime workarounds.** A class project by Vasili Fovos, Matthew Erickson, Moksh Shah and Jason Chen.

At 2–3 bits per weight, Qwen3 reasoning models loop and fail to stop reasoning. The usual fix is a runtime loop-detector that falls back to the full-precision model. We train a cheap LoRA repair on the frozen quantized model and compare everything on accuracy-vs-compute (GB·tok) curves with budget forcing.

- `report/`: paper draft (ACL format), `main.pdf`
- `LEDGER.md`: every experiment and result, in order. `RESEARCH_PLAN.md`: the original plan
- `HANDOFF.md`: **how to set up and resume on a new machine**
- `src/`: quantization (GPTQ, simulated), generation (vLLM), loop detection, fallbacks, SFT/OPD/GRPO/rescue repair, metrics, figures
- `runs/`: generations, per-trace records and metrics for every evaluation; `figures/`: paper figures + CSVs
- `qrun.sh` / `qadd.sh` / `watchdog.sh`: multi-lane GPU job queue; `scripts/`: model rebuild + pending queue
