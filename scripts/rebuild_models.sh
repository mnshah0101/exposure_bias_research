#!/bin/bash
# Rebuild the selfgen-calibrated GPTQ models (models/ is not tracked: deterministic from code + tracked calib traces).
# ~3-6 min each on one GPU. Calibration traces live in runs/C_fp*_calib (tracked).
set -e; cd "$(dirname "$0")/.."; source env.sh
q(){ python -m src.quantize --calib selfgen:runs/C_fp$1_calib/gen.jsonl.gz --model Qwen/Qwen3-$2 --bits $3 --group $4 --out models/q$1_w$3g$4_sg > runs/quant_q$1_w$3g$4_sg.log 2>&1; echo "built q$1_w$3g$4_sg"; }
q 1.7b 1.7B 2 32;  q 1.7b 1.7B 3 128; q 1.7b 1.7B 4 128      # 1.7B: paper models
q 4b 4B 2 64;      q 4b 4B 3 128;     q 4b 4B 4 128          # 4B scaling tier
q 8b 8B 2 128                                              # 8B (W3/W4 are built by the queue)
