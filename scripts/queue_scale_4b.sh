set -e
cd "$(dirname "$(readlink -f "$0")")/.."
Q=./qadd.sh
ev(){ # name model data n maxtok budgets [lora]
  local L=""; [ -n "$7" ] && L="--lora $7 --lora_rank 64"
  echo "python -m src.gen --model $2 --data data/$3.jsonl --n $4 --max_tokens $5 --budgets $6 $L --out runs/$1 > runs/$1.log 2>&1 && python -m src.metrics runs/$1 --name $1 >> runs/$1.log 2>&1"; }
SHARDS=""
# 1. quantize 3/4-bit 4B (selfgen calib)
for b in 3 4; do $Q "python -m src.quantize --calib selfgen:runs/C_fp4b_calib/gen.jsonl.gz --model Qwen/Qwen3-4B --bits $b --group 128 --out models/q4b_w${b}g128_sg > runs/Q_4b_w${b}g128_sg.log 2>&1"; done
# 2. FP-4B teacher traces on same train prompts
$Q "python -m src.gen --model Qwen/Qwen3-4B --data data/train_mix4k.jsonl --limit 2000 --n 2 --max_tokens 12288 --shard 250 --out runs/T_fp4b_train4k > runs/T_fp4b_train4k.log 2>&1 && touch runs/T_fp4b_train4k/DONE"
# 3. base evals (test)
$Q "$(ev P2_fp4b_math500 Qwen/Qwen3-4B math500 3 32768 0,256,1024,2048,4096,8192,16384)"
$Q "$(ev P2_fp4b_gsm8k Qwen/Qwen3-4B gsm8k_test 1 32768 0,256,1024,2048,4096,8192,16384)"
$Q "$(ev P2_q4b_w2g64_sg_math500 models/q4b_w2g64_sg math500 3 16384 0,256,1024,2048,4096,8192)"
$Q "$(ev P2_q4b_w2g64_sg_gsm8k models/q4b_w2g64_sg gsm8k_test 1 16384 0,256,1024,2048,4096,8192)"
for b in 3 4; do
  $Q -d models/q4b_w${b}g128_sg/q2r_meta.json "$(ev P2_q4b_w${b}g128_sg_math500 models/q4b_w${b}g128_sg math500 3 16384 0,256,1024,2048,4096,8192)"
  $Q -d models/q4b_w${b}g128_sg/q2r_meta.json "$(ev P2_q4b_w${b}g128_sg_gsm8k models/q4b_w${b}g128_sg gsm8k_test 1 16384 0,256,1024,2048,4096,8192)"
done
# 4. repair: SFT ep3 on FP-4B traces, for 2/3/4-bit 4B
for m in w2g64 w3g128 w4g128; do
  dep=runs/T_fp4b_train4k/DONE; [ $m != w2g64 ] && dep=$dep,models/q4b_${m}_sg/q2r_meta.json
  $Q -d $dep "python -m src.sft --student models/q4b_${m}_sg --traces \$(ls runs/T_fp4b_train4k/shard*.jsonl.gz) --loss ce --epochs 3 --out models/lora_4b_${m}_R1ep3 --name 4b_${m}_R1ep3 > runs/4b_${m}_R1ep3.log 2>&1"
  A=models/lora_4b_${m}_R1ep3
  $Q -d $A/train_meta.json "$(ev P5_4b_${m}_R1ep3_math500 models/q4b_${m}_sg math500 3 16384 0,256,1024,2048,4096,8192 $A)"
  $Q -d $A/train_meta.json "$(ev P5_4b_${m}_R1ep3_gsm8k models/q4b_${m}_sg gsm8k_test 1 16384 0,256,1024,2048,4096,8192 $A)"
done
