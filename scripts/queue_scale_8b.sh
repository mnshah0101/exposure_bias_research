set -e
cd "$(dirname "$(readlink -f "$0")")/.."
Q=./qadd.sh
ev(){ local L=""; [ -n "$7" ] && L="--lora $7 --lora_rank 64"
  echo "python -m src.gen --model $2 --data data/$3.jsonl --n $4 --max_tokens $5 --budgets $6 $L --out runs/$1 > runs/$1.log 2>&1 && python -m src.metrics runs/$1 --name $1 >> runs/$1.log 2>&1"; }
B16=0,256,1024,2048,4096,8192; B32=0,256,1024,2048,4096,8192,16384
for b in 3 4; do $Q "python -m src.quantize --calib selfgen:runs/C_fp8b_calib/gen.jsonl.gz --model Qwen/Qwen3-8B --bits $b --group 128 --out models/q8b_w${b}g128_sg > runs/Q_8b_w${b}g128_sg.log 2>&1"; done
$Q "$(ev P2_fp8b_math500 Qwen/Qwen3-8B math500 3 32768 $B32)"
$Q "$(ev P2_fp8b_gsm8k Qwen/Qwen3-8B gsm8k_test 1 32768 $B32)"
$Q "python -m src.gen --model Qwen/Qwen3-8B --data data/train_mix4k.jsonl --limit 2000 --n 2 --max_tokens 12288 --shard 250 --out runs/T_fp8b_train4k > runs/T_fp8b_train4k.log 2>&1 && touch runs/T_fp8b_train4k/DONE"
for tag in w2g128 w3g128 w4g128; do M=models/q8b_${tag}_sg
  $Q -d $M/q2r_meta.json "$(ev P2_q8b_${tag}_sg_math500 $M math500 3 16384 $B16)"
  $Q -d $M/q2r_meta.json "$(ev P2_q8b_${tag}_sg_gsm8k $M gsm8k_test 1 16384 $B16)"
done
for tag in w2g128 w3g128; do M=models/q8b_${tag}_sg; A=models/lora_8b_${tag}_R1ep3
  $Q -d runs/T_fp8b_train4k/DONE,$M/q2r_meta.json "python -m src.sft --student $M --traces \$(ls runs/T_fp8b_train4k/shard*.jsonl.gz) --loss ce --epochs 3 --out $A --name 8b_${tag}_R1ep3 > runs/8b_${tag}_R1ep3.log 2>&1"
  $Q -d $A/train_meta.json "$(ev P5_8b_${tag}_R1ep3_math500 $M math500 3 16384 $B16 $A)"
  $Q -d $A/train_meta.json "$(ev P5_8b_${tag}_R1ep3_gsm8k $M gsm8k_test 1 16384 $B16 $A)"
done
