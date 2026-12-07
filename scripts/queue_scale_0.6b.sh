set -e
cd "$(dirname "$(readlink -f "$0")")/.."
Q=./qadd.sh
ev(){ local L=""; [ -n "$7" ] && L="--lora $7 --lora_rank 64"
  echo "python -m src.gen --model $2 --data data/$3.jsonl --n $4 --max_tokens $5 --budgets $6 $L --out runs/$1 > runs/$1.log 2>&1 && python -m src.metrics runs/$1 --name $1 >> runs/$1.log 2>&1"; }
B16=0,256,1024,2048,4096,8192; B32=0,256,1024,2048,4096,8192,16384
$Q "python -m src.gen --model Qwen/Qwen3-0.6B --data data/train_mix4k.jsonl --limit 400 --max_tokens 4096 --out runs/C_fp0.6b_calib > runs/C_fp0.6b_calib.log 2>&1 && touch runs/C_fp0.6b_calib/DONE"
$Q "python -m src.gen --model Qwen/Qwen3-0.6B --data data/train_mix4k.jsonl --limit 2000 --n 2 --max_tokens 12288 --shard 250 --out runs/T_fp0.6b_train4k > runs/T_fp0.6b_train4k.log 2>&1 && touch runs/T_fp0.6b_train4k/DONE"
$Q "$(ev P2_fp0.6b_math500 Qwen/Qwen3-0.6B math500 3 32768 $B32)"
$Q "$(ev P2_fp0.6b_gsm8k Qwen/Qwen3-0.6B gsm8k_test 1 32768 $B32)"
for m in "2 32" "3 128" "4 128"; do set -- $m; tag=w$1g$2
  M=models/q0.6b_${tag}_sg; A=models/lora_0.6b_${tag}_R1ep3
  $Q -d runs/C_fp0.6b_calib/DONE "python -m src.quantize --calib selfgen:runs/C_fp0.6b_calib/gen.jsonl.gz --model Qwen/Qwen3-0.6B --bits $1 --group $2 --out $M > runs/Q_0.6b_${tag}_sg.log 2>&1"
  $Q -d $M/q2r_meta.json "$(ev P2_q0.6b_${tag}_sg_math500 $M math500 3 16384 $B16)"
  $Q -d $M/q2r_meta.json "$(ev P2_q0.6b_${tag}_sg_gsm8k $M gsm8k_test 1 16384 $B16)"
  $Q -d runs/T_fp0.6b_train4k/DONE,$M/q2r_meta.json "python -m src.sft --student $M --traces \$(ls runs/T_fp0.6b_train4k/shard*.jsonl.gz) --loss ce --epochs 3 --out $A --name 0.6b_${tag}_R1ep3 > runs/0.6b_${tag}_R1ep3.log 2>&1"
  $Q -d $A/train_meta.json "$(ev P5_0.6b_${tag}_R1ep3_math500 $M math500 3 16384 $B16 $A)"
  $Q -d $A/train_meta.json "$(ev P5_0.6b_${tag}_R1ep3_gsm8k $M gsm8k_test 1 16384 $B16 $A)"
done
