#!/bin/bash
# Multi-lane GPU job queue.  ./qrun.sh <lane>.  Lines in queue.txt:  [DEP=f1,f2 ::] command
# Jobs whose DEP files don't exist yet are re-queued at the end (never hold a lane).
# Each job runs in its own process group (setsid) -> ./qkill.sh <pattern> kills it incl. vLLM children.
source "$(dirname "$(readlink -f "$0")")/env.sh"
LANE=$1; touch queue.txt queue.ptr
while true; do
  line=$(flock queue.lock bash -c 'n=$(cat queue.ptr 2>/dev/null); n=${n:-0}; t=$(wc -l < queue.txt); if [ "$n" -lt "$t" ]; then echo $((n+1)) > queue.ptr; sed -n "$((n+1))p" queue.txt; fi')
  if [ -z "$line" ]; then sleep 10; continue; fi
  deps=""; cmd="$line"
  if [[ "$line" == DEP=* ]]; then deps="${line%% ::*}"; deps="${deps#DEP=}"; cmd="${line#* :: }"; fi
  ok=1; IFS=',' read -ra D <<< "$deps"; for f in "${D[@]}"; do [ -n "$f" ] && [ ! -e "$f" ] && ok=0; done
  if [ $ok = 0 ]; then printf '%s\n' "$line" | flock queue.lock tee -a queue.txt > /dev/null; sleep 5; continue; fi
  echo "[$(date +%m-%d\ %H:%M:%S)] L$LANE START $cmd" >> queue.log
  # throughput jobs get a capped SM share under MPS so latency-bound on-policy rollouts stay fast
  if [[ "$cmd" == *"src.sft"* || "$cmd" == *"src.gen"* || "$cmd" == *"src.rescue"* ]]; then export CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=40; else unset CUDA_MPS_ACTIVE_THREAD_PERCENTAGE; fi
  t0=$(date +%s); setsid bash -c "$cmd" > /dev/null 2>&1; rc=$?; dt=$(( $(date +%s) - t0 ))
  echo "[$(date +%m-%d\ %H:%M:%S)] L$LANE END rc=$rc ${dt}s $cmd" >> queue.log
  # fast failure (startup race) -> retry once, after a pause
  if [ $rc != 0 ] && [ $rc != 143 ] && [ $rc != 137 ] && [ $dt -lt 120 ] && [[ "$line" != *"#retry"* ]]; then sleep 30; printf '%s #retry\n' "$line" | flock queue.lock tee -a queue.txt > /dev/null; fi
done
