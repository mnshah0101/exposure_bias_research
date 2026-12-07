#!/bin/bash
# Keeps queue lanes 1-5 alive and logs GPU/job health every 3 min.
cd "$(dirname "$0")"
while true; do
  for l in 1 2 3 4 5; do
    if ! pgrep -f "^/bin/bash ./qrun.sh $l\$" > /dev/null; then
      setsid nohup ./qrun.sh $l > /dev/null 2>&1 < /dev/null &
      echo "$(date -u +%m-%d\ %H:%M) restarted lane $l" >> runs/watchdog.log
    fi
  done
  echo "$(date -u +%m-%d\ %H:%M) jobs=$(pgrep -fc '^python -m src') mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)MiB pending=$(( $(wc -l < queue.txt) - $(cat queue.ptr) ))" >> runs/watchdog.log
  sleep 180
done
