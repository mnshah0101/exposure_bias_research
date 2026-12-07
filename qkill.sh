#!/bin/bash
# kill the process group(s) of running queue jobs whose command line matches $1 (kills vLLM children too)
for p in $(pgrep -f "^python -m src"); do
  if tr '\0' ' ' < /proc/$p/cmdline | grep -q -- "$1"; then pg=$(ps -o pgid= -p $p | tr -d ' '); echo "kill group $pg ($p)"; kill -- -$pg; fi
done
