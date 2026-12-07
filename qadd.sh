#!/bin/bash
# ./qadd.sh [-d dep1,dep2] "<command>"
dep=""; if [ "$1" = "-d" ]; then dep="DEP=$2 :: "; shift 2; fi
printf '%s\n' "${dep}$*" | flock $(dirname "$(readlink -f "$0")")/queue.lock tee -a $(dirname "$(readlink -f "$0")")/queue.txt > /dev/null
