#!/bin/bash
# usage: qe_locked.sh GPU SM_MHZ MEM_MHZ -- CMD...   Locks clocks on GPU, runs CMD, always resets.
G=$1; F=$2; MEM=$3; shift 4
sudo -n nvidia-smi -i $G -lgc $F,$F >/dev/null && sudo -n nvidia-smi -i $G -lmc $MEM,$MEM >/dev/null
trap 'sudo -n nvidia-smi -i '$G' -rgc >/dev/null; sudo -n nvidia-smi -i '$G' -rmc >/dev/null; echo "$(date -u +%T) RESET gpu'$G'"' EXIT
echo "$(date -u +%T) LOCKED gpu$G sm=$(nvidia-smi -i $G --query-gpu=clocks.sm --format=csv,noheader)"
"$@"
