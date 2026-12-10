#!/bin/bash
# Re-time one cell, arms alternating per process. usage: qe2_cell.sh VENV GPU OUT.jsonl KIND M NxK [ROUNDS] [ARMS...]
# An arm is a worktree name under ~/qe2 (quack-<arm>); "<arm>@tag" reuses that worktree and its cache under another label.
VENV=$1; GPU=$2; OUT=$3; KIND=$4; M=$5; NK=$6; RD=${7:-5}; shift 7; ARMS=(${@:-72205bf 9841cdb}); Q=$HOME/qe2
S=$(dirname $(readlink -f $0)); export PATH=$VENV/bin:$PATH
for r in $(seq 1 $RD); do
  for j in $(seq 0 $((${#ARMS[@]} - 1))); do arm=${ARMS[$(( (j + r) % ${#ARMS[@]} ))]}
    CUDA_VISIBLE_DEVICES=$GPU QUACK_CACHE_DIR=$Q/qcache_${arm%%@*} PYTHONPATH=$Q/quack-${arm%%@*}:$Q/site \
      python $S/qe_bench.py --arm $arm --kind $KIND --round $r --ms $M --nk $NK --out $OUT >> ${OUT%.jsonl}.log 2>&1
  done
done
