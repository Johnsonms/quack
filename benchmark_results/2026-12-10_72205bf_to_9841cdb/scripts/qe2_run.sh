#!/bin/bash
# usage: qe2_run.sh VENV GPU OUTDIR "KINDS" [ROUNDS]
# Each (round, kind) runs the two arms back to back, order alternating, one process each, on one GPU. Default clocks.
VENV=$1; GPU=$2; OUT=$3; KINDS=$4; RD=${5:-3}; Q=$HOME/qe2; S=$(dirname $(readlink -f $0))
export PATH=$VENV/bin:$PATH; mkdir -p $OUT
ARMS=(72205bf 9841cdb); i=0
for r in $(seq 1 $RD); do
  for kind in $KINDS; do
    for j in 0 1; do arm=${ARMS[$(( (j + r + i) % 2 ))]}
      echo "$(date -u +%T) r$r $kind $arm" >> $OUT/progress.log
      CUDA_VISIBLE_DEVICES=$GPU QUACK_CACHE_DIR=$Q/qcache_$arm PYTHONPATH=$Q/quack-$arm:$Q/site \
        timeout 5400 python $S/qe_bench.py --arm $arm --kind $kind --round $r --out $OUT/cells.jsonl >> $OUT/run_$arm.log 2>&1 \
        || echo "$(date -u +%T) FAIL r$r $kind $arm rc=$?" >> $OUT/progress.log
    done; i=$((i+1))
  done
done
echo "$(date -u +%T) QE_DONE" >> $OUT/progress.log
