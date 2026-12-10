#!/bin/bash
# Full correctness suite of one arm. usage: qe2_tests.sh VENV ARM OUTDIR "GPUS(comma)" [extra pytest args]
# One xdist worker per GPU (the repo's conftest pins workers round-robin), async compile pool for cold caches.
VENV=$1; ARM=$2; OUT=$3; GPUS=$4; shift 4; Q=$HOME/qe2; mkdir -p $OUT
export PATH=$VENV/bin:$PATH
NG=$(echo $GPUS | tr ',' '\n' | wc -l)
cd $Q/quack-$ARM
CUDA_VISIBLE_DEVICES=$GPUS QUACK_CACHE_DIR=$Q/tcache_$ARM PYTHONPATH=$Q/quack-$ARM:$Q/site \
  python -m pytest tests -n $NG --async-compile=32 -p no:cacheprovider -q -rfEs --junitxml=$OUT/junit_$ARM.xml "$@" > $OUT/pytest_$ARM.log 2>&1
echo "rc=$?" >> $OUT/pytest_$ARM.log; tail -5 $OUT/pytest_$ARM.log
