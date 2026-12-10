#!/bin/bash
# QE2 one-time setup. Arms = git worktrees of upstream QuACK (read-only clone), both run on the same venv + cutlass-dsl 4.8.1.
# usage: qe2_setup.sh VENV   (VENV: torch >= 2.10 CUDA 13, apache-tvm-ffi, einops, cloudpickle, pytest, pytest-xdist)
set -e
VENV=$1; Q=$HOME/qe2; mkdir -p $Q
[ -d $Q/quack-src ] || git clone -q https://github.com/Dao-AILab/quack.git $Q/quack-src
git -C $Q/quack-src fetch -q origin
for r in 72205bf220f90b3c1cabfdb5fc35160469cb4891:72205bf 9841cdb975331d4db22b7646f24fa3b98d6a6c03:9841cdb; do
  [ -d $Q/quack-${r#*:} ] || git -C $Q/quack-src worktree add -q --detach $Q/quack-${r#*:} ${r%%:*}
done
mkdir -p $Q/site
if ! $VENV/bin/python -c "import importlib.metadata as m,sys; sys.exit(m.version('nvidia-cutlass-dsl')!='4.8.1')" 2>/dev/null; then
  if [ -d $HOME/qe/site/nvidia_cutlass_dsl ]; then rmdir $Q/site && ln -s $HOME/qe/site $Q/site
  else uv pip install -q --python $VENV/bin/python --target $Q/site --no-deps \
    nvidia-cutlass-dsl==4.8.1 nvidia-cutlass-dsl-libs-base==4.8.1 nvidia-cutlass-dsl-libs-core==4.8.1 nvidia-cutlass-dsl-libs-cu13==4.8.1; fi
fi
for arm in 72205bf 9841cdb; do
  PYTHONPATH=$Q/quack-$arm:$Q/site $VENV/bin/python -c "
import quack, cutlass, torch, importlib.metadata as m
print('$arm', quack.__file__, cutlass.__file__, 'torch', torch.__version__, 'dsl', m.version('nvidia-cutlass-dsl'), 'tvm-ffi', m.version('apache-tvm-ffi'))"
done
git -C $Q/quack-72205bf rev-parse HEAD; git -C $Q/quack-9841cdb rev-parse HEAD
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | sort | uniq -c
