#!/bin/bash
# leave-one-scene-out transfer: all folds at 3 seeds first, then up to 10 (resumes)
set -e
PY=${PY:-python}
METHODS=${METHODS:-sweep,cmaes,ga,random}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# features first, one scene per process: the full-res scores need most of the gpu
for scene in bonsai counter garden bicycle; do
  $PY -m easplatting.runs.weighted --scene $scene --features-only
done
for seeds in 3 10; do
  for scene in bonsai counter garden bicycle; do
    $PY -m easplatting.runs.loso --held-out $scene --seeds $seeds --methods $METHODS
  done
  $PY scripts/runs/summarize_weighted.py
done
