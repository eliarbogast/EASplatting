#!/bin/bash
# weighted-feature genome, full-res protocol, all four scenes (resumes if stopped)
set -e
PY=${PY:-python}
METHODS=${METHODS:-sweep,cmaes,ga,random}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# features first, one scene per process: the full-res scores need most of the gpu
for scene in bonsai counter garden bicycle; do
  $PY -m easplatting.runs.weighted --scene $scene --features-only
done
for scene in bonsai counter garden bicycle; do
  $PY -m easplatting.runs.weighted --scene $scene --seeds 10 --methods $METHODS
done
$PY scripts/runs/summarize_weighted.py
