#!/bin/bash
# "does the GA earn its place?" (docs/archive/analysis_plans.md): seven-scene leave-one-scene-out and
# the fine-tuning proof of concept. Resumable: finished runs are skipped. A failed step
# is logged and the batch goes on. Progress is appended to results/earn.log.
PY=${PY:-python}
SCENES="counter bonsai garden bicycle kitchen room stump"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp}
mkdir -p results
exec >>results/earn.log 2>&1

step() {
  echo "== $(date '+%F %T') $*"
  $PY "$@" || echo "!! FAILED: $*"
}

loso() {
  # methods, seeds
  for scene in $SCENES; do
    step -m easplatting.runs.loso --held-out "$scene" --all-scenes \
      --tau 41 --worst-tau 36 --batch-size 2 --methods "$1" --seeds "$2"
  done
}

# features first, one scene per process
for scene in $SCENES; do
  step -m easplatting.runs.weighted --scene "$scene" --features-only
done

# study 1, the primary arms
loso sweep,mean,ga 3

# study 2
for scene in counter garden; do
  step -m easplatting.runs.finetune --scene "$scene"
done

# study 1, the other searcher, then every arm up to 10 seeds
loso cmaes 3
loso sweep,mean,ga 10
loso cmaes 10
for scene in $SCENES; do
  step -m easplatting.runs.unseen_views --scene "$scene" --loso
done
echo "== $(date '+%F %T') batch finished"
