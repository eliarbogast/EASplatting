#!/bin/bash
# the two follow-ups on the borrowed-weight leads (docs/archive/analysis_plans.md,
# written before the runs). Needs the results of run_earn.sh. Resumable: finished runs and files are
# skipped. A failed step is logged and the batch goes on. Log: results/followups.log.
PY=${PY:-python}
SCENES="counter bonsai garden bicycle kitchen room stump"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp}
mkdir -p results
exec >>results/followups.log 2>&1

step() {
  echo "== $(date '+%F %T') $*"
  $PY "$@" || echo "!! FAILED: $*"
}

echo "code: $(git rev-parse --short HEAD)"

# A: own genomes and the sweep at the borrowed sizes
for scene in $SCENES; do
  step -m easplatting.runs.unseen_views --scene "$scene" --equal
done

# B: ten per-seed averages, cutoff re-fit, then every view
for scene in $SCENES; do
  step -m easplatting.runs.loso --held-out "$scene" --all-scenes \
    --tau 41 --worst-tau 36 --methods mean_seed --seeds 10
  step -m easplatting.runs.unseen_views --scene "$scene" --averages
done
echo "== $(date '+%F %T') follow-ups finished"
