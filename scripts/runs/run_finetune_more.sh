#!/bin/bash
# fine-tuning on the five scenes that did not give the hint (docs/archive/analysis_plans.md, written
# before the runs; about 2 h on an RTX 5070 Ti). Needs the main-study results.
# Resumable: finished cases are skipped. Log: results/finetune.log.
PY=${PY:-python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp}
mkdir -p results
exec >>results/finetune.log 2>&1

step() {
  echo "== $(date '+%F %T') $*"
  $PY "$@" || echo "!! FAILED: $*"
}

echo "code: $(git rev-parse --short HEAD)"
# smallest scenes first
for scene in bonsai room kitchen stump bicycle; do
  step -m easplatting.runs.finetune --scene "$scene"
done
echo "== $(date '+%F %T') fine-tuning finished"
