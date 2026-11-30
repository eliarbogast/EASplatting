#!/bin/bash
# weighted-genome study, full-res protocol (about 7 h on an RTX 5070 Ti); resumes if stopped
#   one scene: sweep, cmaes, ga at 10 seeds, random at 5
#   leave-one-scene-out: sweep, cmaes, ga at 3 seeds
PY=${PY:-python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SCENES="bonsai counter garden bicycle"

# a failure is reported and the rest of the batch carries on
run() {
  echo "== $(date '+%F %T') $*"
  $PY "$@" || echo "FAILED: $*"
}

for scene in $SCENES; do
  run -m easplatting.runs.weighted --scene $scene --features-only
done
for scene in $SCENES; do
  run -m easplatting.runs.weighted --scene $scene --seeds 10 --methods sweep,cmaes,ga
done
for scene in $SCENES; do
  run -m easplatting.runs.weighted --scene $scene --seeds 5 --methods random
done
run scripts/runs/summarize_weighted.py
for scene in $SCENES; do
  run -m easplatting.runs.loso --held-out $scene --seeds 3 --methods sweep,cmaes,ga
done
run scripts/runs/summarize_weighted.py
echo "== $(date '+%F %T') done"
