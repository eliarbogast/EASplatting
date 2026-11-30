#!/bin/bash
# does the worst-view floor hold on new views? (about 1.5 h on an RTX 5070 Ti); resumes if stopped
#   more fitness views: 64 instead of 32
#   a floor margin: mean 41 dB, worst 36 dB
# compare with the main runs on TEST views only: 64 fitness views overlap the held-out train views
PY=${PY:-python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SCENES="bonsai counter garden bicycle"

# a failure is reported and the rest of the batch carries on
run() {
  echo "== $(date '+%F %T') $*"
  $PY "$@" || echo "FAILED: $*"
}

for scene in $SCENES; do
  run -m easplatting.runs.weighted --scene $scene --seeds 3 --methods sweep,cmaes \
    --views 64
done
for scene in $SCENES; do
  run -m easplatting.runs.weighted --scene $scene --seeds 3 --methods sweep,cmaes \
    --tau 41 --worst-tau 36
done
echo "== $(date '+%F %T') done"
