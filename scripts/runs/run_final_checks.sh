#!/bin/bash
# Checks before the write-up (about 2 h on an RTX 5070 Ti); resumes if stopped.
# Needs the 41 / 36 results of run_overnight.sh.
# Success, written before the runs: (1) DSCF5661 holds 35 dB in every seed without "sum";
# (2) coverage or 64 views passes more seeds on unseen views than main-study seeds 0-2.
PY=${PY:-python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MARGIN="--tau 41 --worst-tau 36"

# a failure is reported and the rest of the batch carries on
run() {
  echo "== $(date '+%F %T') $*"
  $PY "$@" || echo "FAILED: $*"
}

echo "code: $(git rev-parse --short HEAD)"

# 1. bonsai without "sum", which alone damages the same test view
run -m easplatting.runs.weighted --scene bonsai --seeds 10 --methods cmaes,ga \
  --drop sum $MARGIN

# 2. bicycle with fitness views picked by camera coverage, and with 64 of them
run -m easplatting.runs.weighted --scene bicycle --seeds 3 --methods cmaes \
  --view-select coverage $MARGIN
run -m easplatting.runs.weighted --scene bicycle --seeds 3 --methods cmaes \
  --views 64 $MARGIN

# 3. every genome on every view
run -m easplatting.runs.unseen_views --scene bonsai --tags _t41_w36 _t41_w36_nosum
run -m easplatting.runs.unseen_views --scene counter
run -m easplatting.runs.unseen_views --scene garden
run -m easplatting.runs.unseen_views --scene bicycle \
  --tags _t41_w36 _t41_w36_cov _t41_w36_v64

# 4. photos, size and speed (last: timing wants an otherwise idle GPU)
run -m easplatting.runs.photo_eval --scene bonsai --extra _t41_w36_nosum
for scene in counter garden bicycle; do
  run -m easplatting.runs.photo_eval --scene $scene
done
echo "== $(date '+%F %T') done"
