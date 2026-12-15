#!/bin/bash
# Confirmation on scenes the settings were not tuned on (about 4 h on an RTX 5070 Ti); resumes if stopped.
# Needs: bash scripts/setup/get_data.sh mipnerf360 kitchen room stump (and nb-checkpoints).
# Frozen before the runs: the main setting (weighted genome, 41 / 36, 32 evenly spaced
# fitness views, 10 seeds). Claim to test: CMA-ES and GA keep fewer Gaussians than the best
# single score (picked on fitness views) at 40 / 35 on test AND on all unseen views.
# Second arm, chosen after the bicycle check: fitness views by camera coverage, 5 seeds.
PY=${PY:-python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MARGIN="--tau 41 --worst-tau 36"
FEATURES="max opacity volume views camdist sum density lg fisher learned2"
SCENES="kitchen room stump"

# a failure is reported and the rest of the batch carries on
run() {
  echo "== $(date '+%F %T') $*"
  $PY "$@" || echo "FAILED: $*"
}

echo "code: $(git rev-parse --short HEAD)"
sweeps=""
for f in $FEATURES; do
  sweeps="$sweeps,sweep_$f,sweep_${f}_low"
done
sweeps=${sweeps#,}

for scene in $SCENES; do
  run -m easplatting.runs.weighted --scene $scene --features-only
  run -m easplatting.runs.weighted --scene $scene --methods $sweeps $MARGIN \
    --out results/single_sweeps/${scene}_t41_w36
  run -m easplatting.runs.weighted --scene $scene --seeds 10 \
    --methods sweep,cmaes,ga $MARGIN
done
for scene in $SCENES; do
  run -m easplatting.runs.weighted --scene $scene --seeds 5 --methods cmaes,ga \
    --view-select coverage $MARGIN
done
# added after the runs above (2026-12-15): random search, 5 seeds, as in the main study
for scene in $SCENES; do
  run -m easplatting.runs.weighted --scene $scene --seeds 5 --methods random $MARGIN
done
for scene in $SCENES; do
  run -m easplatting.runs.unseen_views --scene $scene --tags _t41_w36 _t41_w36_cov
done
for scene in $SCENES; do
  run -m easplatting.runs.photo_eval --scene $scene --extra _t41_w36_cov
done
echo "== $(date '+%F %T') done"
