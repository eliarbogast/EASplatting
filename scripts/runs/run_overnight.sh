#!/bin/bash
# GA vs CMA-ES at the 41 / 36 floors (about 10 h on an RTX 5070 Ti); resumes if stopped
# the analysis plan, written before the runs, is in docs/archive/analysis_plans.md
PY=${PY:-python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SCENES="bonsai counter garden bicycle"
FEATURES="max opacity volume views camdist sum density lg fisher learned2"
MARGIN="--tau 41 --worst-tau 36"

# a failure is reported and the rest of the batch carries on
run() {
  echo "== $(date '+%F %T') $*"
  $PY "$@" || echo "FAILED: $*"
}

echo "code: $(git rev-parse --short HEAD)"

# 1. every single score alone, keeping high or low values, at both floor settings
sweeps=""
for f in $FEATURES; do
  sweeps="$sweeps,sweep_$f,sweep_${f}_low"
done
sweeps=${sweeps#,}
for scene in $SCENES; do
  run -m easplatting.runs.weighted --scene $scene --methods $sweeps \
    --out results/single_sweeps/$scene
  run -m easplatting.runs.weighted --scene $scene --methods $sweeps $MARGIN \
    --out results/single_sweeps/${scene}_t41_w36
done

# 2. the main study at the margin: ga and cmaes to 10 seeds, random to 5
for scene in $SCENES; do
  run -m easplatting.runs.weighted --scene $scene --seeds 10 --methods cmaes,ga $MARGIN
done
for scene in $SCENES; do
  run -m easplatting.runs.weighted --scene $scene --seeds 5 --methods random $MARGIN
done

# 3. controls: ga with 32 children, cmaes from a random start
for scene in $SCENES; do
  run -m easplatting.runs.weighted --scene $scene --seeds 3 \
    --methods ga_c32,cmaes_rs $MARGIN
done

# 4. four times the budget, one seed at a time so a short night stays balanced
for seeds in 1 2 3 4 5; do
  for scene in $SCENES; do
    # 5 seeds indoors, 3 outdoors
    if [[ $seeds -gt 3 && ($scene == garden || $scene == bicycle) ]]; then
      continue
    fi
    run -m easplatting.runs.weighted --scene $scene --seeds $seeds \
      --methods cmaes,ga --evals 5216 $MARGIN
  done
done
echo "== $(date '+%F %T') done"
