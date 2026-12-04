#!/bin/bash
# queued behind run_after_earn.sh: the rendered explainer visuals (easplatting.viz.explain).
# Waits for "queue finished" in results/after_earn.log; gives up if neither log has
# moved for 4 hours. Progress is appended to results/visuals.log.
PY=${PY:-python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp}
exec >>results/visuals.log 2>&1

until grep -q "queue finished" results/after_earn.log 2>/dev/null; do
  newest=$(stat -c %Y results/earn.log results/after_earn.log | sort -n | tail -1)
  if [ $(($(date +%s) - newest)) -gt 14400 ]; then
    echo "!! $(date '+%F %T') both logs silent for 4 hours, giving up"
    exit 1
  fi
  sleep 300
done

step() {
  echo "== $(date '+%F %T') $*"
  $PY "$@" || echo "!! FAILED: $*"
}

# one scene per process, so a failure costs one scene
# gifs for the demo scene only, they are large; stills for two more
step -m easplatting.viz.explain score cutoff fitness orbit --scene counter
for scene in garden bicycle; do
  step -m easplatting.viz.explain score --scene "$scene"
done
echo "== $(date '+%F %T') visuals finished"
