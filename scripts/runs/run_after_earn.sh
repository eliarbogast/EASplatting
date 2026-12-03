#!/bin/bash
# queued behind run_earn.sh: waits for it, then makes the figures of both studies and
# the counter presentation videos. Gives up if the batch log is silent for 3 hours.
# Videos stay in results/ (not tracked); progress is appended to results/after_earn.log.
PY=${PY:-python}
SCENES="counter bonsai garden bicycle kitchen room stump"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp}
exec >>results/after_earn.log 2>&1

until grep -q "batch finished" results/earn.log; do
  if [ $(($(date +%s) - $(stat -c %Y results/earn.log))) -gt 10800 ]; then
    echo "!! $(date '+%F %T') batch log silent for 3 hours, giving up"
    exit 1
  fi
  sleep 300
done

step() {
  echo "== $(date '+%F %T') $*"
  $PY "$@" || echo "!! FAILED: $*"
}

# study tables and summaries into the tracked folder
for scene in $SCENES; do
  source=results/loso/${scene}_t41_w36_7s/summary.json
  if [ -f "$source" ]; then
    mkdir -p "figures/loso/${scene}_t41_w36_7s"
    cp "$source" "figures/loso/${scene}_t41_w36_7s/"
  fi
done
step scripts/runs/summarize_earn.py | tee figures/loso/summary_earn.txt
step -m easplatting.viz.plot_earn curves transfer finetune
step -m easplatting.viz.showcase transfer --scene $SCENES

# counter demo videos, the ga genome (all ten seeds pass on every unseen view)
for path in flythrough orbit; do
  step -m easplatting.viz.orbit --run results/weighted/counter_t41_w36 \
    --method ga --path "$path"
done
echo "== $(date '+%F %T') queue finished"
