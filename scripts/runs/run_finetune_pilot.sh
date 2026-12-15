#!/bin/bash
# the fine-tuning-in-the-fitness pilot (docs/archive/analysis_plans.md, written before the run; about
# 1 h on an RTX 5070 Ti), queued behind run_finetune_more.sh. Gives up if that log is
# silent for 1 hour. Resumable. Log: results/finetune_pilot.log.
PY=${PY:-python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp}
mkdir -p results
exec >>results/finetune_pilot.log 2>&1

until grep -q "fine-tuning finished" results/finetune.log; do
  if [ $(($(date +%s) - $(stat -c %Y results/finetune.log))) -gt 3600 ]; then
    echo "!! $(date '+%F %T') fine-tuning log silent for 1 hour, giving up"
    exit 1
  fi
  sleep 60
done

echo "== $(date '+%F %T') pilot, code: $(git rev-parse --short HEAD)"
$PY -m easplatting.runs.finetune_pilot --scene counter || echo "!! FAILED: pilot"
echo "== $(date '+%F %T') pilot finished"
