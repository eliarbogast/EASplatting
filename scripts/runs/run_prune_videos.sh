#!/bin/bash
# presentation videos of scenes being pruned (easplatting.viz.prune_video), plan in docs/RENDERS.md.
#   bash scripts/runs/run_prune_videos.sh preview   # minutes: 960 wide, 30 fps, to check the camera
#   bash scripts/runs/run_prune_videos.sh final     # about 2 min on the RTX 5070 Ti: 60 fps, 2x supersampled
# Videos and stills go to results/showcase/prune_video/ (not tracked); progress to results/prune_video.log.
PY=${PY:-python}
MODE=${1:-preview}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp}
mkdir -p results
exec > >(tee -a results/prune_video.log) 2>&1

# camera per scene: change these after watching the previews
COUNTER="--radius-scale 1.0 --height-scale 1.0 --start 0"
GARDEN="--radius-scale 1.0 --height-scale 1.0 --start 0"

EXTRA=""
[ "$MODE" = preview ] && EXTRA="--preview"

step() {
  echo "== $(date '+%F %T') $*"
  $PY -m easplatting.viz.prune_video "$@" $EXTRA || echo "!! FAILED: $*"
}

# 1 hero: the cutoff eases down to the genome, fading Gaussians glow orange
step sweep --scene counter --layout single --tint $COUNTER
# 2 where it breaks: past the genome to 10% kept and back, next to the unpruned scene
step overshoot --scene counter --layout split --width 1280 $COUNTER
# 3 what goes: kept and removed side by side
step sweep --scene counter --layout removed --width 1280 $COUNTER
# 4 the search: best genome after each GA generation
step evolution --scene counter --layout single $COUNTER
# 5 an outdoor scene, the same hero shot
step sweep --scene garden --layout single --tint $GARDEN

echo "== $(date '+%F %T') prune videos finished ($MODE)"
