#!/bin/sh
# Set 3 again with a different camera look: the same renders and labels, graded anew (post.py) with the varied
# exposure, bloom, softness, colour, noise and compression of set 4 (scene/vary.py repost()). No rendering; CPU only.
# Makes data/seq/set3v-NNNN/ beside each finished data/seq/set3-NNNN/, sharing its render/, labels and flow by links.
#
# Start:  ssh hercules 'cd /data/render-server/simulated-medaka && sh batch/set3v.sh >> data/batch/set3v.log 2>&1'
HERE=$(cd "$(dirname "$0")/.." && pwd)
RS=$(dirname "$HERE"); M=/rs/$(basename "$HERE")
U="$(id -u):$(id -g)"
py() { docker run --rm --user "$U" -e HOME=/tmp -e PYTHONPATH=/rs/pydeps -v $RS:/rs aquarium-tracker-poc:44f11d13e25f python "$@"; }
for S in "$HERE"/data/seq/set3-0*; do
  [ -f "$S/label_check.json" ] && [ -d "$S/render" ] || continue
  n=$(basename "$S"); seed=${n#set3-0}; V=$HERE/data/seq/set3v-0$seed
  [ -f "$V/post.json" ] && continue
  mkdir -p "$V"
  for f in render sequence.json labels.json flow mot; do ln -sfn "../$n/$f" "$V/$f"; done
  py $M/post.py $M/data/seq/set3v-0$seed --params "$(py $M/scene/vary.py $((seed + 1000)) matched post)" | tail -1
  echo "$(date +%H:%M) done set3v-0$seed"
done
echo "set3v finished $(date)"
