#!/bin/sh
# Training set 3, made entirely on the render server (hercules): generation, rendering, grading, labels and checks.
# The laptop only pushes this folder (batch/push.sh) and starts this; it can then go away.
#
#   12 sequences of 240 frames (8 s), seeds 301-312, 6-24 fish drawn from the cast of seed 1 (generate.py
#   --cast-seed): individuals that differ a little in look and recur from one sequence to the next. Odd seeds use the
#   photographed tub (as set 1), even seeds a different built 3D tub each (as set 2, scene/vary.py).
#   Labels include the body-coordinate pass and motion vectors, girth, individual_id and appearance.
#
# Needs, beside this folder on the server: Blender 5.3.1 unpacked in the folder above it, the images blender-render:5.3.1
# and aquarium-tracker-poc:44f11d13e25f (python with numpy and opencv), and scipy in pydeps/ in the folder above.
# Start:  ssh hercules 'cd /data/render-server/simulated-medaka && mkdir -p data/batch &&
#           setsid nohup sh batch/set3.sh >> data/batch/set3.log 2>&1 < /dev/null &'
# Safe to re-run: finished steps are skipped, and frames lost to a stopped renderer are filled by the next pass.
# Options by environment: SET3_ONLY="301 302" (just these seeds), SET3_FRAMES=240, SET3_PREFIX=set3.
# (Set 3 itself was started on 2026-12-27 from the layout before this folder existed; this is the same recipe.)
HERE=$(cd "$(dirname "$0")/.." && pwd)
RS=$(dirname "$HERE"); M=/rs/$(basename "$HERE")        # the folder above is the container's /rs; this folder inside it
FRAMES=${SET3_FRAMES:-240}
PREFIX=${SET3_PREFIX:-set3}
U="$(id -u):$(id -g)"
blender() { docker run --rm --user "$U" -e HOME=/tmp "$@"; }
B="-v $RS:/rs blender-render:5.3.1 /rs/blender-5.3.1-linux-x64/blender"
py() { docker run --rm --user "$U" -e HOME=/tmp -e PYTHONPATH=/rs/pydeps -v $RS:/rs aquarium-tracker-poc:44f11d13e25f python "$@"; }
count() { ls "$1" 2>/dev/null | wc -l; }

echo "$(date) $PREFIX: code $(cat "$HERE/VERSION" 2>/dev/null || echo unknown)"
i=0
for fish in 14 20 8 24 12 18 6 22 16 10 20 24; do
  seed=$((301 + i)); i=$((i + 1))
  [ -n "$SET3_ONLY" ] && ! echo " $SET3_ONLY " | grep -q " $seed " && continue
  NAME=$PREFIX-$(printf %04d $seed)
  S=$HERE/data/seq/$NAME; C=$M/data/seq/$NAME
  [ -f "$S/label_check.json" ] && continue
  mkdir -p "$S"
  echo "$(date +%H:%M) start $NAME fish=$fish"
  if [ ! -f "$S/scene.blend" ]; then
    if [ $((seed % 2)) = 1 ]; then
      set -- --backdrop matched --params '{"fps": 29.97}'
    else
      set -- --params "$(py $M/scene/vary.py $seed)"
    fi
    blender $B -b -P $M/generate.py -- --out $C --seed $seed --frames $FRAMES --fish $fish \
      --cast-seed 1 "$@" 2>&1 | grep -E 'SYNTH (gen|warn)|rror|Traceback|  File '
  fi
  [ -f "$S/scene.blend" ] || { echo "generation failed $NAME"; continue; }
  # three renderers share the GPU; with many fish one can run out of memory, so later passes use fewer
  for jobs in 3 2 1; do
    [ "$(count "$S/render")" -ge $FRAMES ] && [ "$(count "$S/truth")" -ge $((3 * FRAMES)) ] && break
    for j in $(seq 0 $((jobs - 1))); do
      blender --device nvidia.com/gpu=all $B -b $C/scene.blend -P $M/render.py -- \
        --jobs $jobs --job $j --samples 256 2>&1 | grep -E 'rror|Traceback|  File ' | grep -v HIPEW | sed "s/^/[$j] /" &
    done
    wait
    echo "$(date +%H:%M) pass with $jobs: $(count "$S/render") pictures, $(count "$S/truth") truth files"
  done
  [ "$(count "$S/render")" -ge $FRAMES ] && [ "$(count "$S/truth")" -ge $((3 * FRAMES)) ] || { echo "render incomplete $NAME"; continue; }
  if [ $((seed % 2)) = 1 ]; then
    py $M/post.py $C --params '{"bloom":0.7,"bloom_threshold":0.40}' | tail -1
  else
    py $M/post.py $C | tail -1
  fi
  py $M/labels.py export $C | tail -1
  py $M/labels.py check $C > /dev/null
  py $M/labels.py overlay $C > /dev/null
  rm -f "$S/scene.blend1"
  [ -f "$S/label_check.json" ] && echo "$(date +%H:%M) done $NAME" || echo "labels failed $NAME"
done
echo "$PREFIX finished $(date)"
