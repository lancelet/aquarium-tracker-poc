#!/bin/sh
# Training set 4, made on the render server as set 3 was: shorter sequences, more of them, and more variety
# (scene/vary.py wider()): depth of field from wide open to closed, motion blur, light, bigger and plumper fish that
# keep nearer the surface, and a different camera look (exposure, bloom, softness, colour, noise, compression) each.
# Three in five use the photographed tub, the rest a different built tub each. Each sequence draws its fish from its
# own cast (--cast-seed = seed), so looks differ more between sequences than in set 3.
#
# Start:  ssh hercules 'cd /data/render-server/simulated-medaka && mkdir -p data/batch &&
#           setsid nohup sh batch/set4.sh >> data/batch/set4.log 2>&1 < /dev/null &'
# Options by environment: SET4_FRAMES=96, SET4_SAMPLES=96, SET4_FIRST=401, SET4_COUNT=24, SET4_UNTIL=HHMM (start no
# new sequence after this time of day; for a run that has to end by morning), SET4_PREFIX=set4.
# Safe to re-run: finished steps are skipped.
HERE=$(cd "$(dirname "$0")/.." && pwd)
RS=$(dirname "$HERE"); M=/rs/$(basename "$HERE")
FRAMES=${SET4_FRAMES:-96}; SAMPLES=${SET4_SAMPLES:-96}; PREFIX=${SET4_PREFIX:-set4}
FIRST=${SET4_FIRST:-401}; COUNT=${SET4_COUNT:-24}
V=${SET4_VARY:-}                             # "set5": the settings of scene/vary.py closer() (set 5), with SET4_PREFIX=set5 SET4_FIRST=501;
                                             # "set6": those of finny() (set 6: fins and tails), with SET4_PREFIX=set6 SET4_FIRST=601
U="$(id -u):$(id -g)"
blender() { docker run --rm --user "$U" -e HOME=/tmp "$@"; }
B="-v $RS:/rs blender-render:5.3.1 /rs/blender-5.3.1-linux-x64/blender"
py() { docker run --rm --user "$U" -e HOME=/tmp -e PYTHONPATH=/rs/pydeps -v $RS:/rs aquarium-tracker-poc:44f11d13e25f python "$@"; }
count() { ls "$1" 2>/dev/null | wc -l; }
late() {                                    # true once the clock has passed SET4_UNTIL, read as a time of the coming night
  [ -z "$SET4_UNTIL" ] && return 1
  now=$(date +%H%M); now=${now#0}; [ "$now" -lt 1200 ] && [ "$now" -ge "${SET4_UNTIL#0}" ]
}

echo "$(date) $PREFIX: code $(cat "$HERE/VERSION" 2>/dev/null || echo unknown)"
i=0
for fish in 12 20 8 16 24 10 18 6 22 14 9 17 13 21 7 19 11 23 15 8 20 12 16 10; do
  seed=$((FIRST + i)); i=$((i + 1))
  [ $i -gt $COUNT ] && break
  late && { echo "$(date +%H:%M) past $SET4_UNTIL: stopping"; break; }
  NAME=$PREFIX-$(printf %04d $seed)
  S=$HERE/data/seq/$NAME; C=$M/data/seq/$NAME
  [ -f "$S/label_check.json" ] && continue
  mkdir -p "$S"
  case $((seed % 5)) in 0|2) kind=scene;; *) kind=matched;; esac
  echo "$(date +%H:%M) start $NAME fish=$fish $kind"
  if [ ! -f "$S/scene.blend" ]; then
    blender $B -b -P $M/generate.py -- --out $C --seed $seed --frames $FRAMES --fish $fish --cast-seed $seed \
      --params "$(py $M/scene/vary.py $seed $kind params $V)" --shoal "$(py $M/scene/vary.py $seed $kind shoal $V)" \
      --behaviour "$(py $M/scene/vary.py $seed $kind behaviour $V)" 2>&1 | grep -E 'SYNTH (gen|warn)|rror|Traceback|  File '
  fi
  [ -f "$S/scene.blend" ] || { echo "generation failed $NAME"; continue; }
  for jobs in 3 2 1; do
    [ "$(count "$S/render")" -ge $FRAMES ] && [ "$(count "$S/truth")" -ge $((3 * FRAMES)) ] && break
    for j in $(seq 0 $((jobs - 1))); do
      blender --device nvidia.com/gpu=all $B -b $C/scene.blend -P $M/render.py -- \
        --jobs $jobs --job $j --samples $SAMPLES 2>&1 | grep -E 'rror|Traceback|  File ' | grep -v HIPEW | sed "s/^/[$j] /" &
    done
    wait
    echo "$(date +%H:%M) pass with $jobs: $(count "$S/render") pictures, $(count "$S/truth") truth files"
  done
  [ "$(count "$S/render")" -ge $FRAMES ] && [ "$(count "$S/truth")" -ge $((3 * FRAMES)) ] || { echo "render incomplete $NAME"; continue; }
  py $M/post.py $C --params "$(py $M/scene/vary.py $seed $kind post $V)" | tail -1
  py $M/labels.py export $C | tail -1
  py $M/labels.py check $C > /dev/null
  py $M/labels.py overlay $C > /dev/null
  rm -f "$S/scene.blend1" "$S/scene.blend"
  [ -f "$S/label_check.json" ] && echo "$(date +%H:%M) done $NAME" || echo "labels failed $NAME"
done
echo "$PREFIX finished $(date)"
