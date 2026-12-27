#!/bin/sh
# Training set 2: the fully built 3D tub, every sequence a different tub (scene/vary.py): floor material,
# rocks, bowl, lily, feathery plants, water, light, camera. 24 sequences of 75 frames, seeds 201-224, 6-24 fish.
# Made on the laptop, rendered on the server, 2026-12-26; stopped after two sequences.
# Safe to re-run: finished steps are skipped. The render is called twice so frames lost to a stopped job are filled.
P=$(cd "$(dirname "$0")/.." && pwd)
PY=${SYNTH_PYTHON:-python3}
B=${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}
i=0
for fish in 14 20 8 24 12 18 6 22 16 10 20 14 24 8 18 12 22 16 6 20 10 14 18 24; do
  seed=$((201 + i)); i=$((i + 1))
  S=$P/data/seq/set2-$(printf %04d $seed)
  [ -f "$S/label_check.json" ] && continue
  mkdir -p "$S"
  echo "$(date +%H:%M) start $S fish=$fish"
  if [ ! -f "$S/scene.blend" ]; then
    "$B" -b -P $P/generate.py -- --out "$S" --seed $seed --frames 75 --fish $fish \
      --params "$(python3 $P/scene/vary.py $seed)" \
      2>&1 | grep -E 'SYNTH (gen|warn)|rror|Traceback|  File '
  fi
  [ -f "$S/scene.blend" ] || { echo "generation failed $S"; continue; }
  for pass in 1 2; do
    [ "$(ls "$S/render" 2>/dev/null | wc -l)" -ge 75 ] && [ "$(ls "$S/truth" 2>/dev/null | wc -l)" -ge 150 ] && break
    SYNTH_JOBS=3 $P/batch/remote.sh "$S" --samples 256 2>&1 | grep -E 'fetched|rror|Traceback|  File ' | grep -v HIPEW
  done
  [ "$(ls "$S/render" 2>/dev/null | wc -l)" -ge 75 ] || { echo "render incomplete $S"; continue; }
  $PY $P/post.py "$S" | tail -1
  $PY $P/labels.py export "$S" | tail -1
  $PY $P/labels.py check "$S" > /dev/null
  $PY $P/labels.py overlay "$S" > /dev/null
  rm -f "$S/scene.blend1"
  echo "$(date +%H:%M) done $S"
done
echo "set2 finished $(date)"
