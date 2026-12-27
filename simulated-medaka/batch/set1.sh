#!/bin/sh
# Training set 1: 12 sequences of 150 frames over the calm matched tub, seeds 101-112, 8-24 fish.
# Same recipe as matched-0024 (256 samples, glow in post). Made on the laptop, rendered on the server, 2026-12-26. Safe to re-run: finished steps are skipped.
P=$(cd "$(dirname "$0")/.." && pwd)
PY=${SYNTH_PYTHON:-python3}
B=${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}
i=0
for fish in 20 12 24 16 8 20 14 22 10 18 24 16; do
  seed=$((101 + i)); i=$((i + 1))
  S=$P/data/seq/set1-$(printf %04d $seed)
  [ -f "$S/label_check.json" ] && continue
  mkdir -p "$S"
  echo "$(date +%H:%M) start $S fish=$fish"
  if [ ! -f "$S/scene.blend" ]; then
    "$B" -b -P $P/generate.py -- --out "$S" --seed $seed --frames 150 --fish $fish --backdrop matched \
      --params '{"fps": 29.97}' \
      2>&1 | grep -E 'SYNTH (gen|warn)|rror|Traceback|  File '
  fi
  [ -f "$S/scene.blend" ] || { echo "generation failed $S"; continue; }
  SYNTH_JOBS=3 $P/batch/remote.sh "$S" --samples 256 2>&1 | grep -E 'fetched|rror|Traceback|  File ' | grep -v HIPEW
  [ "$(ls "$S/render" 2>/dev/null | wc -l)" -ge 150 ] || { echo "render incomplete $S"; continue; }
  $PY $P/post.py "$S" --params '{"bloom":0.7,"bloom_threshold":0.40}' | tail -1
  $PY $P/labels.py export "$S" | tail -1
  $PY $P/labels.py check "$S" > /dev/null
  $PY $P/labels.py overlay "$S" > /dev/null
  rm -f "$S/scene.blend1"
  echo "$(date +%H:%M) done $S"
done
echo "set1 finished $(date)"
