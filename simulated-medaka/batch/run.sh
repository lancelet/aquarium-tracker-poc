#!/bin/sh
# One command: make a labelled synthetic sequence.
#
#   batch/run.sh NAME [generator options] [-- render options]
#   e.g. batch/run.sh tub-0007 --seed 7 --frames 300 -- --samples 32
#        SYNTH_BATCH="8 9 10 11" batch/run.sh tub --frames 300      # tub-0008 ... one after another, seed = number
#
# Steps: generate.py (here) -> batch/remote.sh (render on hercules; SYNTH_LOCAL=1 renders
# here instead) -> post.py -> labels.py export, check, overlay.
# Result: data/seq/NAME/ with frames/00000.jpg ..., labels.json, mot/gt.txt, overlay.mp4,
# preview.mp4, label_check.json. Environment: SYNTH_JOBS (parallel renderers on the server, default 3),
# BLENDER (default the macOS app), SYNTH_PYTHON (a python with numpy, scipy and opencv; default python3).
set -e
P=$(cd "$(dirname "$0")/.." && pwd)
DATA=${SIMULATED_MEDAKA_DATA:-$P/data}
BLENDER=${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}
PY=${SYNTH_PYTHON:-python3}
NAME=$1; shift
GEN=""; REN=""; side=gen
for a in "$@"; do
  if [ "$a" = "--" ]; then side=ren; continue; fi
  if [ $side = gen ]; then GEN="$GEN '$a'"; else REN="$REN $a"; fi
done
one() {
  SEQ=$DATA/seq/$1; shift
  mkdir -p "$SEQ"
  if [ ! -f "$SEQ/scene.blend" ]; then
    eval "\"$BLENDER\" -b -P \"$P/generate.py\" -- --out \"$SEQ\" $* $GEN" 2>&1 | grep -E 'SYNTH (gen|warn)|rror|Traceback|  File ' || true
  fi
  [ -f "$SEQ/scene.blend" ] || { echo "generation failed for $SEQ" >&2; exit 1; }
  if [ "${SYNTH_LOCAL:-0}" = 1 ]; then
    "$BLENDER" -b "$SEQ/scene.blend" -P "$P/render.py" -- $REN 2>&1 | grep -E 'SYNTH|rror|Traceback'
  else
    SYNTH_JOBS=${SYNTH_JOBS:-3} "$P/batch/remote.sh" "$SEQ" $REN | grep -E 'fetched|rror|Traceback|  File ' || true
  fi
  "$PY" "$P/post.py" "$SEQ"
  "$PY" "$P/labels.py" export "$SEQ"
  "$PY" "$P/labels.py" check "$SEQ" > /dev/null
  "$PY" "$P/labels.py" overlay "$SEQ" > /dev/null
  echo "done: $SEQ"
}
if [ -n "$SYNTH_BATCH" ]; then
  for n in $SYNTH_BATCH; do one "$(printf '%s-%04d' "$NAME" "$n")" --seed "$n"; done
else
  one "$NAME"
fi
