#!/bin/sh
# Render a generated sequence on the render server (hercules) and fetch the results.
#
#   batch/remote.sh SEQ_DIR [render options, e.g. --samples 48 --start 1 --end 150]
#
# SEQ_DIR holds scene.blend and sequence.json (from generate.py). The code is copied to the server (batch/push.sh),
# SEQ_DIR to data/seq/<name>/ there; it is rendered in the blender-render container on the GPU, and SEQ_DIR/render
# and SEQ_DIR/truth are copied back. A frame already rendered is skipped, so the command can be repeated after a stop.
# Render option --canon-only adds the body-coordinate pass (truth/NNNN.canon.npz, for motion labels) to a sequence
# rendered before that pass existed, without rendering anything else again.
# SYNTH_JOBS=n runs n renderers side by side on the one GPU, sharing the frames between them (default 1).
set -e
SEQ=$(cd "$1" && pwd); shift
NAME=$(basename "$SEQ")
P=$(cd "$(dirname "$0")/.." && pwd)
HOST=${SYNTH_HOST:-hercules}
R=${SYNTH_REMOTE:-/data/render-server/simulated-medaka}
RS=$(dirname "$R"); M=/rs/$(basename "$R")              # the server folder that holds Blender, as the container sees it
JOBS=${SYNTH_JOBS:-1}
"$P/batch/push.sh" > /dev/null
rsync -a --exclude render --exclude truth --exclude frames --exclude overlay --exclude flow --exclude '*.mp4' --exclude '*.blend1' "$SEQ/" "$HOST:$R/data/seq/$NAME/"

ssh -o BatchMode=yes "$HOST" "for j in \$(seq 0 $((JOBS - 1))); do
  docker run --rm --user \$(id -u):\$(id -g) --device nvidia.com/gpu=all -v $RS:/rs blender-render:5.3.1 \
    /rs/blender-5.3.1-linux-x64/blender -b $M/data/seq/$NAME/scene.blend -P $M/render.py -- --jobs $JOBS --job \$j $* \
    2>&1 | grep --line-buffered -E 'SYNTH|rror|Traceback|  File ' | sed \"s/^/[\$j] /\" &
done; wait"
mkdir -p "$SEQ/render" "$SEQ/truth"
rsync -a "$HOST:$R/data/seq/$NAME/render/" "$SEQ/render/"
rsync -a --exclude '.tmp*' --exclude '*.tmp.npz' "$HOST:$R/data/seq/$NAME/truth/" "$SEQ/truth/"
echo "fetched $NAME: $(ls "$SEQ/render" | wc -l) pictures, $(ls "$SEQ/truth" | wc -l) truth files"
