#!/bin/sh
# Copy this folder's code and assets to the render server, with a note of which version it is.
#
#   batch/push.sh            # -> hercules:/data/render-server/simulated-medaka/ (SYNTH_HOST, SYNTH_REMOTE to change)
#
# Everything but data/ goes: the scripts and assets/ are all the server needs to make sequences. VERSION is written
# beside them (git commit, "-dirty+files-<hash>" if anything here differs from the commit); labels.py records it in
# each label file. Repeats until the copy is complete: the link to the server drops now and then.
set -e
P=$(cd "$(dirname "$0")/.." && pwd)
HOST=${SYNTH_HOST:-hercules}
R=${SYNTH_REMOTE:-/data/render-server/simulated-medaka}
O="-o ConnectTimeout=15 -o BatchMode=yes -o ServerAliveInterval=10 -o ServerAliveCountMax=3"
cd "$P"
V=$(git rev-parse --short=12 HEAD 2>/dev/null || echo nogit)
if [ -n "$(git status --porcelain -- . 2>/dev/null)" ]; then
  V="$V-dirty+files-$(find . -type f \( -name '*.py' -o -name '*.sh' \) -not -path './data/*' | sort | xargs cat | shasum -a 256 | cut -c1-12)"
fi
echo "$V" > VERSION
n=0
until ssh $O "$HOST" "mkdir -p $R/data/seq" && rsync -a --partial --timeout=60 -e "ssh $O" \
    --exclude /data --exclude __pycache__ --exclude '*.blend1' ./ "$HOST:$R/"; do
  n=$((n + 1)); [ $n -ge 60 ] && { echo "gave up copying to $HOST" >&2; exit 1; }
  sleep 8
done
echo "pushed $V to $HOST:$R"
