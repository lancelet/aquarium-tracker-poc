#!/usr/bin/env bash
# Run a command in the fishnet container on hercules, from a clean checkout at a known commit.
#
# Usage:  fishnet-pytorch/run.sh [-d NAME] <command> [args...]
#   e.g.  fishnet-pytorch/run.sh python -m fishnet.pack --all /seq /data/fishnet/packed
#         fishnet-pytorch/run.sh -d train-a python -m fishnet.train --out /data/fishnet/runs/a
#
# -d NAME runs detached as container NAME, writing to <data>/fishnet/logs/NAME.log, and returns at once.
#
# Inside the container:
#   /work   this checkout, read-only (the working directory is /work/fishnet-pytorch)
#   /data   $AQUARIUM_DATA_DIR (default /data/aquarium-tracker-poc); everything this code writes goes to /data/fishnet
#   /seq    $FISHNET_SEQ_DIR (default /data/render-server/simulated-medaka/data/seq), read-only: the labelled sequences
# $GIT_COMMIT is set to the commit, which every output records.

set -euo pipefail

# shellcheck source=../scripts/lib/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/lib/common.sh"
load_env

require_tools git docker
require_known_commit

name=""
if [[ "${1:-}" == "-d" ]]; then
  name="$2"
  shift 2
fi
if (($# == 0)); then
  echo "usage: $0 [-d NAME] <command> [args...]" >&2
  exit 2
fi

data_dir="${AQUARIUM_DATA_DIR:-/data/aquarium-tracker-poc}"
seq_dir="${FISHNET_SEQ_DIR:-/data/render-server/simulated-medaka/data/seq}"
mkdir -p "$data_dir/fishnet/logs"

# Named after the git tree of docker/, so it is rebuilt exactly when that changes.
image="fishnet-pytorch:$(git -C "$repo_root" rev-parse --short=12 HEAD:fishnet-pytorch/docker)"
if ! docker image inspect "$image" >/dev/null 2>&1; then
  echo "building $image" >&2
  docker build --tag "$image" "$repo_root/fishnet-pytorch/docker" >&2
fi

args=(--rm --init
  --device nvidia.com/gpu=all
  --shm-size 32g
  --user "$(id -u):$(id -g)"
  --env GIT_COMMIT="$git_commit"
  --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  --volume "$repo_root":/work:ro
  --volume "$data_dir":/data
  --volume "$seq_dir":/seq:ro)

if [[ -n "$name" ]]; then
  docker run -d --name "$name" "${args[@]}" "$image" \
    sh -c 'exec "$@" > "/data/fishnet/logs/$0.log" 2>&1' "$name" "$@"
else
  exec docker run "${args[@]}" "$image" "$@"
fi
