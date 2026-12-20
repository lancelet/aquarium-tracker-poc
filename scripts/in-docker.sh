#!/usr/bin/env bash
# Run a command in the project's GPU container, building the image if needed.
#
# Usage:  scripts/in-docker.sh <command> [args...]
#   e.g.  scripts/in-docker.sh python -m aqt.detect_trial --help
#
# Inside the container:
#   /work      this checkout, read-only
#   /data      $AQUARIUM_DATA_DIR (default ./data), read-write
#   /cache/hf  model downloads, kept in $AQUARIUM_DATA_DIR/cache/hf
#
# Set AQT_PUBLISH_PORT to make a port of the container reachable on this
# machine's loopback address only (for aqt.worker; use an SSH tunnel to it).
#
# Must be run from a clean git checkout (see require_known_commit); the commit
# is passed in as $GIT_COMMIT so outputs can record it.

set -euo pipefail

# shellcheck source=scripts/lib/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"
load_env

require_tools git docker
require_known_commit

if (($# == 0)); then
  echo "usage: $0 <command> [args...]" >&2
  exit 2
fi

data_dir="${AQUARIUM_DATA_DIR:-$repo_root/data}"
mkdir -p "$data_dir/cache/hf"

# An unfilled placeholder would be sent as a bad token and break even public
# downloads, so only pass on something that looks like a real token.
hf_token="${HF_TOKEN:-}"
if [[ -n "$hf_token" && "$hf_token" != hf_* ]]; then
  echo "warning: HF_TOKEN does not start with hf_; ignoring it" >&2
  hf_token=""
fi

# The image is named after the git tree of docker/, so it is rebuilt exactly
# when the Dockerfile or the pinned requirements change.
image="aquarium-tracker-poc:$(git -C "$repo_root" rev-parse --short=12 HEAD:docker)"
if ! docker image inspect "$image" >/dev/null 2>&1; then
  echo "building $image" >&2
  docker build --tag "$image" "$repo_root/docker" >&2
fi

publish=()
if [[ -n "${AQT_PUBLISH_PORT:-}" ]]; then
  publish=(--publish "127.0.0.1:${AQT_PUBLISH_PORT}:${AQT_PUBLISH_PORT}")
fi

# --init reaps child processes so a stopped container exits cleanly.
exec docker run --rm --init \
  "${publish[@]}" \
  --device nvidia.com/gpu=all \
  --shm-size 16g \
  --user "$(id -u):$(id -g)" \
  --env GIT_COMMIT="$git_commit" \
  --env HF_TOKEN="$hf_token" \
  --env PYTHONPATH=/work \
  --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  --volume "$repo_root":/work:ro \
  --volume "$data_dir":/data \
  --volume "$data_dir/cache/hf":/cache/hf \
  "$image" "$@"
