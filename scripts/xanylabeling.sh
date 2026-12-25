#!/usr/bin/env bash
# Install and run X-AnyLabeling, the labelling tool, with SAM 2 video tracking.
#
# Usage:  scripts/xanylabeling.sh setup     install or update to the pinned versions
#         scripts/xanylabeling.sh [args]    start the app (args go to the app)
#
# Everything is kept in $AQUARIUM_DATA_DIR/tools (default ./data/tools):
#   X-AnyLabeling/        the app, at the tag pinned below
#   segment-anything-2/   the SAM 2 fork the app's video tracking needs
#   venv/                 a Python environment made by uv
#   models/               model settings to load with "Load Custom Model"
# Model weights are downloaded by the app on first use into
# ~/xanylabeling_data/models.
#
# Needs git and uv on PATH. On an Apple Silicon Mac the models run on the
# Mac's GPU ("mps"); on a machine with an NVIDIA GPU set XANY_DEVICE=cuda
# before running setup.

set -euo pipefail

# shellcheck source=scripts/lib/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"
load_env

# Pinned versions. X-AnyLabeling: release tag. SAM 2 fork: it has no tags.
xany_repo="https://github.com/CVHub520/X-AnyLabeling"
xany_ref="v4.3.5"
sam2_repo="https://github.com/CVHub520/segment-anything-2"
sam2_ref="9238368a6db458f2e693bd10919f9827a09240cf"
python_version="3.12"

tools_dir="${AQUARIUM_DATA_DIR:-$repo_root/data}/tools"
venv="$tools_dir/venv"
device="${XANY_DEVICE:-mps}"

# checkout_at <repo url> <ref> <dir>: clone if missing, then check out ref.
checkout_at() {
  local url="$1" ref="$2" dir="$3"
  if [[ ! -d "$dir/.git" ]]; then
    git clone --quiet "$url" "$dir"
  fi
  if ! git -C "$dir" checkout --quiet --detach "$ref" 2>/dev/null; then
    git -C "$dir" fetch --quiet --tags origin
    git -C "$dir" checkout --quiet --detach "$ref"
  fi
  echo "$(basename "$dir") at $(git -C "$dir" rev-parse --short HEAD)"
}

setup() {
  require_tools git uv
  mkdir -p "$tools_dir/models"
  checkout_at "$xany_repo" "$xany_ref" "$tools_dir/X-AnyLabeling"
  checkout_at "$sam2_repo" "$sam2_ref" "$tools_dir/segment-anything-2"

  # Our fixes to the fork (see the patch file's header). Skip if already applied.
  local patch="$repo_root/scripts/patches/segment-anything-2.patch"
  if ! git -C "$tools_dir/segment-anything-2" apply --reverse --check "$patch" 2>/dev/null; then
    git -C "$tools_dir/segment-anything-2" apply "$patch"
  fi

  uv venv --quiet --allow-existing --python "$python_version" "$venv"
  # SAM 2's optional CUDA extension is only for mask clean-up on NVIDIA GPUs.
  SAM2_BUILD_CUDA=0 uv pip install --quiet --python "$venv/bin/python" \
    torch torchvision \
    --editable "$tools_dir/segment-anything-2" \
    --editable "$tools_dir/X-AnyLabeling[cpu]"

  # One settings file per SAM 2 size, for this machine's device. The app's
  # own copies are fixed to "cuda".
  local size cfg weights
  for size in tiny small base_plus large; do
    case "$size" in
      tiny) cfg=sam2_hiera_t.yaml ;;
      small) cfg=sam2_hiera_s.yaml ;;
      base_plus) cfg=sam2_hiera_b+.yaml ;;
      large) cfg=sam2_hiera_l.yaml ;;
    esac
    weights="https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_$size.pt"
    cat >"$tools_dir/models/sam2-video-$size-$device.yaml" <<EOF
type: segment_anything_2_video
name: sam2_hiera_${size}_video_$device-r20240901
provider: Meta
display_name: SAM 2 Video ($size, $device)
model_cfg: $cfg
device_type: $device
model_path: $weights
EOF
  done

  "$venv/bin/python" - <<'EOF'
import torch, sam2, anylabeling
from anylabeling.app_info import __version__
print(f"X-AnyLabeling {__version__}, torch {torch.__version__}, "
      f"mps {torch.backends.mps.is_available()}, cuda {torch.cuda.is_available()}")
EOF
  echo "model settings in $tools_dir/models"
  echo "start the app with: scripts/xanylabeling.sh"
}

if [[ "${1:-}" == "setup" ]]; then
  setup
  exit 0
fi

if [[ ! -x "$venv/bin/python" ]]; then
  echo "error: not installed yet; run: $0 setup" >&2
  exit 1
fi
cd "$tools_dir/X-AnyLabeling"
exec "$venv/bin/python" anylabeling/app.py "$@"
