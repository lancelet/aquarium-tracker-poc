#!/usr/bin/env bash
# Cut the clips listed in footage/clips.tsv out of fetched footage, as JPEG
# frames ready for the labelling tool.
#
# Usage:  nix develop -c scripts/cut-clips.sh [clips.tsv]
#
# Output: $AQUARIUM_DATA_DIR/clips/<name>/00000.jpg ... and clip.json
# (default data dir: ./data). Frames keep the source resolution.
#
# Must be run from a clean git checkout; the commit is recorded in clip.json.
# ALLOW_DIRTY=1 bypasses that for throwaway local runs.
#
# Re-running is safe: a clip that already has a clip.json is skipped. Delete
# the clip's folder to cut it again.

set -euo pipefail

# shellcheck source=scripts/lib/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"
load_env

clips="${1:-$repo_root/footage/clips.tsv}"
data_dir="${AQUARIUM_DATA_DIR:-$repo_root/data}"

require_tools git ffmpeg jq
require_known_commit

if [[ ! -r "$clips" ]]; then
  echo "error: cannot read clips file: $clips" >&2
  exit 1
fi

cut_clip() {
  local name="$1" source="$2" start="$3" seconds="$4" split="$5"
  local video="$data_dir/raw/$source.mkv" sidecar="$data_dir/raw/$source.json"
  local out="$data_dir/clips/$name"

  if [[ -f "$out/clip.json" ]]; then
    echo "ok       $name (present)"
    return 0
  fi
  if [[ ! -f "$video" || ! -f "$sidecar" ]]; then
    echo "error: $name: $source has not been fetched (run scripts/fetch-footage.sh)" >&2
    return 1
  fi
  if [[ -e "$out" ]]; then
    echo "error: $out exists without a clip.json (an interrupted cut?); delete it and re-run" >&2
    return 1
  fi

  echo "cutting  $name  $source  $start +${seconds}s  [$split]"
  local tmp="$out.partial"
  rm -rf "$tmp"
  mkdir -p "$tmp"
  # -ss before -i seeks to the key frame before start and decodes forward, so
  # the first frame written is the first one at or after start.
  ffmpeg -v error -ss "$start" -i "$video" -t "$seconds" -map 0:v:0 \
    -q:v 2 -start_number 0 "$tmp/%05d.jpg"

  local frames
  frames="$(find "$tmp" -name '*.jpg' | wc -l | tr -d ' ')"
  jq -n \
    --arg name "$name" --arg source "$source" --arg start "$start" \
    --argjson seconds "$seconds" --arg split "$split" --argjson frames "$frames" \
    --arg git_commit "$git_commit" \
    --arg ffmpeg_version "$(ffmpeg -version | head -n1)" \
    --slurpfile src "$sidecar" \
    '{
      name: $name, split: $split,
      source: {
        name: $source, start: $start, seconds: $seconds,
        stream_sha256: $src[0].file.stream_sha256, url: $src[0].source.url
      },
      frames: $frames,
      width: $src[0].file.width, height: $src[0].file.height,
      frame_rate: $src[0].file.frame_rate,
      cut: {git_commit: $git_commit, ffmpeg_version: $ffmpeg_version, jpeg_quality: 2}
    }' >"$tmp/clip.json"
  mv "$tmp" "$out"
  echo "done     $name  $frames frames"
}

mkdir -p "$data_dir/clips"
failures=0
while IFS=$'\t' read -r name source start seconds split || [[ -n "$name" ]]; do
  [[ -z "$name" || "$name" == \#* ]] && continue
  if [[ -z "$source" || -z "$start" || -z "$seconds" || -z "$split" ]]; then
    echo "error: malformed row for '$name' in $clips (need name, source, start, seconds, split)" >&2
    failures=$((failures + 1))
    continue
  fi
  if [[ "$split" != train && "$split" != val && "$split" != test ]]; then
    echo "error: row for '$name' in $clips: split must be train, val or test" >&2
    failures=$((failures + 1))
    continue
  fi
  cut_clip "$name" "$source" "$start" "$seconds" "$split" </dev/null || failures=$((failures + 1))
done <"$clips"

if ((failures)); then
  echo "$failures clip(s) failed" >&2
  exit 1
fi
