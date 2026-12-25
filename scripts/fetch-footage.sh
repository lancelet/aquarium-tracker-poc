#!/usr/bin/env bash
# Fetch the clips listed in footage/sources.tsv.
#
# Usage:  nix develop -c scripts/fetch-footage.sh [sources.tsv]
#
# Output: $AQUARIUM_DATA_DIR/raw/<name>.mkv and <name>.json (default data dir: ./data)
# Settings come from the environment, then from .env (see .env.example).
#
# Must be run from a clean git checkout; the commit is recorded in each sidecar.
# ALLOW_DIRTY=1 bypasses that for throwaway local runs.
#
# A row whose start and end are both "-" fetches the whole video.
#
# Re-running is safe: clips that are already present are checksum-verified and
# skipped. Video-only streams are fetched (no audio), preferring standard
# dynamic range VP9 at up to 2160p (HDR versions need tone mapping before
# they look right as ordinary images). Override with FOOTAGE_FORMAT_SORT if
# needed.

set -euo pipefail

# shellcheck source=scripts/lib/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"
load_env

sources="${1:-$repo_root/footage/sources.tsv}"
data_dir="${AQUARIUM_DATA_DIR:-$repo_root/data}"
raw_dir="$data_dir/raw"
format_sort="${FOOTAGE_FORMAT_SORT:-res:2160,fps,hdr:sdr,vcodec:vp9}"

# Keep in sync with the devShell packages in flake.nix.
require_tools git yt-dlp ffmpeg ffprobe deno jq sha256sum
require_known_commit

if [[ ! -r "$sources" ]]; then
  echo "error: cannot read sources file: $sources" >&2
  exit 1
fi

mkdir -p "$raw_dir"

sha256_of() { sha256sum "$1" | cut -d' ' -f1; }

# Hash of the video packets only. The container carries a random ID and so
# differs between fetches; this hash is what identifies the content.
stream_sha256_of() {
  ffmpeg -v error -i "$1" -map 0:v:0 -c copy -f hash -hash sha256 - | cut -d= -f2
}

fetch_clip() {
  local name="$1" url="$2" start="$3" end="$4"
  local video="$raw_dir/$name.mkv" sidecar="$raw_dir/$name.json"
  local expected="" expected_stream=""

  if [[ -f "$sidecar" ]]; then
    expected="$(jq -er '.file.sha256' "$sidecar")"
    expected_stream="$(jq -er '.file.stream_sha256' "$sidecar")"
  fi

  if [[ -f "$video" && -n "$expected" ]]; then
    if [[ "$(sha256_of "$video")" == "$expected" ]]; then
      echo "ok       $name (present, checksum matches)"
      return 0
    fi
    echo "error: $video does not match the checksum in $sidecar" >&2
    echo "Delete both files to fetch it again." >&2
    return 1
  fi

  # "-" for both start and end means the whole video.
  local section=() span="whole video"
  if [[ "$start" != "-" ]]; then
    section=(--download-sections "*$start-$end")
    span="$start-$end"
  fi

  echo "fetching $name  $url  $span"
  local tmp
  tmp="$(mktemp -d "$raw_dir/.fetch-$name.XXXXXX")"
  # shellcheck disable=SC2064
  trap "rm -rf '$tmp'" RETURN

  yt-dlp \
    --no-playlist \
    --format 'bv*' \
    --format-sort "$format_sort" \
    "${section[@]}" \
    --remux-video mkv \
    --write-info-json \
    --no-progress \
    --output "$tmp/clip.%(ext)s" \
    "$url"

  if [[ ! -f "$tmp/clip.mkv" || ! -f "$tmp/clip.info.json" ]]; then
    echo "error: yt-dlp did not produce the expected files for $name" >&2
    return 1
  fi

  local sha stream_sha probe
  sha="$(sha256_of "$tmp/clip.mkv")"
  stream_sha="$(stream_sha256_of "$tmp/clip.mkv")"
  probe="$(ffprobe -v error -select_streams v:0 \
    -show_entries stream=codec_name,width,height,r_frame_rate:format=duration,size \
    -of json "$tmp/clip.mkv")"

  jq -n \
    --arg name "$name" --arg url "$url" --arg start "$start" --arg end "$end" \
    --arg sha256 "$sha" --arg stream_sha256 "$stream_sha" \
    --arg fetched_at "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    --arg yt_dlp_version "$(yt-dlp --version)" \
    --arg ffmpeg_version "$(ffmpeg -version | head -n1)" \
    --arg format_sort "$format_sort" --arg git_commit "$git_commit" \
    --argjson probe "$probe" \
    --slurpfile info "$tmp/clip.info.json" \
    '{
      name: $name,
      source: {
        url: $url,
        start: (if $start == "-" then null else $start end),
        end: (if $end == "-" then null else $end end),
        id: $info[0].id, title: $info[0].title, channel: $info[0].channel,
        upload_date: $info[0].upload_date, license: $info[0].license,
        source_duration_s: $info[0].duration
      },
      file: {
        sha256: $sha256,
        stream_sha256: $stream_sha256,
        size_bytes: ($probe.format.size | tonumber),
        duration_s: ($probe.format.duration | tonumber),
        codec: $probe.streams[0].codec_name,
        width: $probe.streams[0].width,
        height: $probe.streams[0].height,
        frame_rate: $probe.streams[0].r_frame_rate,
        format_id: $info[0].format_id
      },
      fetch: {
        fetched_at: $fetched_at, git_commit: $git_commit, format_sort: $format_sort,
        yt_dlp_version: $yt_dlp_version, ffmpeg_version: $ffmpeg_version
      }
    }' >"$tmp/clip.json"

  local verdict="new"
  if [[ -n "$expected_stream" ]]; then
    if [[ "$stream_sha" == "$expected_stream" ]]; then
      verdict="same video data as recorded"
    else
      verdict="DIFFERS from recorded"
      echo "warning: $name has different video data from the one recorded in $sidecar" >&2
      echo "         (the source or the tools changed); keeping the old sidecar as $name.json.previous" >&2
      mv "$sidecar" "$sidecar.previous"
    fi
  fi

  mv "$tmp/clip.mkv" "$video"
  mv "$tmp/clip.json" "$sidecar"
  echo "done     $name  $(jq -r '"\(.file.width)x\(.file.height) \(.file.codec) \(.file.duration_s)s"' "$sidecar")  [$verdict]"
}

failures=0
while IFS=$'\t' read -r name url start end || [[ -n "$name" ]]; do
  [[ -z "$name" || "$name" == \#* ]] && continue
  if [[ -z "$url" || -z "$start" || -z "$end" ]]; then
    echo "error: malformed row for '$name' in $sources (need name, url, start, end)" >&2
    failures=$((failures + 1))
    continue
  fi
  if [[ "$start" == "-" && "$end" != "-" || "$start" != "-" && "$end" == "-" ]]; then
    echo "error: row for '$name' in $sources: start and end must both be times or both be \"-\"" >&2
    failures=$((failures + 1))
    continue
  fi
  fetch_clip "$name" "$url" "$start" "$end" </dev/null || failures=$((failures + 1))
done <"$sources"

if ((failures)); then
  echo "$failures clip(s) failed" >&2
  exit 1
fi
