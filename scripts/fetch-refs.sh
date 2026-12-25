#!/usr/bin/env bash
# Fetch the reference papers and photographs the medaka model is built from.
#
# Usage:  nix develop -c scripts/fetch-refs.sh [papers|photos|all]
#
# The repository holds only the lists (refs/papers.tsv, refs/photos.tsv); the
# files themselves are a local cache, outside git:
#   $AQUARIUM_DATA_DIR/papers/               (default data dir: ./data)
#   $AQUARIUM_DATA_DIR/refs/medaka-photos/
#
# Each list is tab-separated with a header row naming at least the columns
# `file`, `url` and `sha256`. A url of "-" marks a file that has to be fetched
# by hand (paywalled, or the site refuses scripts); the script says which.
# A sha256 of "-" means no checksum is known.
#
# Re-running is safe: a file already present with the listed checksum is
# skipped. A download whose checksum differs is kept and reported, since some
# publishers stamp each copy; look at it before relying on it.

set -euo pipefail

# shellcheck source=scripts/lib/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"
load_env

what="${1:-all}"
data_dir="${AQUARIUM_DATA_DIR:-$repo_root/data}"
agent="Mozilla/5.0 (compatible; reference-fetch)"

# Keep in sync with the devShell packages in flake.nix.
require_tools curl sha256sum awk

sha256_of() { sha256sum "$1" | cut -d' ' -f1; }

# column_of <header line> <name> : 1-based index of the named column, or 0.
column_of() {
  awk -F'\t' -v name="$2" '{ for (i = 1; i <= NF; i++) if ($i == name) { print i; exit } } END { }' <<<"$1" | grep . || echo 0
}

# fetch_list <list.tsv> <output dir>
fetch_list() {
  local list="$1" out_dir="$2" header file_col url_col sha_col
  local fetched=0 present=0 by_hand=0 failed=0 differing=0
  if [[ ! -r "$list" ]]; then
    echo "error: cannot read list: $list" >&2
    exit 1
  fi
  header="$(head -n 1 "$list")"
  file_col="$(column_of "$header" file)"
  url_col="$(column_of "$header" url)"
  sha_col="$(column_of "$header" sha256)"
  if ((file_col == 0 || url_col == 0 || sha_col == 0)); then
    echo "error: $list needs columns named file, url and sha256" >&2
    exit 1
  fi
  mkdir -p "$out_dir"

  local line file url want target tmp got
  while IFS= read -r line || [[ -n "$line" ]]; do
    [[ -n "$line" ]] || continue
    file="$(cut -f"$file_col" <<<"$line")"
    url="$(cut -f"$url_col" <<<"$line")"
    want="$(cut -f"$sha_col" <<<"$line")"
    target="$out_dir/$file"

    if [[ -f "$target" ]] && { [[ "$want" == "-" ]] || [[ "$(sha256_of "$target")" == "$want" ]]; }; then
      present=$((present + 1))
      continue
    fi
    if [[ "$url" == "-" ]]; then
      if [[ -f "$target" ]]; then
        present=$((present + 1))
      else
        echo "by hand: $file (save it as $target)"
        by_hand=$((by_hand + 1))
      fi
      continue
    fi

    tmp="$target.part"
    if ! curl --fail --silent --show-error --location --retry 2 --user-agent "$agent" \
      --output "$tmp" "$url"; then
      echo "failed:  $file ($url)" >&2
      rm -f "$tmp"
      failed=$((failed + 1))
      continue
    fi
    mv "$tmp" "$target"
    fetched=$((fetched + 1))
    got="$(sha256_of "$target")"
    if [[ "$want" != "-" && "$got" != "$want" ]]; then
      echo "differs: $file (listed $want, got $got)" >&2
      differing=$((differing + 1))
    fi
  done < <(tail -n +2 "$list")

  echo "$(basename "$list"): $present already present, $fetched fetched," \
    "$differing with a different checksum, $failed failed, $by_hand to fetch by hand"
  ((failed == 0))
}

status=0
case "$what" in
  papers) fetch_list "$repo_root/refs/papers.tsv" "$data_dir/papers" || status=1 ;;
  photos) fetch_list "$repo_root/refs/photos.tsv" "$data_dir/refs/medaka-photos" || status=1 ;;
  all)
    fetch_list "$repo_root/refs/papers.tsv" "$data_dir/papers" || status=1
    fetch_list "$repo_root/refs/photos.tsv" "$data_dir/refs/medaka-photos" || status=1
    ;;
  *)
    echo "usage: $0 [papers|photos|all]" >&2
    exit 2
    ;;
esac
exit "$status"
