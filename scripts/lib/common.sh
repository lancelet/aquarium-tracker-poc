# Shared helpers for the project's scripts. Source this; do not execute it.
# shellcheck shell=bash

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# Load KEY=VALUE settings from .env at the repo root. Variables already set in
# the environment win, so a one-off `FOO=bar scripts/...` still works.
load_env() {
  local env_file="$repo_root/.env" line key value
  [[ -f "$env_file" ]] || return 0
  while IFS= read -r line || [[ -n "$line" ]]; do
    [[ "$line" =~ ^[[:space:]]*(export[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || continue
    key="${BASH_REMATCH[2]}" value="${BASH_REMATCH[3]}"
    if [[ "$value" =~ ^\"(.*)\"$ || "$value" =~ ^\'(.*)\'$ ]]; then
      value="${BASH_REMATCH[1]}"
    fi
    [[ -n "${!key+set}" ]] || export "$key=$value"
  done <"$env_file"
}

# require_tools <tool>... : exit with a hint if any tool is not on PATH.
require_tools() {
  local tool missing=()
  for tool in "$@"; do
    command -v "$tool" >/dev/null 2>&1 || missing+=("$tool")
  done
  if ((${#missing[@]})); then
    echo "error: missing required tools: ${missing[*]}" >&2
    echo "Run inside the project's nix shell, e.g.:" >&2
    echo "  nix develop -c $0" >&2
    echo "or allow direnv in this directory (direnv allow)." >&2
    exit 1
  fi
}

# require_known_commit: refuse to run with uncommitted or untracked changes, so
# every output can be traced to a commit. Sets $git_commit for callers to
# record. ALLOW_DIRTY=1 bypasses the check for local development and marks the
# recorded commit with a "-dirty" suffix.
require_known_commit() {
  if ! git_commit="$(git -C "$repo_root" rev-parse --verify HEAD 2>/dev/null)"; then
    echo "error: $repo_root is not a git checkout with at least one commit" >&2
    exit 1
  fi
  if [[ -n "$(git -C "$repo_root" status --porcelain)" ]]; then
    if [[ "${ALLOW_DIRTY:-0}" == 1 ]]; then
      git_commit+="-dirty"
      echo "warning: running with uncommitted changes (ALLOW_DIRTY=1)" >&2
    else
      echo "error: the working tree has uncommitted or untracked changes:" >&2
      git -C "$repo_root" status --short >&2
      echo "Commit them first, or set ALLOW_DIRTY=1 for a throwaway local run." >&2
      exit 1
    fi
  fi
}
