#!/usr/bin/env bash
# Verify shared-source parity across the five shared container modules.
#
# Supports both symlink mode (containers/*/sources/utils/*.py -> shared/)
# and materialized copy mode (Docker-friendly byte-identical files).
#
# Checks:
#   1. every .py symlink under containers/*/sources/utils resolves into
#      shared/sources/utils (no broken or stray symlinks)
#   2. every canonical file in shared/sources/utils exists in all five shared
#      modules (actor, master, remoteLogger, taskExecutor, user) and is
#      byte-identical (cmp -s) to the canonical copy
#
# Exit 0 = healthy. Run in CI or before a build.
set -euo pipefail
cd "$(dirname "$0")/.."

SHARED_MODULES=(actor master remoteLogger taskExecutor user)

failed=0
link_count=0
materialized_count=0
shared_files=0

# 1: any symlinks under containers/*/sources/utils must resolve into shared/
while IFS= read -r link; do
  if [ ! -e "$link" ]; then
    echo "BROKEN symlink: $link"
    failed=1
    continue
  fi
  target=$(readlink -f "$link")
  case "$target" in
    *"/shared/sources/utils/"*) link_count=$((link_count + 1)) ;;
    *)
      echo "NOT-SHARED symlink: $link -> $target"
      failed=1
      ;;
  esac
done < <(find containers -path '*/sources/utils/*.py' -type l)

# 2: every canonical file in shared/sources/utils matches all 5 container copies
while IFS= read -r canon; do
  shared_files=$((shared_files + 1))
  rel="${canon#shared/sources/utils/}"
  canon_abs=$(readlink -f "$canon")
  for mod in "${SHARED_MODULES[@]}"; do
    copy="containers/${mod}/sources/utils/${rel}"
    if [ ! -e "$copy" ]; then
      echo "MISSING shared copy: $copy"
      failed=1
      continue
    fi
    if [ -L "$copy" ]; then
      if [ "$(readlink -f "$copy")" != "$canon_abs" ]; then
        echo "WRONG SYMLINK TARGET: $copy -> $(readlink -f "$copy") (expected $canon_abs)"
        failed=1
      fi
    else
      if ! cmp -s "$canon" "$copy"; then
        echo "DRIFTED copy: $copy differs from $canon"
        failed=1
      else
        materialized_count=$((materialized_count + 1))
      fi
    fi
  done
done < <(find shared/sources/utils -name '*.py' | sort)

echo "checked: $shared_files canonical files ($link_count symlinks, $materialized_count byte-identical materialized copies)"
if [ "$failed" -ne 0 ]; then
  echo "DRIFT DETECTED"
  exit 1
fi
echo "OK: shared utils parity intact"
