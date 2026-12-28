#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

build() {
  (cd "$1" && docker compose build)
}

build remoteLogger
build master
build user
build actor
(cd taskExecutor/dockerFiles && ./rebuild.sh)
