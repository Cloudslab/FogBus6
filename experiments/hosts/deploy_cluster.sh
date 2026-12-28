#!/usr/bin/env bash
# Deploy a FogBus6 checkout across a multi-host continuum inventory.
#
# Inventory columns (tab separated; comments and blank lines are ignored):
#   role    name    address    cgroup_quota    vcpus    tier
# where address is an ssh alias or an IP reachable from the controller.
#
# The helper generates an ephemeral self-signed TLS key pair with openssl under
# experiments/hosts/certs/ when one is not already present, copies the checkout
# (excluding VCS state, virtualenvs and generated output) to every host, and
# installs the certificate on the master host.
#
# Usage:
#   experiments/hosts/deploy_cluster.sh \
#       --hosts-file experiments/hosts/hosts.example.tsv
#
# Options:
#   --hosts-file PATH   fleet inventory (default experiments/hosts/hosts.example.tsv)
#   --user USER         ssh user (default $FB6_REMOTE_USER or current user)
#   --key PATH          ssh private key (default $FB6_SSH_KEY or ssh default)
#   --remote-root DIR   checkout path on each host (default ~/fogbus6)
#   --skip-sync         do not copy the repository tree
#   --skip-certs        do not generate or install TLS certificates
#   -h, --help          show this help
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FOGBUS6_ROOT="${FOGBUS6_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
REMOTE_ROOT="${REMOTE_ROOT:-~/fogbus6}"
HOSTS_FILE="${HOSTS_FILE:-$SCRIPT_DIR/hosts.example.tsv}"
SSH_USER="${FB6_REMOTE_USER:-${USER:-ubuntu}}"
SSH_KEY="${FB6_SSH_KEY:-}"
SKIP_SYNC=0
SKIP_CERTS=0

usage() {
    sed -n '2,26p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --hosts-file) HOSTS_FILE="$2"; shift 2 ;;
        --user) SSH_USER="$2"; shift 2 ;;
        --key) SSH_KEY="$2"; shift 2 ;;
        --remote-root) REMOTE_ROOT="$2"; shift 2 ;;
        --skip-sync) SKIP_SYNC=1; shift ;;
        --skip-certs) SKIP_CERTS=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

[[ -r "$HOSTS_FILE" ]] || { echo "inventory not readable: $HOSTS_FILE" >&2; exit 1; }
[[ -d "$FOGBUS6_ROOT/containers" ]] || {
    echo "FOGBUS6_ROOT does not look like a FogBus6 checkout: $FOGBUS6_ROOT" >&2
    exit 1
}
command -v ssh >/dev/null || { echo "ssh is required" >&2; exit 1; }
command -v tar >/dev/null || { echo "tar is required" >&2; exit 1; }

ssh_opts=(-o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=accept-new)
scp_opts=("${ssh_opts[@]}")
if [[ -n "$SSH_KEY" ]]; then
    ssh_opts+=(-i "$SSH_KEY")
    scp_opts+=(-i "$SSH_KEY")
fi

CERT_DIR="$SCRIPT_DIR/certs"
if [[ "$SKIP_CERTS" -eq 0 ]]; then
    mkdir -p "$CERT_DIR"
    chmod 700 "$CERT_DIR"
    if [[ ! -s "$CERT_DIR/server.key" || ! -s "$CERT_DIR/server.crt" ]]; then
        command -v openssl >/dev/null || {
            echo "openssl is required to generate TLS certificates" >&2
            exit 1
        }
        echo "[certs] generating ephemeral TLS keypair in $CERT_DIR"
        openssl req -x509 -newkey rsa:2048 -nodes -days 365 \
            -keyout "$CERT_DIR/server.key" -out "$CERT_DIR/server.crt" \
            -subj "/CN=fogbus6" >/dev/null 2>&1
        chmod 600 "$CERT_DIR/server.key"
        chmod 644 "$CERT_DIR/server.crt"
    else
        echo "[certs] reusing $CERT_DIR/server.crt"
    fi
    if [[ ! -s "$CERT_DIR/dispatch_token.secret" ]]; then
        command -v openssl >/dev/null || {
            echo "openssl is required to generate dispatch token secret" >&2
            exit 1
        }
        echo "[certs] generating per-deployment HMAC secret in $CERT_DIR/dispatch_token.secret"
        openssl rand -hex 32 > "$CERT_DIR/dispatch_token.secret"
        chmod 600 "$CERT_DIR/dispatch_token.secret"
    fi
fi

hosts=()
while IFS=$'\t' read -r role name address quota cores tier _rest; do
    [[ -z "${role:-}" || "$role" == \#* ]] && continue
    [[ -z "${address:-}" ]] && continue
    hosts+=("$role|$name|$address|$tier")
done < "$HOSTS_FILE"
[[ ${#hosts[@]} -gt 0 ]] || { echo "no hosts found in $HOSTS_FILE" >&2; exit 1; }

for entry in "${hosts[@]}"; do
    IFS='|' read -r role name address tier <<< "$entry"
    target="$SSH_USER@$address"
    echo "[deploy] $role/$name ($tier) -> $target:$REMOTE_ROOT"
    REMOTE_ABS="$(ssh "${ssh_opts[@]}" "$target" bash -s -- "$REMOTE_ROOT" <<'EOF_REMOTE'
set -euo pipefail
root="$1"
case "$root" in
    "~") root="$HOME" ;;
    "~/"*) root="$HOME/${root#~/}" ;;
esac
mkdir -p -- "$root"
cd -- "$root" && pwd
EOF_REMOTE
)"
    if [[ "$SKIP_SYNC" -eq 0 ]]; then
        tar -C "$FOGBUS6_ROOT" \
            --exclude=.git --exclude=.venv --exclude=__pycache__ \
            --exclude=output --exclude=experiments/output \
            --exclude=experiments/hosts/certs \
            --exclude='experiments/hosts/*.local.tsv' \
            -czf - . | ssh "${ssh_opts[@]}" "$target" \
            bash -c 'tar -xzf - -C "$1"' _ "$REMOTE_ABS"
    fi
    if [[ "$SKIP_CERTS" -eq 0 ]]; then
        ssh "${ssh_opts[@]}" "$target" \
            bash -c 'mkdir -p -- "$1/experiments/hosts/certs"' _ "$REMOTE_ABS"
        scp "${scp_opts[@]}" \
            "$CERT_DIR/dispatch_token.secret" \
            "$target:$REMOTE_ABS/experiments/hosts/certs/" >/dev/null
        ssh "${ssh_opts[@]}" "$target" \
            bash -c 'chmod 600 -- "$1/experiments/hosts/certs/dispatch_token.secret"' _ "$REMOTE_ABS"
        if [[ "$role" == "master" ]]; then
            ssh "${ssh_opts[@]}" "$target" \
                bash -c 'mkdir -p -- "$1/containers/master/sources"' _ "$REMOTE_ABS"
            scp "${scp_opts[@]}" \
                "$CERT_DIR/server.crt" "$CERT_DIR/server.key" \
                "$target:$REMOTE_ABS/experiments/hosts/certs/" >/dev/null
            scp "${scp_opts[@]}" \
                "$CERT_DIR/server.crt" "$CERT_DIR/server.key" \
                "$target:$REMOTE_ABS/containers/master/sources/" >/dev/null
            ssh "${ssh_opts[@]}" "$target" \
                bash -c 'chmod 600 -- "$1/experiments/hosts/certs/server.key" "$1/containers/master/sources/server.key"' _ "$REMOTE_ABS"
        fi
    fi
done

echo "[deploy] complete: ${#hosts[@]} host(s)"
