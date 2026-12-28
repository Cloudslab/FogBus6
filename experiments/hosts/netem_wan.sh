#!/usr/bin/env bash
# Apply, inspect or clear the 60 ms WAN cloud regime on Cloud-tier actors.
#
# The helper reads the fleet inventory (role, name, address, quota, vcpus,
# tier), selects every actor whose tier is "cloud", and configures a tc netem
# delay on each Cloud actor's egress interface. Because tc shapes egress, a
# 60 ms delay on the Cloud actor adds about 60 ms to a round trip that
# terminates on a Cloud actor, which is the 60 ms WAN RTT regime used by the
# public-trace and scheduler experiments. Clear removes the root qdisc.
#
# Usage:
#   experiments/hosts/netem_wan.sh apply [options]
#   experiments/hosts/netem_wan.sh show [options]
#   experiments/hosts/netem_wan.sh clear [options]
#
# Options:
#   --hosts-file PATH   fleet inventory (default experiments/hosts/hosts.example.tsv)
#   --user USER         ssh user (default $FB6_REMOTE_USER or current user)
#   --key PATH          ssh private key (default $FB6_SSH_KEY or ssh default)
#   --iface IFACE       egress interface (default tailscale0)
#   --delay-ms MS       one-way egress delay (default 60)
#   --jitter-ms MS      normal jitter (default 15 percent of delay)
#   --dry-run           print the remote commands without running them
#   -h, --help          show this help
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOSTS_FILE="${HOSTS_FILE:-$SCRIPT_DIR/hosts.example.tsv}"
SSH_USER="${FB6_REMOTE_USER:-${USER:-ubuntu}}"
SSH_KEY="${FB6_SSH_KEY:-}"
IFACE="${IFACE:-tailscale0}"
DELAY_MS="${DELAY_MS:-60}"
JITTER_MS="${JITTER_MS:-}"
DRY_RUN=0

usage() {
    sed -n '2,24p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

ACTION="${1:-show}"
[[ $# -gt 0 ]] && shift
case "$ACTION" in
    apply|show|clear) ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown action: $ACTION" >&2; usage >&2; exit 2 ;;
esac

while [[ $# -gt 0 ]]; do
    case "$1" in
        --hosts-file) HOSTS_FILE="$2"; shift 2 ;;
        --user) SSH_USER="$2"; shift 2 ;;
        --key) SSH_KEY="$2"; shift 2 ;;
        --iface) IFACE="$2"; shift 2 ;;
        --delay-ms) DELAY_MS="$2"; shift 2 ;;
        --jitter-ms) JITTER_MS="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

[[ -r "$HOSTS_FILE" ]] || { echo "inventory not readable: $HOSTS_FILE" >&2; exit 1; }
if [[ -z "$JITTER_MS" ]]; then
    JITTER_MS=$(( DELAY_MS * 15 / 100 ))
fi

ssh_opts=(-o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=accept-new)
if [[ -n "$SSH_KEY" ]]; then
    ssh_opts+=(-i "$SSH_KEY")
fi

if [[ "$DRY_RUN" -eq 0 && "$(basename "$HOSTS_FILE")" == "hosts.example.tsv" ]]; then
    echo "Refusing to target template inventory $HOSTS_FILE without --dry-run; pass --hosts-file <your.local.tsv>." >&2
    exit 1
fi

cloud_hosts=()
while IFS=$'\t' read -r role name address quota cores tier _rest; do
    [[ -z "${role:-}" || "$role" == \#* ]] && continue
    [[ "$role" == "actor" && "${tier:-}" == "cloud" ]] || continue
    [[ -n "${address:-}" ]] || continue
    cloud_hosts+=("$name=$address")
done < "$HOSTS_FILE"
[[ ${#cloud_hosts[@]} -gt 0 ]] || {
    echo "no cloud actors found in $HOSTS_FILE" >&2
    exit 1
}

run_remote() {
    local address="$1" command="$2"
    echo "[netem] $address: $command"
    if [[ "$DRY_RUN" -eq 1 ]]; then
        return 0
    fi
    ssh "${ssh_opts[@]}" "$SSH_USER@$address" "sudo $command"
}

for entry in "${cloud_hosts[@]}"; do
    name="${entry%%=*}"
    address="${entry#*=}"
    echo "[netem] $ACTION on $name ($address)"
    case "$ACTION" in
        apply)
            run_remote "$address" \
                "tc qdisc replace dev $IFACE root netem delay ${DELAY_MS}ms ${JITTER_MS}ms distribution normal limit 20000"
            ;;
        clear)
            run_remote "$address" "tc qdisc del dev $IFACE root 2>/dev/null || true"
            ;;
        show)
            run_remote "$address" "tc -s qdisc show dev $IFACE"
            ;;
    esac
done
