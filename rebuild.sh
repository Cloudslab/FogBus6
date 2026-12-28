#! /bin/sh
# Rebuild every fleet image through demo/demo.py --buildAll.
#
# Invariants enforced here:
#   * a failed remote image build propagates a non-zero status and stops the
#     rebuild immediately;
#   * ssh runs with -n so it never drains the host-list loop's stdin;
#   * remote commands target the provisioned ~/fogbus2 tree and python3
#     interpreter (overridable via REMOTE_TREE / REMOTE_PYTHON).
set -eu

remoteTree=${REMOTE_TREE:-fogbus2}
remotePython=${REMOTE_PYTHON:-python3}
hostsFilename=${1:-hosts}

if [ ! -r "$hostsFilename" ]; then
  echo "[!] host list is not readable: $hostsFilename" >&2
  exit 1
fi

handle(){
  host=$1
  echo "[*] $host"
  # -n: the host list is this loop's stdin; without it ssh swallows the
  # remaining lines and the loop silently ends after the first host.
  if ! ssh -n "$host" "test -d \"\$HOME/$remoteTree/demo\""; then
    echo "[!] $host has no checkout at ~/$remoteTree;" \
         "provision hosts first (see experiments/hosts/deploy_cluster.sh)" >&2
    return 1
  fi
  if ! ssh -n "$host" \
      "cd \"\$HOME/$remoteTree\" && $remotePython demo/demo.py --buildAll"; then
    echo "[!] $host: image rebuild failed; remaining hosts were not rebuilt" \
         >&2
    return 1
  fi
  echo "[======================]"
  echo "[*] $host done."
  echo "[======================]"
}

loop(){
  while IFS= read -r host;
  do
    # tolerate blank lines and comments in the host list
    case "$host" in
      ''|'#'*) continue ;;
    esac
    handle "$host" || exit 1
  done < "$1"
}

loop "$hostsFilename"
