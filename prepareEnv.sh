#! /bin/sh
set -e

hostsFilename="${1:-hosts}"
if [ ! -r "$hostsFilename" ] || [ ! -r "env.sh" ]; then
  echo "[!] Legacy FogBus2 helper requires local '$hostsFilename' and 'env.sh'." >&2
  echo "    For FogBus6 multi-host deployments, use experiments/hosts/deploy_cluster.sh." >&2
  exit 1
fi

handle(){
  host=$1
  echo "$host";
  scp "env.sh" "$host:new/env.sh" < /dev/null
  # -n: this loop's stdin is the host list, and ssh would otherwise consume it.
  ssh -n "$host" "bash ~/new/env.sh"
}

loop(){
  hostsFilename=$1
  while read -r host;
  do
    handle "$host"
  done < "$hostsFilename"
}

loop "$hostsFilename"
