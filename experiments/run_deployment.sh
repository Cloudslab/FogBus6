#!/usr/bin/env bash
#
# run_deployment.sh — persistent single-machine deployment that submits many
# real application requests, for building a REAL execution trace.
#
# Why not scripts/run_demo.sh: it submits exactly one request per invocation
# (the user application reads a,b,c once in a thread that is started once), so a
# trace of N real executions would cost N full component-startup cycles. It also
# binds every Actor to the same IP, which collapses the trace's host dimension
# to a single key and makes the twin's per-host models unlearnable.
#
# This script instead:
#   1. starts remoteLogger + master + K Actors ONCE, with each Actor bound to a
#      DIFFERENT loopback address (127.0.0.2, 127.0.0.3, ...) so the trace has a
#      real host dimension;
#   2. submits REQUESTS application requests against that live deployment;
#   3. stops everything and leaves the telemetry in $OUT.
#
# The FogBus6 tree is only read. Component stdout goes to $OUT/logs, and the
# framework's own telemetry lands in $REPO/output/drl-online (gitignored) and is
# copied into $OUT afterwards.
#
# Usage:
#   experiments/run_deployment.sh [--scheduler PPO] [--actors 3] [--requests 40]
#                                 [--application NaiveFormulaSerialized] [--out DIR]

set -euo pipefail

_SCRIPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -n "${FOGBUS6_ROOT:-}" ]; then
    REPO="$FOGBUS6_ROOT"
elif [ -d "$_SCRIPT_ROOT/fogbus6/containers" ]; then
    REPO="$_SCRIPT_ROOT/fogbus6"
else
    REPO="$_SCRIPT_ROOT"
fi
SCHEDULER="${SCHEDULER:-PPO}"
APPLICATION="${APPLICATION:-NaiveFormulaSerialized}"
NUM_ACTORS="${NUM_ACTORS:-3}"
REQUESTS="${REQUESTS:-40}"
USER_TIMEOUT="${USER_TIMEOUT:-30}"
#: Seconds an idle task executor waits to be reused by the next request. 0 keeps
#: the old behaviour (a fresh interpreter per task per request); a positive
#: value lets the master hand the next request's stages to the executors the
#: previous one left parked.
WAIT_TIMEOUT="${WAIT_TIMEOUT:-0}"
OUT="${OUT:-}"
#: Space-separated tier per actor, in launch order (e.g. "edge fog cloud"). Empty
#: leaves every actor unlabelled, which is the mask-free behaviour; a non-empty
#: value is reported at registration and matched by TASK_TIER_MASK.
ACTOR_TIERS="${ACTOR_TIERS:-}"
MASTER_IP="127.0.0.1"
MASTER_PORT=5001
LOGGER_PORT=5000

while [[ $# -gt 0 ]]; do
    case "$1" in
        --scheduler) SCHEDULER="$2"; shift 2 ;;
        --actors) NUM_ACTORS="$2"; shift 2 ;;
        --requests) REQUESTS="$2"; shift 2 ;;
        --application) APPLICATION="$2"; shift 2 ;;
        --out) OUT="$2"; shift 2 ;;
        -h|--help) sed -n '2,25p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 1 ;;
    esac
done

if [ -z "$OUT" ]; then
    OUT="$REPO/output/traces/run-$(date +%Y%m%d-%H%M%S)"
fi
mkdir -p "$OUT/logs"

if [ -x "$REPO/.venv/bin/python" ]; then
    PY="$REPO/.venv/bin/python"
    export PATH="$REPO/.venv/bin:$PATH"
elif command -v python3 >/dev/null 2>&1; then
    PY="$(command -v python3)"
else
    echo "no python interpreter found ($REPO/.venv/bin/python or python3)" >&2
    exit 1
fi

# The master reads TASK_TIER_MASK from the process environment first (see
# utils/config/configMaster.py), so exporting it here is what makes the live
# schedulers enforce residency in this run.
if [ -n "${TASK_TIER_MASK:-}" ]; then
    export TASK_TIER_MASK
    echo "[deploy] residency mask: $TASK_TIER_MASK"
fi
if [ -n "$ACTOR_TIERS" ]; then
    echo "[deploy] actor tiers: $ACTOR_TIERS"
fi

echo "[deploy] repo=$REPO"
echo "[deploy] scheduler=$SCHEDULER actors=$NUM_ACTORS requests=$REQUESTS app=$APPLICATION waitTimeout=$WAIT_TIMEOUT"
echo "[deploy] out=$OUT"

# --- per-component .env (mirrors run_demo.sh; only written when missing) -----
COMMON_ENV=(
    "MASTER_PORT_RANGE=5001-5010"
    "ACTOR_PORT_RANGE=50000-50100"
    "USER_PORT_RANGE=50101-50200"
    "TASK_EXECUTOR_PORT_RANGE=50201-60000"
    "REMOTE_LOGGER_PORT_RANGE=5000-5000"
)
DB_ENV=("USER=demo" "HOST=127.0.0.1" "PORT=3306" "PASSWORD=demo")

write_env_if_missing() {
    local dir="$1"; shift
    local f="$REPO/$dir/.env"
    if [ -f "$f" ]; then return; fi
    for kv in "$@"; do printf '%s\n' "$kv"; done > "$f"
    echo "[deploy] wrote $f"
}

write_env_if_missing containers/master/sources \
    "${COMMON_ENV[@]}" "MASTER_SCHEDULER_NAME=$SCHEDULER" "${DB_ENV[@]}"
write_env_if_missing containers/actor/sources "${COMMON_ENV[@]}"
write_env_if_missing containers/user/sources "${COMMON_ENV[@]}"
write_env_if_missing containers/taskExecutor/sources "${COMMON_ENV[@]}"
write_env_if_missing containers/remoteLogger/sources "${COMMON_ENV[@]}" "${DB_ENV[@]}"

# Keep the scheduler in sync: master CLI default is indistinguishable from an
# explicit --schedulerName OHNSGA, so the env key wins (see run_demo.sh:100-108).
MASTER_ENV="$REPO/containers/master/sources/.env"
if grep -q "^MASTER_SCHEDULER_NAME=" "$MASTER_ENV"; then
    sed -i "s/^MASTER_SCHEDULER_NAME=.*/MASTER_SCHEDULER_NAME=$SCHEDULER/" "$MASTER_ENV"
else
    printf 'MASTER_SCHEDULER_NAME=%s\n' "$SCHEDULER" >> "$MASTER_ENV"
fi

# A pytest run rewrites containers/master/sources/.env while it boots the master,
# and for ~8 s that file advertises port range 1000-2000. A deployment started in
# that window dies with "Port 5001 is out of config [1000, 2000)", a failure with
# no visible connection to the test. The boot test drops a marker during the
# rewrite; refuse to start while it is there.
BOOT_MARKER="$REPO/containers/master/sources/.env.boot-test"
if [ -e "$BOOT_MARKER" ]; then
    echo "[deploy] refusing to start: $BOOT_MARKER exists." >&2
    echo "[deploy] a test is currently rewriting .env; wait for it to finish," >&2
    echo "[deploy] or delete the marker if no test is running." >&2
    exit 1
fi

# --- port hygiene -----------------------------------------------------------
#
# A deployment that dies without running its EXIT trap --- SIGKILL, a CI timeout,
# or an operator cleaning up after a defect --- leaves its components listening.
# The next run then fails to bind, and the failure names a port rather than the
# cause: one measured run lost a request to `EADDRINUSE` on a user port while an
# actor failed to bind its first task-executor port, and both errors pointed at
# the kernel rather than at the previous run. Reap by port before binding
# anything, and wait until the kernel agrees the port is free.
free_port() {
    local port="$1" pids
    # `|| true` on the assignment: with `set -e -o pipefail`, a grep that finds
    # nothing would abort the script. An empty result is the healthy case here.
    pids=$(ss -lntp 2>/dev/null \
        | awk -v want=":$port" '$4 ~ (want "$") {print $NF}' \
        | grep -oE 'pid=[0-9]+' | cut -d= -f2 | sort -u || true)
    if [ -n "$pids" ]; then
        echo "[deploy] freeing port $port (pid $pids)" >&2
        for pid in $pids; do kill -9 "$pid" 2>/dev/null || true; done
    fi
    local tries=0
    while [ "$tries" -lt 25 ]; do
        if ! ss -lnt 2>/dev/null | awk '{print $4}' | grep -q ":$port\$"; then
            return 0
        fi
        sleep 0.2
        tries=$((tries + 1))
    done
    echo "[deploy] port $port still in use after 5 s" >&2
    return 1
}

free_range() {
    local lo="$1" hi="$2" pids
    pids=$(ss -lntp 2>/dev/null | awk -v lo="$lo" -v hi="$hi" '
        { port = $4; sub(/.*:/, "", port)
          if (port + 0 >= lo + 0 && port + 0 <= hi + 0) print $NF }' \
        | grep -oE 'pid=[0-9]+' | cut -d= -f2 | sort -u || true)
    if [ -z "$pids" ]; then
        return 0
    fi
    echo "[deploy] freeing ports $lo-$hi (pid $pids)" >&2
    for pid in $pids; do kill -9 "$pid" 2>/dev/null || true; done
}

# Strays whose command line names the component. The bracket keeps each pattern
# from matching this script's own line.
pkill -9 -f "[m]aster.py --advertiseIP" 2>/dev/null || true
pkill -9 -f "[a]ctor.py --bindIP" 2>/dev/null || true
pkill -9 -f "[u]ser.py --bindIP" 2>/dev/null || true
pkill -9 -f "[r]emoteLogger.py --bindIP" 2>/dev/null || true
pkill -9 -f "[t]askExecutor.py" 2>/dev/null || true
sleep 1
free_port "$LOGGER_PORT" || exit 1
free_port "$MASTER_PORT" || exit 1
free_range 50000 50100
free_range 50101 50200
free_range 50201 50300

# --- certificates -----------------------------------------------------------
CERT_DIR="$REPO/containers/master/sources"
if [ ! -f "$CERT_DIR/server.key" ] || [ ! -f "$CERT_DIR/server.crt" ]; then
    openssl req -new -x509 -days 365 -nodes \
        -out "$CERT_DIR/server.crt" -keyout "$CERT_DIR/server.key" \
        -subj "/CN=fogbus6-demo" >/dev/null 2>&1
fi
CERT_FILE="$CERT_DIR/server.crt"
KEY_FILE="$CERT_DIR/server.key"

# --- launch -----------------------------------------------------------------
pids=()
cleanup() {
    echo "[deploy] stopping..."
    for pid in "${pids[@]:-}"; do kill "$pid" 2>/dev/null || true; done
    sleep 2
    for pid in "${pids[@]:-}"; do kill -9 "$pid" 2>/dev/null || true; done
    pkill -9 -f "master.py --advertiseIP" 2>/dev/null || true
    pkill -9 -f "actor.py --bindIP" 2>/dev/null || true
    pkill -9 -f "user.py --bindIP" 2>/dev/null || true
    pkill -9 -f "remoteLogger.py --bindIP" 2>/dev/null || true
    pkill -9 -f "taskExecutor.py" 2>/dev/null || true
    wait 2>/dev/null || true
}
trap cleanup INT TERM EXIT

rm -rf "$REPO/output/drl-online"

( cd "$REPO/containers/remoteLogger/sources" && exec "$PY" remoteLogger.py \
    --bindIP "$MASTER_IP" --bindPort "$LOGGER_PORT" \
    --databaseType Memory --domainName fogbus2 \
    --certFile "$CERT_FILE" --keyFile "$KEY_FILE" ) \
    >"$OUT/logs/remoteLogger.log" 2>&1 &
pids+=("$!")

( cd "$REPO/containers/master/sources" && exec "$PY" master.py \
    --advertiseIP "$MASTER_IP" --bindPort "$MASTER_PORT" \
    --remoteLoggerIP "$MASTER_IP" --remoteLoggerPort "$LOGGER_PORT" \
    --databaseType Memory --schedulerName "$SCHEDULER" \
    --minimumActors "$NUM_ACTORS" --domainName fogbus2 \
    --taskExecutorCoolPeriod "$WAIT_TIMEOUT" \
    --certFile "$CERT_FILE" --keyFile "$KEY_FILE" ) \
    >"$OUT/logs/master.log" 2>&1 &
pids+=("$!")

STARTUP_DELAY="${MASTER_STARTUP_DELAY:-3}"
case "${SCHEDULER^^}" in
    DRL|PPO|A2C|A3C|DQN|IMPALA|APPO) STARTUP_DELAY="${MASTER_STARTUP_DELAY_DRL:-8}" ;;
esac
sleep "$STARTUP_DELAY"

# Each Actor gets a distinct loopback address so actorHostID is distinct in the
# telemetry. Otherwise every task reports host 127.0.0.1 and the twin's per-host
# execution model has a single key.
for i in $(seq 1 "$NUM_ACTORS"); do
    actor_ip="127.0.0.$((i + 1))"
    actor_tier=""
    if [ -n "$ACTOR_TIERS" ]; then
        actor_tier=$(printf '%s\n' $ACTOR_TIERS | sed -n "${i}p")
    fi
    ( cd "$REPO/containers/actor/sources" && \
      ACTOR_TIER="$actor_tier" exec "$PY" actor.py \
        --bindIP "$actor_ip" --bindPort "$((50000 + i - 1))" \
        --masterIP "$MASTER_IP" --masterPort "$MASTER_PORT" \
        --domainName fogbus2 ) \
        >"$OUT/logs/actor-$i.log" 2>&1 &
    pids+=("$!")
    echo "[deploy] actor-$i on $actor_ip${actor_tier:+ (tier $actor_tier)}"
done

sleep 5   # let Actors register

echo "[deploy] submitting $REQUESTS requests ..."
# The user application's _run() is started in a thread and reads a,b,c once, so
# user.py never exits on its own. Success is therefore measured by a *recorded
# request*, not by the process's exit status: a DRL scheduler grows the telemetry
# file, and every scheduler grows the application's own "The result is" line.
# Waiting only on telemetry killed non-DRL requests before they returned and cost
# an arm four to six samples per twenty; see the wait loop below.
EXPERIENCE="$REPO/output/drl-online/experience.jsonl"
USER_TIMEOUT="${USER_TIMEOUT:-45}"
submitted=0
failed=0
for i in $(seq 1 "$REQUESTS"); do
    before=0
    [ -f "$EXPERIENCE" ] && before=$(wc -l < "$EXPERIENCE")
    a=$((i % 5 + 1)); b=$((i % 7 + 2)); c=$((i % 3 + 1))
    # A distinct bind port per request. user.py holds its listen socket until the
    # process dies, and the previous request's process may outlive the kill, so
    # reusing one port makes every following request fail with EADDRINUSE.
    user_port=$((50101 + (i - 1) % 100))
    # The previous request's user process is killed below, but its socket can
    # outlive the process for a moment; free the port before binding it.
    free_port "$user_port" >/dev/null 2>&1 || true
    # Feed stdin from a file rather than a pipe: with a pipe, $! is the subshell
    # and `kill` never reaches the python process, which then keeps the port.
    printf '%s\n%s\n%s\n' "$a" "$b" "$c" > "$OUT/logs/req-$i.in"
    ( cd "$REPO/containers/user/sources" && exec "$PY" user.py \
        --bindIP "$MASTER_IP" --bindPort "$user_port" \
        --masterIP "$MASTER_IP" --masterPort "$MASTER_PORT" \
        --domainName fogbus2 --certFile "$CERT_FILE" --keyFile "$KEY_FILE" \
        --applicationName "$APPLICATION" ) \
        < "$OUT/logs/req-$i.in" >>"$OUT/logs/user.log" 2>&1 &
    upid=$!
    recorded=0
    # Completion signal. A DRL scheduler writes a telemetry line per request, and
    # this loop used to wait only for that line. A non-DRL scheduler never writes
    # one, so the loop always ran to USER_TIMEOUT and then killed the user ---
    # which dropped every request that had not finished registering yet and made
    # a 45-request run record 22. The application itself logs "The result is"
    # when its request returns, for every scheduler, so either signal ends the
    # wait and the timeout only bounds a genuinely stuck request.
    results_before=$(grep -c "The result is" "$OUT/logs/user.log" 2>/dev/null || true)
    results_before=${results_before:-0}
    for _ in $(seq 1 "$USER_TIMEOUT"); do
        now=0
        [ -f "$EXPERIENCE" ] && now=$(wc -l < "$EXPERIENCE")
        results_now=$(grep -c "The result is" "$OUT/logs/user.log" 2>/dev/null || true)
        results_now=${results_now:-0}
        if [ "$now" -gt "$before" ] || [ "$results_now" -gt "$results_before" ]; then
            recorded=1
            break
        fi
        sleep 1
    done
    kill -9 "$upid" 2>/dev/null || true
    wait "$upid" 2>/dev/null || true
    # Belt and braces: reap any user process still holding this port.
    pkill -9 -f "[u]ser.py --bindIP $MASTER_IP --bindPort $user_port" 2>/dev/null || true
    # Reap this request's TaskExecutors. They are children of the Actor, not of
    # the user, so killing the user leaves them running; unmanaged they pile up
    # (74 after 16 requests in testing) until the Master can no longer assemble
    # a full task placement and the run stalls. That pile-up was the duplicate
    # placement defect, fixed in the master; a deployment that wants warm reuse
    # must keep them, so the reap is conditional on reuse being off. The bracket
    # keeps this pattern from matching the script's own command line.
    if [ "${WAIT_TIMEOUT:-0}" -le 0 ]; then
        pkill -9 -f "[t]askExecutor.py" 2>/dev/null || true
    fi
    if [ "$recorded" = "1" ]; then
        submitted=$((submitted + 1))
    else
        failed=$((failed + 1))
        echo "[deploy]   request $i timed out after ${USER_TIMEOUT}s"
    fi
    if [ $((i % 10)) -eq 0 ]; then
        echo "[deploy]   $i/$REQUESTS submitted (ok=$submitted failed=$failed)"
    fi
    sleep 1   # let the user's ports and executors drain before the next request
done
echo "[deploy] submitted=$submitted failed=$failed"

sleep 3   # let the learner and twin drain their queues

# --- collect ----------------------------------------------------------------
if [ -d "$REPO/output/drl-online" ]; then
    cp -r "$REPO/output/drl-online" "$OUT/telemetry"
    echo "[deploy] telemetry -> $OUT/telemetry"
    ls -la "$OUT/telemetry"
else
    echo "[deploy] WARNING: no telemetry produced" >&2
fi

{
    echo "scheduler=$SCHEDULER"
    echo "application=$APPLICATION"
    echo "actors=$NUM_ACTORS"
    echo "requests_submitted=$submitted"
    echo "requests_failed=$failed"
    echo "out=$OUT"
} > "$OUT/run_meta.txt"

echo "[deploy] done -> $OUT"
