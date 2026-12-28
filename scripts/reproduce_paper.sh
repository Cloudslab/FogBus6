#!/usr/bin/env bash
#
# FogBus6 turn-key reproduction entrypoint.
#
# Modes:
#   --quick             Offline functional suite (default): unit tests, the
#                       in-process four-mechanism benchmark, committed-envelope
#                       verification, deterministic twin/public-trace/cached-LLM
#                       benchmarks, and regeneration of the six vector figures.
#   --local-continuum   Boot local RemoteLogger, Master (HEFT), Actors and User
#                       over loopback TCP and verify one end-to-end DAG request.
#   --help              Show this usage text.
#
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FOG="$REPO/experiments/fogbus6"
OUT_SCRATCH="${FB6_REPRO_OUT:-$REPO/output/reproduce}"
FIG_DIR="$REPO/output/figures"

if [ -x "$REPO/.venv/bin/python" ]; then
    PY_CMD=("$REPO/.venv/bin/python")
elif command -v uv >/dev/null 2>&1; then
    PY_CMD=(uv run python)
else
    PY_CMD=(python3)
fi

export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export FOGBUS6_ROOT="${FOGBUS6_ROOT:-$REPO}"

usage() {
    cat <<'EOF'
FogBus6 reproduction entrypoint

Usage:
  scripts/reproduce_paper.sh [--quick] [--skip-tests | --require-pytest] [--local-continuum | --help]

Modes:
  --quick (default)
      1. Run unit tests: python -m pytest -q tests and, when present,
         python -m pytest -q experiments/tests.
      2. Run scripts/local_continuum_benchmark.py: in-process PramanaGate,
         TwinShield, dispatch-time TOCTOU revalidation, and Decision
         Certificate plus closed-loop advisor repair demonstrations.
      3. When experiments/fogbus6 exists:
         - run experiments/fogbus6/verify_results.py if present to check the
           committed paper envelopes;
         - run fast deterministic twin, public-trace and cached-LLM drivers
           into output/reproduce/ (e3_crossover, e16_shield_cost,
           e21_concurrent_load --twin, e22_sota_schedulers --twin,
           e23_live_security_ablation --twin, e24_multi_llm_repair,
           e25_public_dag_traces --quick when each driver is present);
         - regenerate all six vector figures (fig2 through fig7) with
           experiments/fogbus6/make_paper_figures.py --out-dir output/figures
           and list each PDF with its size.
  --local-continuum
      Run scripts/local_continuum_benchmark.py --with-live-daemons to run the
      in-process demonstrations and also boot RemoteLogger, Master (HEFT), two
      Actors and one User request over local loopback TCP with temporary TLS
      certificates, then verify the end-to-end result and tear down every
      child process.
  --help
      Print this message.

Environment:
  FB6_REPRO_OUT   Override the scratch directory for deterministic driver
                  outputs (default: output/reproduce).
  FOGBUS6_ROOT    Runtime repository root used by experiment drivers
                  (default: repository containing this script).

Multi-host Edge-Fog-Cloud deployment:
  1. Copy experiments/hosts/hosts.example.tsv and
     experiments/hosts/actors-3site.example.tsv to local inventory files and
     replace the documentation addresses with your Cloud, Fog and Edge hosts.
  2. Deploy the checkout and an ephemeral TLS key pair:
       experiments/hosts/deploy_cluster.sh \
           --hosts-file experiments/hosts/hosts.local.tsv \
           --remote-root '~/fogbus6'
  3. Optionally shape the Cloud WAN delay with experiments/hosts/netem_wan.sh
     apply --hosts-file experiments/hosts/hosts.local.tsv (clear it afterwards).
  4. Run the campaign drivers from experiments/fogbus6/ with FB6_HOSTS,
     FB6_ACTORS_FILE, FB6_MASTER and FOGBUS6_ROOT pointing at your hosts.
     See REPRODUCIBILITY.md and experiments/README.md for the full mapping.

Optional live LLM advisor trials:
  Export OPENAI_API_KEY and, when using another OpenAI-compatible endpoint,
  OPENAI_BASE_URL. Pass --live-model to e24_multi_llm_repair.py or
  --transport live --model to e6_intelligence.py. Cached and scripted runs
  require no key or network.
EOF
}

run_quick() {
    echo "[reproduce] mode: quick"
    echo "[reproduce] python: ${PY_CMD[*]}"
    echo "[reproduce] repository: $REPO"
    mkdir -p "$OUT_SCRATCH" "$FIG_DIR"

    echo
    if [ "${SKIP_TESTS:-0}" = "1" ]; then
        echo "[reproduce] 1/4 unit tests skipped (--skip-tests)"
    elif "${PY_CMD[@]}" -m pytest --version >/dev/null 2>&1; then
        echo "[reproduce] 1/4 unit tests (tests)"
        (cd "$REPO" && "${PY_CMD[@]}" -m pytest -q tests)
        if [ -d "$REPO/experiments/tests" ]; then
            echo "[reproduce] 1/4 unit tests (experiments/tests)"
            (cd "$REPO" && "${PY_CMD[@]}" -m pytest -q experiments/tests)
        else
            echo "[reproduce] experiments/tests not present; skipping"
        fi
    elif [ "${REQUIRE_PYTEST:-0}" = "1" ]; then
        echo "[reproduce] ERROR: pytest is not installed in ${PY_CMD[*]}" >&2
        return 1
    else
        echo "[reproduce] WARNING: pytest is not installed in ${PY_CMD[*]}; skipping Step 1/4 unit tests (run 'uv sync --dev' or pass --require-pytest to enforce)"
    fi

    echo
    echo "[reproduce] 2/4 in-process continuum benchmark"
    "${PY_CMD[@]}" "$REPO/scripts/local_continuum_benchmark.py" \
        --out "$OUT_SCRATCH/local_continuum_summary.json"

    if [ -d "$FOG" ]; then
        echo
        echo "[reproduce] 3/4 committed envelopes and deterministic drivers"
        if [ -f "$FOG/verify_results.py" ]; then
            (cd "$REPO" && "${PY_CMD[@]}" "$FOG/verify_results.py")
        else
            echo "[reproduce] experiments/fogbus6/verify_results.py not present; skipping envelope check"
        fi

        run_driver_modules() {
            local script="$1"
            if [ ! -f "$FOG/$script.py" ]; then
                echo "[reproduce] skipping $script.py (not present)"
                return 0
            fi
            echo "[reproduce] running $script.py into $OUT_SCRATCH"
            PYTHONPATH="$REPO:$FOG${PYTHONPATH:+:$PYTHONPATH}" \
                "${PY_CMD[@]}" - "$FOG" "$OUT_SCRATCH" "$script" <<'PY'
import importlib
import sys
from pathlib import Path

fog_dir = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
module_name = sys.argv[3]
sys.path.insert(0, str(fog_dir))
import common  # noqa: E402

common.RESULTS = out_dir
module = importlib.import_module(module_name)
result = module.main()
raise SystemExit(result if isinstance(result, int) else 0)
PY
        }

        run_driver_modules e3_crossover
        if [ -f "$FOG/e16_shield_cost.py" ]; then
            run_driver_modules e16_shield_cost
        fi
        if [ -f "$FOG/e21_concurrent_load.py" ]; then
            echo "[reproduce] running e21_concurrent_load.py --twin"
            PYTHONPATH="$REPO:$FOG${PYTHONPATH:+:$PYTHONPATH}" \
                "${PY_CMD[@]}" "$FOG/e21_concurrent_load.py" --twin \
                --requests 120 --out "$OUT_SCRATCH/e21_concurrent_load.json"
        else
            echo "[reproduce] skipping e21_concurrent_load.py (not present)"
        fi
        if [ -f "$FOG/e22_sota_schedulers.py" ]; then
            echo "[reproduce] running e22_sota_schedulers.py --twin"
            PYTHONPATH="$REPO:$FOG${PYTHONPATH:+:$PYTHONPATH}" \
                "${PY_CMD[@]}" "$FOG/e22_sota_schedulers.py" --twin \
                --requests 1 --warmup 0 --out "$OUT_SCRATCH/e22_sota_schedulers.json"
        else
            echo "[reproduce] skipping e22_sota_schedulers.py (not present)"
        fi
        if [ -f "$FOG/e23_live_security_ablation.py" ]; then
            echo "[reproduce] running e23_live_security_ablation.py --twin"
            PYTHONPATH="$REPO:$FOG${PYTHONPATH:+:$PYTHONPATH}" \
                "${PY_CMD[@]}" "$FOG/e23_live_security_ablation.py" --twin \
                --requests 5 --trials 12 --out "$OUT_SCRATCH/e23_live_security_ablation.json"
        else
            echo "[reproduce] skipping e23_live_security_ablation.py (not present)"
        fi
        if [ -f "$FOG/e24_multi_llm_repair.py" ]; then
            echo "[reproduce] running e24_multi_llm_repair.py (cached/scripted, offline)"
            PYTHONPATH="$REPO:$FOG${PYTHONPATH:+:$PYTHONPATH}" \
                "${PY_CMD[@]}" "$FOG/e24_multi_llm_repair.py" \
                --profile "$FOG/results/continuum_3site_profile.json" \
                --imbalance-scale normalized \
                --shield-yield-min 0.15 \
                --out "$OUT_SCRATCH/e24_multi_llm_repair.json"
        else
            echo "[reproduce] skipping e24_multi_llm_repair.py (not present)"
        fi
        if [ -f "$FOG/e25_public_dag_traces.py" ]; then
            echo "[reproduce] running e25_public_dag_traces.py --quick"
            PYTHONPATH="$REPO:$FOG${PYTHONPATH:+:$PYTHONPATH}" \
                "${PY_CMD[@]}" "$FOG/e25_public_dag_traces.py" --quick \
                --out "$OUT_SCRATCH/e25_public_dag_traces.json"
        else
            echo "[reproduce] skipping e25_public_dag_traces.py (not present)"
        fi
        echo "[reproduce] deterministic outputs in $OUT_SCRATCH:"
        for path in "$OUT_SCRATCH"/*.json; do
            if [ -f "$path" ]; then
                echo "  $(basename "$path")"
            fi
        done

        echo
        echo "[reproduce] 4/4 regenerating vector figures into output/figures"
        if [ -f "$FOG/make_paper_figures.py" ]; then
            (cd "$REPO" && "${PY_CMD[@]}" "$FOG/make_paper_figures.py" \
                --out-dir output/figures)
            count=0
            for prefix in fig2 fig3 fig4 fig5 fig6 fig7; do
                for pdf in "$FIG_DIR"/${prefix}-*.pdf; do
                    if [ -f "$pdf" ]; then
                        bytes=$(wc -c < "$pdf" | tr -d ' ')
                        echo "[reproduce] figure: output/figures/$(basename "$pdf")  ${bytes} bytes"
                        count=$((count + 1))
                    fi
                done
            done
            if [ "$count" -ne 6 ]; then
                echo "[reproduce] ERROR: expected 6 vector figure PDFs, found $count" >&2
                return 1
            fi
        else
            echo "[reproduce] make_paper_figures.py not present; skipping figures"
        fi
    else
        echo
        echo "[reproduce] experiments/fogbus6 not present; skipping envelope checks, deterministic drivers and figures"
    fi
    echo
    echo "[reproduce] quick reproduction complete."
}

run_local_continuum() {
    echo "[reproduce] mode: local-continuum"
    echo "[reproduce] python: ${PY_CMD[*]}"
    mkdir -p "$OUT_SCRATCH"
    "${PY_CMD[@]}" "$REPO/scripts/local_continuum_benchmark.py" \
        --with-live-daemons \
        --out "$OUT_SCRATCH/local_continuum_live_summary.json"
    echo "[reproduce] local continuum benchmark complete."
}

MODE=""
SKIP_TESTS="${SKIP_TESTS:-0}"
REQUIRE_PYTEST="${REQUIRE_PYTEST:-0}"

while [ "$#" -gt 0 ]; do
    case "$1" in
        --quick)
            if [ -n "$MODE" ] && [ "$MODE" != "quick" ]; then
                echo "only one mode argument is accepted" >&2
                exit 1
            fi
            MODE="quick"
            shift
            ;;
        --local-continuum)
            if [ -n "$MODE" ] && [ "$MODE" != "local-continuum" ]; then
                echo "only one mode argument is accepted" >&2
                exit 1
            fi
            MODE="local-continuum"
            shift
            ;;
        --skip-tests)
            SKIP_TESTS=1
            shift
            ;;
        --require-pytest)
            REQUIRE_PYTEST=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "unknown argument: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

case "${MODE:-quick}" in
    quick)
        run_quick
        ;;
    local-continuum)
        run_local_continuum
        ;;
esac
