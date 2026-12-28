# FogBus6

**FogBus6: An Orchestration Framework for DAG Task Placement with Admission Control and Security Shielding in the Edge-Fog-Cloud Continuum**

Qifan Deng, Zhiyu Wang, and Rajkumar Buyya

Quantum Cloud Computing and Distributed Systems (qCLOUDS) Lab, School of Computing and Information Systems, The University of Melbourne

FogBus6 is a containerized orchestration framework for Directed Acyclic Graph (DAG) task placement across heterogeneous Edge, Fog, and Cloud hosts. It verifies whether multi-host placement gains clear a calibrated single-shot detection floor, whether Reinforcement Learning (RL) reward shaping remains aligned with physical latency, and whether target hosts remain safe at dispatch and container launch. The repository ships with a single-machine functional benchmark, a local live multi-daemon continuum check, committed experiment envelopes, public trace bundles, and multi-site deployment templates.

## Architecture Overview

![FogBus6 two-plane architecture](docs/images/architecture.png)

FogBus6 decouples synchronous per-request admission on the **Fast Action Plane** from asynchronous policy configuration and auditing on the **Slow Specification Plane**.

### Fast Action Plane

The fast plane runs on the live request path and never blocks on offline analysis:

- **PramanaGate** (`fogbus6_core/pramana/online_gate.py`): intersects Stage 1 security and residency masks with per-Actor Linux `cgroup` v2 `memory.max` peak RSS checks (`FitsMemory`) to form all-task single-host candidates `N_1`. Requests bypass directly to distributed mode in `O(1)` when `N_1` is empty, `|V| > V_fuse_max` (default `32`), or branching width `|V| / depth(W) > 1.5`. Otherwise, PramanaGate evaluates the fastest fused single-host plan against `2|N_1| + 4` analytical container-per-task plans in the calibrated Darpan digital twin (`fogbus6_core/twin/`), routing sub-floor requests to single-container fusion when predicted mode saving stays below the workload-calibrated single-shot heteroscedastic floor `MDD_gate(W)`, spilling queued bursts or parallel DAGs to shielded distribution once `g >= MDD_gate(W)`, and applying post-shield hysteresis fallback if load spreading erodes multi-host gain below `MDD_gate(W)`.
- **TwinShield** (`fogbus6_core/scheduler/twin_shield.py`): a two-stage constraint filter for distributed requests. Stage 1 removes unsigned, quarantined, over-risk (`r_j(t) > epsilon_sec`), or tier-residency-forbidden hosts (`N_sec(u)`). Stage 2 walks the DAG in deterministic Kahn topological order, activates load filtering once candidate normalized backlog exceeds `theta_q`, and enforces cluster-size-invariant eligible-host normalized load imbalance `iota_elig in [0, 1]` over the causal active eligible domain, backed by a deterministic rate-ordered (projected normalized service load) lexicographic median fallback that guarantees a non-empty host set whenever safe hosts exist.
- **Dispatch-Time and Launch Revalidation** (`fogbus6_core/security/precommit.py`): performs lock-free atomic live-state checks (`ReadLiveState` + `ValidAtDispatch`) over active registration, image signatures, quarantine flags, decayed SIEM risk, and tier residency right before task dispatch (closing planning window `Delta t_plan`), attaches HMAC-SHA256 signed SIEM-epoch and `epsilon_sec` launch tokens verified by Actors against local security state and `memory.max` at container launch (closing wire transit `Delta t_wire`), and runs single-shot correlated-wave failover (`ReAdmitOnce`) when a post-snapshot compromise invalidates a planned host.
- **Master and Actor Runtime** (`containers/master/`, `containers/actor/`, `containers/taskExecutor/`, `containers/user/`, `shared/`): coordinates resource discovery, registration, persistent multiplexed User TCP sessions, event-driven readiness, live backlog reservations, and containerized execution in fused single-container mode (`fogbus6_core/executor/fused.py`, with optional intra-container multi-process or thread wave execution) or container-per-task distributed mode (`fogbus6_core/executor/standard.py`). Supported schedulers include `HEFT`, `PPO` and digital-twin pre-trained `PPO-Warm` (alongside `A2C`, `A3C`, `DQN`, `IMPALA`, and `APPO`), `OHNSGA` and domain-masked `OHNSGA-Masked`, `RoundRobin`, and `Random`.

### Slow Specification Plane

The slow plane audits controller thresholds and RL reward weights offline before any specification is installed on the fast plane:

- **Decision Certificate** (`fogbus6_core/pramana/certificate.py`): computes exact 1D piecewise-linear hull placement-range brackets over CPU-elasticity `eta in [eta_min, 1]` against the offline detection floor `MDD`, evaluates large placement spaces via four-stratum frontier-aware sampling (`K = 1,500`), and audits cluster-size-invariant RL objective alignment over `iota_elig` across shaping dominance (`kappa <= 1`), ordinal rank agreement (`rho >= 0.90`), and top-1 makespan regret (`Regret_1 < MDD`), while recording strict shield feasibility yield `Y_shield` as diagnostic context.
- **Closed-Loop Advisor Verifier** (`fogbus6_core/intelligence/verifier_loop.py`): evaluates `ControlSpec` proposals from operators, the mask-aware Nelder-Mead symbolic tuner (`symbolic_advisor.py`), or live LLM advisors (`llm_advisor.py`, `live_transport.py`, validated across `DeepSeek-V4.1-Flash`, `Gemini-4-Neon`, `Grok-4.6`, or any OpenAI-compatible chat-completions endpoint), feeds structured certificate diagnostics into iterative repair rounds, and installs certified specifications atomically while refusing uncertified configurations. Recorded sessions replay deterministically offline via `CachedLLMTracePlugin`.

### Multi-Scale Digital Twin Profiles

The benchmark suite deliberately pairs two complementary digital-twin scales:

1. **Canonical 6-Host Twin (`ContinuumProfile.emulated()`, `3 tiers x 2 actors`, `30` directed links)**:
   - Enables **exact ground-truth full-space enumeration** (`6^6 = 46,656` placements on `VideoOcrPipeline6` and `4^7 x 6 = 98,304` on `MedicalStreamAnalytics8` in `~32 ms`), delivering zero-sampling-error objective audits (Table 4) and validating `0.0%` frontier gap for `K = 1,500` stratified sampling (Fig. 6d) where larger topologies (`14^6 = 7.53M`, `14^8 = 1.48B`) explode combinatorially.
   - Provides a **canonical monotonic compute hierarchy (`mu = 1.0 : 2.5 : 6.0`, `h = 6.0x`)** complementing the physical testbed where Fog EPYC single-core speed (`mu ~ 1.00`) exceeds bare-metal Cloud Xeon nodes (`mu ~ 0.80-0.89`).
   - Forms the **minimal non-degenerate symmetric topology (`>= 2` hosts/tier)** preserving intra-tier parallelism, single-host compromise failover, and non-trivial `iota_elig` (`N_eff >= 2`) under single-tier residency masks.
   - Anchors **zero-Docker / zero-external-service ~90 s Tier-1 laptop verification** (`scripts/local_continuum_benchmark.py`) and lower-bound scale-invariance sweeps (`N = 6 -> 14 -> 24`).
2. **Fleet-Calibrated 14-Actor (`15-Host`) and 24-Actor (`25-Host`) Twins (`continuum_3site_profile.json`, `continuum_24actor_profile.json`)**:
   - Mirror the measured per-host service rates, kernel `cgroup` v2 quotas, and all `N(N-1)` directed peer RTTs of the three-site physical continuum for 50,000-arrival burst spillover, TOCTOU race and 9-way security ablations, 500-request host-drift adaptation, and 615-workflow WfCommons / Alibaba v2018 trace replay.

## Repository Layout

```text
FogBus6/
|-- fogbus6_core/                 # Core Python package for the two-plane admission and audit runtime
|   |-- continuum/                # Tier profiles, application catalogue, workloads, injectors, traces
|   |-- executor/                 # Fused single-container and standard per-task executors, task bodies
|   |-- intelligence/             # Mask-aware symbolic/LLM advisors, live transport, closed-loop verifier
|   |-- pramana/                  # Decision Certificate, PramanaGate, workload synthesiser
|   |-- scheduler/                # TwinShield two-stage filter and shielded policy loop
|   |-- security/                 # SIEM risk models, signature checks, dispatch/launch prevalidation
|   |-- twin/                     # Darpan digital-twin snapshots, calibration, makespan models
|   `-- contracts.py              # Frozen data contracts (ControlSpec, Action, CertificateReport, ...)
|-- containers/                   # Containerized microservices: master, actor, taskExecutor, SIEM,
|                                 #   remoteLogger, database, user
|-- shared/                       # Canonical shared protocol, framing, config, and host-profile utilities
|-- experiments/                  # Reproducible experiment suite and committed artefacts
|   |-- apps/                     # Application catalogue (catalog.json, CATALOG.md, PROVENANCE.md)
|   |-- fogbus6/                  # Experiment drivers, verifiers, statistical analyses, figure generation
|   |   |-- data/public_traces/   # WfCommons/Pegasus workflows and Alibaba v2018 DAG bundles
|   |   `-- results/              # Committed JSON envelopes and calibrated 14/24-Actor profiles
|   |-- hosts/                    # Portable host templates, cluster deployer, and netem WAN helpers
|   `-- tests/                    # Offline tests for drivers, analyses, and figure generation
|-- scripts/                      # Turn-key reproduction entrypoint, local benchmark, demo, calibration
|-- demo/                         # Container image builder and multi-component runner utilities
|-- examples/                     # Minimal custom scheduler plugin example (my_first_scheduler.py)
|-- tests/                        # Unit and integration test suite for fogbus6_core and containers
|-- docs/                         # Architecture diagram, scheduler plugin guide, DRL and twin docs
|-- REPRODUCIBILITY.md            # Hardware tiers, paper-to-artifact map, DAG specs, and LLM prompts
|-- pyproject.toml                # Package metadata, dependencies, pytest, and ruff configuration
|-- uv.lock                       # Pinned Python environment lockfile
|-- LICENSE                       # Apache License 2.0 (code, container services, and scripts)
`-- LICENSE-DATA                  # CC BY 4.0 (committed experiment envelopes and trace artifacts)
```

## Quick Start

### Requirements

- Python 3.11 or newer and [`uv`](https://docs.astral.sh/uv/)
- `openssl` for temporary certificate generation in the local live-daemon check
- Optional: Docker Engine with Linux `cgroup` v2 and `tc netem` for containerized fleet runs and WAN emulation

### Environment Setup

```bash
uv sync --extra drl --extra experiments --dev
```

### Offline Functional Reproduction

```bash
./scripts/reproduce_paper.sh --quick
```

This runs the unit test suites, the in-process four-mechanism benchmark (`scripts/local_continuum_benchmark.py`), committed-envelope verification (`experiments/fogbus6/verify_results.py`), fast deterministic twin/public-trace/cached-LLM drivers into `output/reproduce/`, and regenerates the six vector figures `fig2` through `fig7` into `output/figures/`.

### Local Live-Daemon Continuum Check

```bash
./scripts/reproduce_paper.sh --local-continuum
```

This additionally starts a local `RemoteLogger`, `Master` with `--schedulerName HEFT`, two `Actor` processes, and one `User` request over loopback TCP on dynamically selected ports with temporary TLS material, verifies the end-to-end DAG result, and tears down every child process.

### Local Demo

```bash
scripts/run_demo.sh --scheduler HEFT --actors 2
```

The demo uses the in-memory database and local processes without Docker. Set `--application` to select a seeded workload when needed.

## Multi-Host Edge-Fog-Cloud Deployment

The full three-site experiment campaigns run across 15-machine (14-Actor) and 25-host (24-Actor) Edge-Fog-Cloud continua comprising an 8-vCPU Cloud Master VM (also driving User sessions), 4 or 8 bare-metal Intel Xeon Gold 6254 Cloud Actors, 2 or 8 Fog VMs, and 8 ARM64 Raspberry Pi 4B/5B Edge boards with Linux `cgroup` v2 CPU/memory limits and optional `tc netem` WAN shaping (`12.5 ms` Native and `60 ms` WAN Cloud RTT). Start from `experiments/hosts/hosts.example.tsv` and `experiments/hosts/actors-3site.example.tsv`: copy them to local `.local.tsv` inventory files, replace the documentation addresses with reachable hosts, deploy with `experiments/hosts/deploy_cluster.sh`, and apply or clear WAN delay with `experiments/hosts/netem_wan.sh`. See `REPRODUCIBILITY.md` and `experiments/README.md` for the full hardware matrix, paper-to-artifact mapping, environment variables, and expected outputs.

### Optional Live LLM Advisor Trials

Cached and scripted reproduction requires no API key or network access. To run live `LLM` advisor repair trials against one or more OpenAI-compatible chat-completions endpoints on the calibrated 14-Actor three-site profile under cluster-size-invariant normalized load imbalance (`iota_elig`), export your API key environment variable(s) and invoke `e24_multi_llm_repair.py` via `uv run`:

```bash
export OPENAI_API_KEY="your-key"
export OPENAI_BASE_URL="https://api.deepseek.com"
uv run python experiments/fogbus6/e24_multi_llm_repair.py \
    --profile experiments/fogbus6/results/continuum_3site_profile.json \
    --imbalance-scale normalized \
    --live-model "deepseek:${OPENAI_BASE_URL}:deepseek-flash:OPENAI_API_KEY" \
    --out output/reproduce/e24_live.json
```

Pass `--live-model <label>:<base_url>:<model_id>:<api_key_env>` multiple times (or comma-separated) to benchmark multiple LLM families in one run, or omit `--profile` to evaluate against the 6-host emulated twin profile. Every returned proposal is certified by the Decision Certificate and repaired through the verifier loop before acceptance.

## Citation

```bibtex
@software{deng2026fogbus6,
  title   = {FogBus6: An Orchestration Framework for DAG Task Placement with Admission Control and Security Shielding in the Edge-Fog-Cloud Continuum},
  author  = {Deng, Qifan and Wang, Zhiyu and Buyya, Rajkumar},
  version = {1.0.0},
  url     = {https://github.com/Cloudslab/FogBus6},
  year    = {2026}
}
```

## License

Source code, container services, and experiment scripts in this repository are licensed under the Apache License, Version 2.0 (see `LICENSE`). Committed experiment envelopes and trace artifacts under `experiments/` are licensed under Creative Commons Attribution 4.0 International (`CC BY 4.0`, see `LICENSE-DATA`).
