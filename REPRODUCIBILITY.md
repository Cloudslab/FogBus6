# FogBus6 Artifact and Reproducibility Guide

This guide maps every quantitative claim in the FogBus6 software paper to its driver script, input dataset, and committed result envelope, and gives three verification tiers that range from a single laptop to a multi-site Edge-Fog-Cloud testbed.

The public repository root contains the runtime (`fogbus6_core/`, `containers/`), the reproduction entrypoint (`scripts/reproduce_paper.sh`), the single-machine functional benchmark (`scripts/local_continuum_benchmark.py`), the committed experiment suite (`experiments/`), and the offline tests (`tests/`, `experiments/tests/`).

## Hardware and Software Requirements

| Tier | Hardware | Software and Services | Run Command | Typical Time | External Access |
| :-- | :-- | :-- | :-- | :-- | :-- |
| Tier 1: offline laptop or VM | 2+ CPU cores, 4 GB RAM, 1 GB free disk | Python 3.11+, `uv`, Linux/macOS/Windows shell; `matplotlib` and `pytest` from `pyproject.toml`; no Docker, no database server | `uv sync --extra drl --extra experiments --dev` then `./scripts/reproduce_paper.sh --quick` | About 90 s after environment sync | None after dependency sync; no API key |
| Tier 2: local live multi-daemon continuum | Single Linux host, 4+ CPU cores, 8 GB RAM | Tier 1 environment plus `openssl`; loopback addresses `127.0.0.1`, `127.0.0.2`, and `127.0.0.3`; free ephemeral TCP ports; in-memory database (no MariaDB or Docker) | `./scripts/reproduce_paper.sh --local-continuum` | About 2 to 3 min including process startup and PramanaGate/SIEM imports | None; no API key |
| Tier 3: multi-site Edge-Fog-Cloud testbed | Cloud Master VM (8 vCPU, also driving User sessions) plus 4 (15-host primary) or 8 (25-host scale-out) bare-metal 4-core Cloud Actors, 2 or 8 Fog VMs (4 vCPU each at 200% quota), and 8 ARM64 Raspberry Pi 4B/5B Edge boards | Linux with `cgroup` v2 CPU quotas on Edge/Fog/Cloud actors, optional `tc netem` for 12.5 ms Native and 60 ms WAN Cloud RTTs, SSH/SOCKS5 or WireGuard/Tailscale overlay, `chrony` clock sync, `openssl`, Python environment on every host | Copy `experiments/hosts/hosts.example.tsv` and `actors-3site.example.tsv` to `.local.tsv`, deploy with `experiments/hosts/deploy_cluster.sh`, then run campaign drivers from `experiments/fogbus6/` | Hours for a full multi-regime campaign | SSH between hosts; optional live LLM endpoint keys |

Optional live LLM advisor trials require an OpenAI-compatible chat-completions endpoint. Export `OPENAI_API_KEY` and optionally `OPENAI_BASE_URL` (default `https://api.deepseek.com` for the `DeepSeekTransport` client in `fogbus6_core/intelligence/live_transport.py`) and pass the key variable name in `--live-model <label>:<base_url>:<model_id>:<api_key_env>` to `experiments/fogbus6/e24_multi_llm_repair.py`. Cached and scripted advisor runs, all Tier 1 checks, and the Tier 2 local daemon check need no API key or network access. API keys are read from the environment and are never written to output envelopes.

## Paper-to-Artifact Mapping Table

| Paper item | Reported quantity | Driver script(s) | Inputs and datasets | Committed envelope(s) under `experiments/fogbus6/results/` |
| :-- | :-- | :-- | :-- | :-- |
| Figure 2 (routing resolvability) | Placement range brackets over compute sizes and shapes, routing accuracy, profile sensitivity | `e3_crossover.py`; supporting `e9_routing_population.py`, `e15_bound_choice.py` | Twin synthesiser grid in `fogbus6_core/pramana/synthesizer.py`; calibrated profile `continuum_3site_profile.json` | `e3_crossover.json`; supporting `e9_routing_population.json`, `e15_bound_choice.json` |
| Figure 3 (continuum execution modes) | Cold-spawn and warm-pool wall time, active data-plane latency, per-request CPU and peak RSS, session-mode and wave-parallel fusion ablations | `e20_continuum_modes.py`; `e20_wave_and_session_ablation.py`; `e17_resources.py` | Nine live applications in `experiments/apps/catalog.json`; host inventory `experiments/hosts/actors-3site.example.tsv` | `e20_continuum_modes.json`; `e20_wave_and_session_ablation.json`; `e17_resources_off.json`, `e17_resources_enforce.json` |
| Figure 4 (concurrent load scaling and 24-Actor scale-out) | Clean-room persistent-session live throughput and P95 latency, single-gateway queue spillover, 50,000-request twin Poisson crossover and `iota_elig`, 24-Actor live concurrency and admission scaling | `e21_concurrent_load.py` (`--twin`, `--live`, `--merge`); `e26_scaleout_24actor.py` | Calibrated 14-Actor and 24-Actor continuum profiles; live fleet inventory; `CameraCapturePipeline6` and `SurveillanceCascade9` workloads | `e21_concurrent_load.json`, `e21_twin_mdd_sensitivity.json`, `e21_live_24actor.json`, `e26_scaleout_24actor.json` |
| Figure 5 (constraint shielding and dispatch security) | Eligible-host normalized load shielding validation, decomposed control-plane TOCTOU miss probability (`Delta t_ingest`, `Delta t_plan`, `Delta t_wire`), Darpan Physical Session validator head-to-head benchmark | `e23_live_security_ablation.py`; `e16_shield_cost.py` | Calibrated 14-Actor three-site profile and 6-host twin; MITRE ATT&CK, PHI residency, and wire-transit race scenarios; `fogbus6_core/security/precommit.py` and `TwinShield` | `e23_live_security_ablation.json`; `e16_shield_cost.json` |
| Figure 6 (schedulers and policy certification) | Multi-site 8-scheduler same-session latency (`Random`, `OHNSGA`, `OHNSGA-Masked`, `PPO`, `PPO-Warm`, `RoundRobin`, `HEFT`, `FogBus6`), 500-request vectorized-`HEFT` convergence and 25% host-drift adaptation (`TS-PPO`), decision cost, 3-family live LLM and mask-aware symbolic repair, stratified sampling cost | `e22_sota_schedulers.py`; `e18_decision_resources.py`; `e24_multi_llm_repair.py`; `e19_certificate_cost.py`; `statistical_analyses.py` | `experiments/apps/catalog.json`; calibrated 14-Actor and 6-host profiles; recorded live multi-LLM caches and scripted transcripts | `e22_sota_schedulers.json`, `e22_twin_convergence.json`, `e18_3site_decision_resources.json`, `e24_multi_llm_repair.json`, `e24_multi_llm_repair_6host.json`, `e19_3site_certificate_cost.json`, `statistical_analyses.json` |
| Figure 7 (public DAG trace benchmarks) | WfCommons/Pegasus normalized makespan, structural bypass latency, stratified vs. uniform `K=1,500` frontier validation, Alibaba v2018 P95 latency and `MDD` sensitivity | `e25_public_dag_traces.py` (`--quick` offline or full replay) | `experiments/fogbus6/data/public_traces/manifest.json`, `wfcommons_pegasus/` (15 workflows), `alibaba_v2018_dags.json` (600 DAGs); calibrated 14-Actor profile | `e25_public_dag_traces.json` |
| Table 2 (testbed and evaluated workloads) | Host roles, processors, quotas, memory, calibrated `mu` span, Native/WAN RTTs, per-vertex task tier masks | Host templates in `experiments/hosts/`; `experiments/apps/catalog.json`; `statistical_analyses.py` | `experiments/hosts/hosts.example.tsv`, `experiments/hosts/actors-3site.example.tsv`, `experiments/apps/catalog.json` | `hardware_inventory_3site.json`, `tailnet_3site_matrix.json`, `wan60_verify_3site.json`, `continuum_3site_profile.json`, `hardware_inventory_24actor.json`, `continuum_24actor_profile.json` |
| Table 3 (nine-way paired mechanism ablation with 95% bootstrap CIs and branching sensitivity) | Misaligned ranks, Cloud residency leaks, load-bound breaches, admitted attacks, median makespan and 95% bootstrap CIs across 9 arms on `WearableECG6` plus branching `MedicalStreamAnalytics8`/`VideoOcrPipeline6` and wrapped surrogate controls | `e23_live_security_ablation.py`; `statistical_analyses.py`; `surrogate_and_branching_ablation.py` | PHI-masked `WearableECG6` and branching DAGs on calibrated 14-Actor (`continuum_3site_profile.json`) and 6-host profiles; post-snapshot compromise injection | `e23_live_security_ablation.json`, `statistical_analyses.json`, `surrogate_and_branching_ablation.json` |
| Table 4 (six-host digital-twin objective audit and reward alignment) | `kappa`, `rho`, `Regret_1`, single-startup Amdahl/multiplicative placement range interval, resolvability and alignment verdicts for physical versus normalized shaped weights | `e2_objective.py`; `certificate_population.py`; local equivalent in `scripts/local_continuum_benchmark.py` Demo D | Twin synthesiser workloads and six-host continuum profile; `SHIPPED_REWARD_WEIGHTS` in `fogbus6_core/pramana/certificate.py` | `e2_objective.json`, `certificate_population.json`, `certificate_examples.json` |
| Sections 7.3 & 7.5 (synchronous admission stage, hysteresis, control-plane footprint, and 24-Actor scaling) | Gate, shield, revalidation, execution serialization, decision resource costs, hysteresis invariance, Master/Twin footprint, 5-seed twin spreads, and 6/14/24-Actor RCU fast-plane scaling | `e8_end_to_end.py`; `e18_decision_resources.py`; `e26_scaleout_24actor.py` | Six-host, 14-Actor, and 24-Actor continuum profiles; `experiments/apps/catalog.json` | `e8_end_to_end.json`, `e18_3site_decision_resources.json`, `e26_scaleout_24actor.json`, `protocol_sensitivity_audits.json`, `multiseed_twin_sweeps.json` |

Table 1 of the paper is a qualitative capability comparison across related systems and has no runtime result envelope.

## Multi-Scale Digital Twin Profiles

The evaluation pairs two complementary digital-twin scales across the experiment drivers:

1. **Canonical 6-Host Twin (`ContinuumProfile.emulated()`, `3 tiers x 2 actors`, `30` directed links):**
   - **Exact ground-truth full-space enumeration:** Evaluates all `6^6 = 46,656` placements on `VideoOcrPipeline6` and `4^7 x 6 = 98,304` placements on `MedicalStreamAnalytics8` in `~32 ms`, providing zero-sampling-error objective audits in Table 4 and verifying `0.0%` frontier gap for `K = 1,500` stratified sampling in Fig. 6d where `14^6 = 7.53M` and `14^8 = 1.48B` explode combinatorially.
   - **Canonical monotonic compute hierarchy (`mu = 1.0 : 2.5 : 6.0`, `h = 6.0x`):** Complements the physical three-site cluster where Fog EPYC single-core speed (`mu ~ 1.00`) exceeds bare-metal Cloud Xeon nodes (`mu ~ 0.80-0.89`).
   - **Minimal non-degenerate symmetric topology (`>= 2` hosts/tier):** Preserves intra-tier parallelism, single-host compromise failover, and non-trivial eligible-host imbalance (`N_eff >= 2`) under single-tier residency masks.
   - **Zero-Docker / zero-external-service Tier-1 verification and scale anchoring:** Drives the ~90-second single-machine benchmark (`scripts/local_continuum_benchmark.py`) and forms the lower anchor of the `N = 6 -> 14 -> 24` scale-invariance sweep.
2. **Fleet-Calibrated 14-Actor (`15-Host`) and 24-Actor (`25-Host`) Twins (`continuum_3site_profile.json`, `continuum_24actor_profile.json`):**
   - Mirror the measured per-host service rates, kernel `cgroup` v2 quotas, and all `N(N-1)` directed peer RTTs of the three-site physical continuum for 50,000-arrival Poisson burst spillover, TOCTOU race and 9-way security ablations, 500-request host-drift adaptation, and 615-workflow WfCommons / Alibaba v2018 trace replay.

### Datasets and Committed Results

- `experiments/apps/catalog.json` defines the application catalogue rows: stage names, work kinds, declared compute milliseconds, payload bytes, classes, and allowed tiers. `CATALOG.md` and `PROVENANCE.md` document row provenance and measurement method.
- `experiments/fogbus6/data/public_traces/` contains `manifest.json` with byte counts and SHA-256 digests, 15 WfCommons/Pegasus scientific workflow DAGs under `wfcommons_pegasus/`, and 600 Alibaba Cluster Trace v2018 bursty production DAGs in `alibaba_v2018_dags.json`.
- `experiments/fogbus6/results/` contains the committed JSON envelopes summarised in the mapping table, plus `continuum_3site_profile.json` (calibrated host rates, link latencies and bandwidths consumed by the twin) and supporting calibration envelopes referenced by the paper checks.
- `scripts/local_continuum_benchmark.py` writes its machine-readable summary to `output/local_continuum_summary.json` by default; `scripts/reproduce_paper.sh` places its outputs under `output/reproduce/` and vector figures under `output/figures/`.

## Expected Outputs and Consistency Notes

### Deterministic and Cached Results

The following artefacts are deterministic given the pinned Python environment (`uv.lock`) and committed data:

- Twin evaluations in `e3_crossover.py`, `e16_shield_cost.py`, `e21_concurrent_load.py --twin`, `e22_sota_schedulers.py --twin`, and `e23_live_security_ablation.py --twin` reproduce the same verdicts and numerical values as the committed envelopes, subject only to floating-point library rounding.
- Public trace replay in `e25_public_dag_traces.py --quick` reads the committed trace bundle and calibrated profile and produces deterministic replay decisions and structural metrics over its quick trace subset.
- Cached and scripted LLM repair in `e24_multi_llm_repair.py` runs without network access; the cached transcript replay is reported as bit-exact by its own integrity check.
- `scripts/local_continuum_benchmark.py` Demos A, B, and D are deterministic on any local workstation: idle low-gain DAGs fuse (`g < MDD`), Fog queue growth produces the distributed spillover, PHI tasks stay off Cloud with zero empty-host stalls, the certificate rejects shipped shaped weights, and the verifier loop certifies the scripted and symbolic proposals under normalized `iota_elig` with bit-exact cached replay (multi-step repair trajectories across 20 intents are benchmarked in `e24_multi_llm_repair.py`).
- `experiments/fogbus6/make_paper_figures.py --out-dir output/figures` regenerates all six vector PDFs from the committed envelopes. PDF file bytes can differ across matplotlib versions, while the plotted values remain those in the JSON envelopes.

`scripts/reproduce_paper.sh --quick` re-runs unit tests, the in-process benchmark, the committed-envelope verifier (when `experiments/fogbus6/verify_results.py` is present), fast deterministic drivers into `output/reproduce/`, and figure generation into `output/figures/`.

### Hardware-Dependent Live Measurements

Live wall-clock, CPU, memory, latency, and microsecond measurements depend on the host hardware, kernel, and current load:

- `e17_resources.py` (cgroup CPU seconds and peak RSS), `e18_decision_resources.py` (decision wall/CPU/RSS), and `e19_certificate_cost.py` (certificate wall/CPU/RSS) report resource consumption on the host that runs them.
- `e20_continuum_modes.py`, `e21_concurrent_load.py --live`, `e22_sota_schedulers.py --live`, and `e23_live_security_ablation.py --live` require the Tier 3 testbed and report deployment-specific millisecond latencies.
- `scripts/local_continuum_benchmark.py` Demo C reports measured dispatch-time check latency in microseconds on the local CPU. Absolute values differ from the paper's fleet numbers, while the expected invariants hold: 100 percent blocking of post-snapshot quarantine, risk, unsigned-image, departed-host, stale-feed, and missing-feed cases, 100 percent admission of clean controls, and a sub-millisecond gate cost.

Across hardware, the structural findings are preserved: fused execution wins on low-gain workloads at idle, Fog queueing triggers distributed spillover once the mode gain clears `MDD`, PHI and residency masks produce zero Cloud leaks and zero empty-host stalls, dispatch-time revalidation blocks every post-snapshot attack, and the certificate and verifier accept pure physical or repaired specifications while rejecting misaligned shaped weights. The local live-daemon check in Tier 2 additionally verifies one end-to-end `NaiveFormulaSerialized` DAG request over loopback TCP under the `HEFT` scheduler with temporary TLS certificates and automatic child-process teardown; success is `finalResult = 7.5933` for inputs `1, 2, 3`, `Effective scheduler: HEFT`, two registered actors, and `cleanup_reaped: true` in `output/reproduce/local_continuum_live_summary.json`.

### Interpreting Differences

If a local measurement differs from a committed paper envelope, check the hardware class and provenance first. Deterministic twin and replay envelopes should pass `verify_results.py` unchanged. Live latencies, microsecond checks, and resource costs are expected to scale with local CPU, memory bandwidth, cgroup quotas, link shaping, and background load. The paper's live throughput and tail-latency claims are properties of the three-site testbed described in Tier 3; independent workstation hardware is expected to preserve relative ordering and zero-violation invariants rather than reproduce absolute milliseconds or microseconds.

## Complete DAG Workload Topology, Per-Vertex Compute, Payload & Residency Specification

The machine-readable catalog of all 15 DAG workloads (the 3 regime anchors `W1` to `W3` and 12 continuum and live application graphs) is committed at `experiments/fogbus6/results/workload_catalog_15dags.json` and generated deterministically from `fogbus6_core/continuum/` (`workloads.py`, `applications.py`, `catalogue.py`) together with the actor pre-fusion RSS table (`ESTIMATED_FUSED_RSS_MB`, `DEFAULT_FUSED_RSS_MB = 160.0 MB`, `FUSED_RSS_SAFETY_FACTOR = 1.15`) in `containers/actor/sources/utils/actor/messageHandler/handler.py` and `containers/taskExecutor/sources/utils/taskExecutor/tasks/fusedApplications.py`.

| ID | Name | $|V|/|E|$ | Total Work (ms) | Tier Constraints (`class: tiers`) | Topological Vertices (`name: work_ms [class]`) | Directed Edges (`u -> v: bytes`) |
| :-- | :-- | :-- | --: | :-- | :-- | :-- |
| `W1` | `MicroTelemetry4` | 4/3 | 0.03 | `telemetry`: `edge/fog/cloud` | `telemetry_capture`: 0.008 (`telemetry`), `telemetry_parse`: 0.008 (`telemetry`), `telemetry_validate`: 0.008 (`telemetry`), `telemetry_forward`: 0.008 (`telemetry`) | `telemetry_capture->telemetry_parse`: 256, `telemetry_parse->telemetry_validate`: 256, `telemetry_validate->telemetry_forward`: 256 |
| `S08` | `SurveillanceCascade9` | 9/9 | 113.44 | `raw_video`: `edge/fog`, `derived_video`: `edge/fog`, `alert`: `edge/fog/cloud` | `capture`: 2.351 (`raw_video`), `downscale`: 8.343 (`raw_video`), `motion_gate`: 0.206 (`raw_video`), `detect`: 63.195 (`raw_video`), `scene_stats`: 0.757 (`raw_video`), `nms`: 0.962 (`raw_video`), `track`: 31.096 (`derived_video`), `classify`: 6.528 (`derived_video`), `alert`: 0.002 (`alert`) | `capture->downscale`: 3110400, `downscale->motion_gate`: 388800, `motion_gate->detect`: 388800, `motion_gate->scene_stats`: 388800, `detect->nms`: 65536, `nms->track`: 65536, `scene_stats->track`: 8192, `track->classify`: 16384, `classify->alert`: 4096 |
| `S09` | `CameraCapturePipeline6` | 6/5 | 38.11 | `raw_frame`: `edge/fog`, `processed`: `edge/fog/cloud` | `capture`: 0.93 (`raw_frame`), `demosaic`: 12.023 (`raw_frame`), `denoise`: 17.289 (`raw_frame`), `tone_map`: 3.906 (`processed`), `encode`: 3.736 (`processed`), `store`: 0.229 (`processed`) | `capture->demosaic`: 12000000, `demosaic->denoise`: 12000000, `denoise->tone_map`: 12000000, `tone_map->encode`: 6000000, `encode->store`: 2000000 |
| `S10` | `SplitInference5` | 5/4 | 73.53 | `raw_sensor`: `edge/fog`, `derived`: `edge/fog/cloud` | `ingest`: 0.431 (`raw_sensor`), `encode`: 20.064 (`raw_sensor`), `cross`: 0.227 (`derived`), `infer`: 50.758 (`derived`), `decode`: 2.049 (`derived`) | `ingest->encode`: 802816, `encode->cross`: 802816, `cross->infer`: 802816, `infer->decode`: 4096 |
| `S15` | `CloudGameLoop6` | 6/5 | 62.76 | `session`: `edge/fog`, `frame`: `edge/fog/cloud` | `input`: 0.356 (`session`), `render`: 39.722 (`session`), `encode`: 20.594 (`session`), `packetise`: 1.635 (`frame`), `stream`: 0.212 (`frame`), `ack`: 0.238 (`frame`) | `input->render`: 65536, `render->encode`: 8000000, `encode->packetise`: 2000000, `packetise->stream`: 1500000, `stream->ack`: 1500000 |
| `S41` | `WearableECG6` | 6/5 | 30.06 | `phi`: `edge/fog`, `alert`: `edge/fog/cloud` | `read`: 0.227 (`phi`), `filter`: 2 (`phi`), `features`: 2.736 (`phi`), `classify`: 24.007 (`phi`), `summarize`: 0.823 (`phi`), `alert`: 0.267 (`alert`) | `read->filter`: 40960, `filter->features`: 40960, `features->classify`: 8192, `classify->summarize`: 1024, `summarize->alert`: 512 |
| `S46` | `UAVSurveyFlight6` | 6/5 | 123.34 | `raw_imagery`: `edge/fog`, `processed`: `edge/fog/cloud`, `product`: `edge/fog/cloud` | `capture_tile`: 0.542 (`raw_imagery`), `geotag`: 2.43 (`raw_imagery`), `stitch`: 86.772 (`processed`), `orthomosaic`: 29.258 (`processed`), `index`: 3.925 (`product`), `publish`: 0.417 (`product`) | `capture_tile->geotag`: 6000000, `geotag->stitch`: 6000000, `stitch->orthomosaic`: 6000000, `orthomosaic->index`: 4000000, `index->publish`: 262144 |
| `S47` | `SurtracTraffic5` | 5/4 | 113.66 | `roadside`: `edge/fog`, `control`: `edge/fog/cloud` | `sense`: 29.053 (`roadside`), `predict`: 36.765 (`roadside`), `schedule`: 37.332 (`roadside`), `plan`: 9.771 (`control`), `dispatch`: 0.734 (`control`) | `sense->predict`: 32768, `predict->schedule`: 8192, `schedule->plan`: 4096, `plan->dispatch`: 1024 |
| `S50` | `DeFogTrafficONNX5` | 5/4 | 52.11 | `raw_video`: `edge/fog`, `features`: `edge/fog/cloud`, `alert`: `edge/fog/cloud` | `S50_decode_frame`: 1.05 (`raw_video`), `S50_letterbox_blob`: 0.85 (`raw_video`), `S50_onnx_infer`: 50.05 (`features`), `S50_nms_associate`: 0.15 (`features`), `S50_emit_alert`: 0.01 (`alert`) | `S50_decode_frame->S50_letterbox_blob`: 921600, `S50_letterbox_blob->S50_onnx_infer`: 3010560, `S50_onnx_infer->S50_nms_associate`: 20000, `S50_nms_associate->S50_emit_alert`: 2048 |
| `S51` | `PhysioNetMITBIH6` | 6/5 | 20.18 | `phi`: `edge/fog`, `alert`: `edge/fog/cloud` | `S51_decode_mit212`: 0.16 (`phi`), `S51_bandpass_qrs`: 3.6 (`phi`), `S51_rpeak_segment`: 0.24 (`phi`), `S51_hrv_morphology`: 15.9 (`phi`), `S51_arrhythmia_score`: 0.27 (`phi`), `S51_clinical_alert`: 0.01 (`alert`) | `S51_decode_mit212->S51_bandpass_qrs`: 576000, `S51_bandpass_qrs->S51_rpeak_segment`: 576000, `S51_rpeak_segment->S51_hrv_morphology`: 354240, `S51_hrv_morphology->S51_arrhythmia_score`: 48000, `S51_arrhythmia_score->S51_clinical_alert`: 1024 |
| `W2` | `VideoOcrPipeline6` | 6/6 | 800.00 | `ingest`: `edge/fog/cloud`, `perception`: `edge/fog/cloud`, `fusion`: `edge/fog/cloud`, `dispatch`: `edge/fog/cloud` | `video_ingest`: 40 (`ingest`), `frame_decode`: 180 (`perception`), `object_detect`: 250 (`perception`), `ocr_infer`: 220 (`perception`), `result_fusion`: 65 (`fusion`), `alert_dispatch`: 45 (`dispatch`) | `video_ingest->frame_decode`: 2000000, `frame_decode->object_detect`: 1500000, `frame_decode->ocr_infer`: 800000, `object_detect->result_fusion`: 256000, `ocr_infer->result_fusion`: 131072, `result_fusion->alert_dispatch`: 51200 |
| `W3` | `MedicalStreamAnalytics8` | 8/9 | 650.00 | `phi_raw`: `edge/fog`, `phi_derived`: `edge/fog`, `deidentified`: `edge/fog/cloud` | `ingest_vitals`: 30 (`phi_raw`), `parse_vitals`: 60 (`phi_raw`), `parse_labs`: 75 (`phi_raw`), `parse_imaging`: 90 (`phi_raw`), `vitals_anomaly`: 120 (`phi_derived`), `lab_risk_score`: 150 (`phi_derived`), `deidentify_phi`: 80 (`phi_derived`), `stream_aggregate`: 45 (`deidentified`) | `ingest_vitals->parse_vitals`: 25600, `ingest_vitals->parse_labs`: 40960, `ingest_vitals->parse_imaging`: 1048576, `parse_vitals->vitals_anomaly`: 204800, `parse_labs->lab_risk_score`: 51200, `parse_imaging->deidentify_phi`: 2097152, `vitals_anomaly->stream_aggregate`: 12288, `lab_risk_score->stream_aggregate`: 20480, `deidentify_phi->stream_aggregate`: 26624 |
| `S19` | `BlobAudit5` | 5/4 | 15.74 | `public`: `edge/fog/cloud` | `ingest`: 0.239 (`public`), `digest`: 1.686 (`public`), `parse`: 11.636 (`public`), `filter`: 1.995 (`public`), `seal`: 0.183 (`public`) | `ingest->digest`: 5242880, `digest->parse`: 5242880, `parse->filter`: 2097152, `filter->seal`: 209715 |
| `S36` | `FedAvgRound8` | 8/7 | 209.72 | `client_update`: `edge/fog`, `model`: `edge/fog/cloud` | `client_a`: 32.947 (`client_update`), `client_b`: 33.019 (`client_update`), `client_c`: 33.005 (`client_update`), `client_d`: 33.845 (`client_update`), `client_e`: 33.246 (`client_update`), `client_f`: 33.018 (`client_update`), `aggregate`: 10.219 (`model`), `publish`: 0.426 (`model`) | `client_a->aggregate`: 4194304, `client_b->aggregate`: 4194304, `client_c->aggregate`: 4194304, `client_d->aggregate`: 4194304, `client_e->aggregate`: 4194304, `client_f->aggregate`: 4194304, `aggregate->publish`: 4096 |
| `S33` | `ParallelWide8` | 8/0 | 5600.00 | `public`: `edge/fog/cloud` | `branch_a`: 700 (`public`), `branch_b`: 700 (`public`), `branch_c`: 700 (`public`), `branch_d`: 700 (`public`), `branch_e`: 700 (`public`), `branch_f`: 700 (`public`), `branch_g`: 700 (`public`), `branch_h`: 700 (`public`) | none (independent fan-out) |

### Topological Depth, Parallel Width, Residency Summary, and Peak Fused RSS Budgets

Before launching a fused single-container executor, each Actor enforces the pre-fusion `memory.max` guard `memory_max_mb >= max(estimated_fused_rss_mb * 1.15, token.max_fused_rss_mb)` (`containers/actor/sources/utils/actor/messageHandler/handler.py` and `fogbus6_core/security/precommit.py`). All 15 workloads fit comfortably inside the smallest Edge node's `1.8 GiB` (`1,843.2 MB`) RAM envelope (highest required budget is `276.00 MB` for `DeFogTrafficONNX5`).

| ID | Name | Shape | Depth / Max Width | Critical Path (ms) | Residency Mask | Single-Host $N_1$ Tiers | Est. Fused RSS (MB) | Required `memory.max` (`1.15x`, MB) | Live Cluster Warm Fused / Dist. Peak RSS Sum (MB) |
| :-- | :-- | :-- | :-- | --: | :-- | :-- | --: | --: | --: |
| `W1` | `MicroTelemetry4` | `serial` | 4 / 1 | 0.03 | `4 All` | `edge/fog/cloud` | 160.0 (default) | 184.00 | twin / micro anchor |
| `S08` | `SurveillanceCascade9` | `layered` | 8 / 2 | 112.68 | `8 E/F, 1 All` | `edge/fog` | 215.0 | 247.25 | 1,105.87 / 2,446.01 |
| `S09` | `CameraCapturePipeline6` | `serial` | 6 / 1 | 38.11 | `3 E/F, 3 All` | `edge/fog` | 185.0 | 212.75 | 1,154.85 / 3,721.03 |
| `S10` | `SplitInference5` | `serial` | 5 / 1 | 73.53 | `2 E/F, 3 All` | `edge/fog` | 170.0 | 195.50 | 1,255.43 / 3,266.29 |
| `S15` | `CloudGameLoop6` | `serial` | 6 / 1 | 62.76 | `3 E/F, 3 All` | `edge/fog` | 175.0 | 201.25 | 1,355.28 / 3,502.63 |
| `S41` | `WearableECG6` | `serial` | 6 / 1 | 30.06 | `5 E/F, 1 All` | `edge/fog` | 160.0 | 184.00 | 1,440.31 / 3,937.00 |
| `S46` | `UAVSurveyFlight6` | `serial` | 6 / 1 | 123.34 | `2 E/F, 4 All` | `edge/fog` | 180.0 | 207.00 | 1,570.75 / 3,368.42 |
| `S47` | `SurtracTraffic5` | `serial` | 5 / 1 | 113.66 | `3 E/F, 2 All` | `edge/fog` | 165.0 | 189.75 | 1,638.01 / 2,854.17 |
| `S50` | `DeFogTrafficONNX5` | `serial` | 5 / 1 | 52.11 | `2 E/F, 3 All` | `edge/fog` | 240.0 | 276.00 | 1,741.88 / 3,625.92 |
| `S51` | `PhysioNetMITBIH6` | `serial` | 6 / 1 | 20.18 | `5 E/F, 1 All` | `edge/fog` | 160.0 | 184.00 | 1,636.02 / 3,705.61 |
| `W2` | `VideoOcrPipeline6` | `diamond` | 5 / 2 | 580.00 | `6 All` | `edge/fog/cloud` | 184.0 | 211.60 | twin anchor |
| `W3` | `MedicalStreamAnalytics8` | `fork_join` | 4 / 3 | 300.00 | `7 E/F, 1 All` | `edge/fog` | 186.0 | 213.90 | twin anchor |
| `S19` | `BlobAudit5` | `serial` | 5 / 1 | 15.74 | `5 All` | `edge/fog/cloud` | 168.0 | 193.20 | twin continuum |
| `S36` | `FedAvgRound8` | `fork_join` | 3 / 6 | 44.49 | `6 E/F, 2 All` | `edge/fog` | 182.0 | 209.30 | twin continuum |
| `S33` | `ParallelWide8` | `fan_out` | 1 / 8 | 700.00 | `8 All` | `edge/fog/cloud` | 188.0 | 216.20 | twin continuum |

## Step-Wise RL Reward Decomposition, 30-Feature Observation Schema, 6-Feature EMA Learner & PPO Hyperparameters

### Episode and Step-Wise Reward Construction

In the deployed Master DRL runtime (`containers/master/sources/sec_conec_drl/reward.py`, `feedback.py`, and `algorithms.py`), a DAG placement episode proceeds sequentially over tasks in stable topological order $t = 0, \dots, |V|-1$. Step-wise rewards are zero on intermediate placement steps ($r_t = 0$ for $t < |V|-1$) and assign the realized request reward at completion ($r_{|V|-1} = R$), propagated backward via Generalized Advantage Estimation (GAE) with $\gamma = 0.99$ and $\lambda_{\text{GAE}} = 0.95$.

Given realized end-to-end response time $T_{\text{resp}}$ (ms), aggregate task processing time $T_{\text{proc}}$ (ms), critical-path network wait $T_{\text{net}} = \max(0, T_{\text{resp}} - T_{\text{crit}})$ (ms), and time scale $\tau = 1{,}000.0\text{ ms}$, the physical cost is:

$$C_{\text{phys}} = w_r \ln\!\left(1 + \frac{T_{\text{resp}}}{\tau}\right) + w_p \ln\!\left(1 + \frac{T_{\text{proc}}}{\tau}\right) + w_n \ln\!\left(1 + \frac{T_{\text{net}}}{\tau}\right)$$

with defaults $(w_r, w_p, w_n) = (1.0, 0.15, 0.20)$. Two shaping modes are supported:

- **Penalty mode (`reward_shaping_mode = "penalty"`, shipped ReinFog baseline):** adds $C_{\text{shape}} = w_i \cdot \text{CoV}(L_{\text{actor}}) + w_o \cdot \rho_{\text{overload}}$ with $(w_i, w_o) = (0.25, 0.50)$, where $\text{CoV}(L_{\text{actor}})$ is the population coefficient of variation of per-Actor runtime processing totals and $\rho_{\text{overload}} = |H_{\text{overloaded}}| / |H|$ counts actors whose CPU or memory utilization meets or exceeds `0.99`.
- **Constraint / certified-physical mode (`reward_shaping_mode = "constraint"` or `PPOWarm`):** removes shaping terms from the reward ($C_{\text{shape}} = 0$, guaranteeing $\kappa = 0$) and enforces the load bound on the action mask (`reward_shaping_epsilon = 0.35`, `constraint_admissible` in `features.py`).

Terminal reward is clipped to $[-10.0, 10.0]$:

$$R = \operatorname{clip}\!\left(b_{\text{succ}} - (C_{\text{phys}} + C_{\text{shape}}) - \mathbb{1}[\neg\text{success}]\, p_{\text{fail}},\; -10.0,\; 10.0\right)$$

with $b_{\text{succ}} = 1.0$ and $p_{\text{fail}} = 5.0$.

### 30-Feature Variable-Actor Observation Schema

Extracted per topological placement step by `PlacementFeatureBuilder.observe()` (`containers/master/sources/sec_conec_drl/features.py`, named in `metadata.py`):

| Group (Dim) | Feature Index & Name | Formula / Normalization |
| :-- | :-- | :-- |
| Per-Actor (`12`) | 0. `log2_cpu_cores_norm` | $\operatorname{clip}(\log_2(\max(1, \text{cores}_h)) / 6.0,\; 0, 1)$ |
| Per-Actor (`12`) | 1. `cpu_frequency_norm` | $\operatorname{clip}(f_h / 5000.0,\; 0, 1)$ ($f_h$ in MHz, default `2400.0`) |
| Per-Actor (`12`) | 2. `cpu_utilization` | $\operatorname{clip}(u^{\text{cpu}}_h,\; 0, 1)$ |
| Per-Actor (`12`) | 3. `log2_memory_max_norm` | $\operatorname{clip}(\log_2(\max(1, M^{\max}_h)) / 40.0,\; 0, 1)$ ($M^{\max}_h$ in bytes) |
| Per-Actor (`12`) | 4. `memory_utilization` | $\operatorname{clip}(u^{\text{mem}}_h,\; 0, 1)$ |
| Per-Actor (`12`) | 5. `running_containers_norm` | $\operatorname{clip}(c^{\text{run}}_h / 32.0,\; 0, 1)$ |
| Per-Actor (`12`) | 6. `image_available` | $1.0$ if required task container image is present on $h$, else $0.0$ |
| Per-Actor (`12`) | 7. `assigned_task_ratio` | $n^{\text{assigned}}_h / |V|$ |
| Per-Actor (`12`) | 8. `projected_load` | $\operatorname{clip}(\max(u^{\text{cpu}}_h, u^{\text{mem}}_h) + 0.5 \cdot (n^{\text{assigned}}_h / |V|),\; 0, 2)$ |
| Per-Actor (`12`) | 9. `local_parent_ratio` | Fraction of placed parents already assigned to $h$ (`1.0` if no parents) |
| Per-Actor (`12`) | 10. `avg_parent_latency_norm` | $\operatorname{clip}(\bar{\ell}_{\text{parent} \to h} / 1000.0,\; 0, 1)$ (ms) |
| Per-Actor (`12`) | 11. `processing_estimate_norm` | $\operatorname{clip}(\hat{t}_{\text{proc}}(u, h) / 5000.0,\; 0, 1)$ (capacity-scaled ms) |
| Per-Task (`10`) | 0. `step_progress` | $t / |V|$ |
| Per-Task (`10`) | 1. `parent_ratio` | $|\text{parents}(u)| / |V|$ |
| Per-Task (`10`) | 2. `child_ratio` | $|\text{children}(u)| / |V|$ |
| Per-Task (`10`) | 3. `is_entry_task` | $1.0$ if $|\text{parents}(u)| = 0$, else $0.0$ |
| Per-Task (`10`) | 4. `is_exit_task` | $1.0$ if $|\text{children}(u)| = 0$, else $0.0$ |
| Per-Task (`10`) | 5. `entry_task_ratio` | $|V_{\text{entry}}| / |V|$ |
| Per-Task (`10`) | 6. `task_hash_sin` | $\sin(2\pi \cdot \text{SHA256}_{0:4}(u) / (2^{32}-1))$ |
| Per-Task (`10`) | 7. `task_hash_cos` | $\cos(2\pi \cdot \text{SHA256}_{0:4}(u) / (2^{32}-1))$ |
| Per-Task (`10`) | 8. `mean_actor_proc_norm` | Mean across actors of feature 11 (`processing_estimate_norm`) |
| Per-Task (`10`) | 9. `max_actor_proc_norm` | Max across actors of feature 11 (`processing_estimate_norm`) |
| Global (`8`) | 0. `actor_count_norm` | $\operatorname{clip}(|H| / 32.0,\; 0, 1)$ |
| Global (`8`) | 1. `task_count_norm` | $\operatorname{clip}(|V| / 128.0,\; 0, 1)$ |
| Global (`8`) | 2. `step_progress` | $t / |V|$ |
| Global (`8`) | 3. `mean_cpu_utilization` | Mean of `cpu_utilization` across actors |
| Global (`8`) | 4. `max_cpu_utilization` | Max of `cpu_utilization` across actors |
| Global (`8`) | 5. `mean_memory_utilization` | Mean of `memory_utilization` across actors |
| Global (`8`) | 6. `max_memory_utilization` | Max of `memory_utilization` across actors |
| Global (`8`) | 7. `placed_task_ratio` | $\sum_h n^{\text{assigned}}_h / |V|$ |

### Neural Architecture, PPO Hyperparameters, and Warm-Start Protocol

`ActorCriticNetwork` (`containers/master/sources/sec_conec_drl/models.py`, `119,554` trainable parameters at `hidden_dim = 128`, `Tanh` activations) encodes each Actor (`12 -> 128 -> 128`), current Task (`10 -> 128`), and Global state (`8 -> 128`), concatenates them into a `384`-dimensional representation per actor, scores actions via `policy_head` (`384 -> 128 -> 1`) with invalid-action logit masking `logits.masked_fill(~action_mask, -1e9)`, and evaluates state values via mean-pooled actor embeddings passed through `value_head` (`384 -> 128 -> 1`). Action sampling blends policy logits with a decaying cold-start heuristic prior: $\text{Categorical}(\text{logits} = (\ell_{\theta} + w_{\text{heur}} \ell_{\text{heur}}) / T_{\text{act}})$, where $\ell_{\text{heur}}(h) = 2(1 - u^{\text{cpu}}_h) + 2(1 - u^{\text{mem}}_h) + 1.5 \cdot \text{local\_parent}_h - \text{assigned\_ratio}_h - \min(2, \bar{\ell}_h / 250) - \min(2, \hat{t}_{\text{proc}}(u, h) / 1000)$.

| Parameter | Deployed Live `PPO` / `PPOWarm` (`sec_conec_drl`) | Twin 500-Request Convergence Learner (`_ClippedPPOTwinAgent`, `e22_sota_schedulers.py`) |
| :-- | :-- | :-- |
| Policy representation | 3-tower `ActorCriticNetwork` (`119,554` params, `hidden_dim = 128`, `Tanh`) | Linear softmax policy (`6` features + per-host bias) + linear critic |
| Optimizer | `Adam`, `lr = 3e-4`, `max_grad_norm = 0.5` | `Adam`, `lr = 0.05`, $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$, grad clip `[-2, 2]` |
| PPO / GAE | `clip_ratio = 0.2`, `gamma = 0.99`, `gae_lambda = 0.95` | `clip_ratio = 0.2`, `gamma = 0.99`, `gae_lambda = 0.95` |
| Loss coefficients | `entropy_coef = 0.01`, `value_coef = 0.5` | `entropy_coef = 0.025`, critic step `0.5 * (ret - v_pred)` |
| Batch & epochs | `batch_episodes = 4`, `update_epochs = 4`, `batch_mode = "episodes"` | `batch_episodes = 4`, `update_epochs = 4`, parameter clips `w in [-3.5, 3.5]`, `b in [-1.5, 1.5]` |
| Advantage normalization | `True` (`(a - mean) / (std + 1e-8)`) | `True` (`(a - mean) / (std + 1e-8)`) |
| Heuristic prior decay | `4.0 -> 0.15` linearly over `250` episodes (`action_temperature = 1.0`) | `2.5 -> 0.10` over `200` episodes (`TS-PPO` / `PPOWarm`); `0.5 -> 0.05` (`PPO`) |
| Warm-start pre-training | `FB6_PPO_WARM_EPISODES = 250` twin episodes over 4 archetypes (`seed = 7 + 601`), zero shaping, Stage 1 mask | `250` twin episodes on `S46` (`seed = 42`, certified physical, Stage 1 mask); eval seeds `PPO = 21`, `TS-PPO = 31`, `PPOWarm = 41` |

### 6-Feature Causal-Rate EMA Online Learner (500-Request Convergence & Host-Drift Study)

In `experiments/fogbus6/e22_sota_schedulers.py` (`_ClippedPPOTwinAgent`), the 500-request convergence and 25% host-drift study (`fog1`/`cloud3` or fastest/cloud host rate scaled by `0.75`) maintains a causal per-host service-rate estimate $\hat{\mu}_h$ updated strictly after each task executes from realized task compute duration $d^{\text{real}}_u$:

$$\hat{\mu}_h \leftarrow (1 - \alpha)\,\hat{\mu}_h + \alpha\,\frac{w_u}{d^{\text{real}}_u}, \qquad \alpha = 0.08.$$

At each topological placement step for task $u$ on host $h$, the 6-element actor feature vector $\phi(u, h) \in \mathbb{R}^6$ and heuristic prior logit $\ell_{\text{heur}}(u, h)$ are:

$$\phi(u, h) = \left[\frac{\hat{\mu}_h}{\max_j \hat{\mu}_j},\; -\min\!\left(4.0,\; \frac{q_h + A_h + w_u}{150.0 \cdot \max(0.05, \hat{\mu}_h)}\right),\; \text{local\_parent}(u, h),\; -\min\!\left(2.0,\; \frac{\bar{\ell}_{\text{hop}}(u, h)}{30.0}\right),\; -\frac{n^{\text{assigned}}_h}{|V|},\; 1.0\right]$$

$$\ell_{\text{heur}}(u, h) = 2.0\,\phi_0 + 0.4\,\phi_1 + 1.5\,\phi_2 + 0.4\,\phi_3,$$

where $q_h$ is host queue backlog (ms), $A_h$ is already assigned task work on $h$ (ms), and $\bar{\ell}_{\text{hop}}$ is mean parent-to-$h$ link latency (ms). Invalid actions outside Stage 1 (and Stage 2 `TwinShield` for `TS-PPO`) receive `-1e9` logits before masked softmax.

## Mask-Aware Nelder-Mead Symbolic Auto-Tuner Objective, Penalty Weights & Bounds

Both deterministic symbolic advisors live in `fogbus6_core/intelligence/symbolic_advisor.py` (zero RNG, zero network calls):

- **Baseline `SymbolicAutoTunerPlugin` (`TunerSettings`):** proposes pure-physical defaults (`weights_physical = {response: 1.0, processing: 0.15, network: 0.20}`, `weights_shaping = {}`, `epsilon_sec = 0.25`, `epsilon_load = 0.35`) and repairs in fixed coordinate notches (`shaping_decay = 0.0` removes all shaping when $\kappa > 1.0$ or $\rho < 0.90$; `epsilon_load += 0.15` up to `epsilon_ceiling = 0.95` when `shield_yield < 0.95`; declines unrepairable separability failures).
- **Upgraded `MaskAwareSymbolicAutoTunerPlugin`:** parses residency masks (`tier_mask`), security budgets (`epsilon_sec`), load caps (`epsilon_load`), SLO scale (`time_scale_ms`), and preference tags from natural-language intent, then optimizes the 8-dimensional control vector $x = (w_r, w_p, w_n, w_i, w_o, \log_{10}\tau, \varepsilon_{\text{load}}, \theta_q)$ via a two-stage deterministic search.

### Box Projection Bounds and Initial Simplex Step Vector

| Dim | Variable | Box Bounds `[low, high]` | Fidelity Weight $s_i$ | Nelder-Mead Initial Step $\Delta_i$ |
| --: | :-- | :-- | --: | --: |
| 0 | $w_r$ (`response`) | `[0.25, 2.0]` | `1.0` | `0.12` |
| 1 | $w_p$ (`processing`) | `[0.0, 1.5]` | `1.0` | `0.08` |
| 2 | $w_n$ (`network`) | `[0.0, 1.5]` | `1.0` | `0.08` |
| 3 | $w_i$ (`imbalance`) | `[0.0, 0.15]` | `2.0` | `0.02` |
| 4 | $w_o$ (`overload`) | `[0.0, 0.20]` | `2.0` | `0.02` |
| 5 | $\log_{10}\tau$ (`time_scale_ms`) | `[log10(50), log10(5000)]` | `0.6` | `0.15` |
| 6 | $\varepsilon_{\text{load}}$ (`epsilon_load`) | `[0.10, 0.95]` | `2.5` | `0.06` |
| 7 | $\theta_q$ (`queue_gate_ms`) | `[0.0, 25.0]` | `0.12` | `1.5` |

### Scalar Surrogate Objective, Search Schedule, and Repair Rules

Using safe-host service-rate extrema $(\mu_{\min}, \mu_{\max})$ from the frozen `TwinSnapshot`, let $\Delta_{\text{resp}}(\tau) = \ln(1 + 60/(\tau \mu_{\min})) - \ln(1 + 60/(\tau \mu_{\max}))$ and define the surrogate shaping ratio:

$$\hat{\kappa}(x) = \frac{0.95\,w_i + 0.45\,w_o}{\max\!\left(10^{-6},\; (w_r + 0.5\,w_p + 0.2\,w_n)\,\Delta_{\text{resp}}(\tau)\right)}.$$

The deterministic scalar loss minimized by `_surrogate_loss` is:

$$L(x) = \sum_{i=0}^{7}\bigl((x_i - x^{\text{target}}_i)\,s_i\bigr)^2 + P_{\kappa}(x) + P_{\text{regret}}(x) + P_{\text{gate}}(x),$$

where:
- $P_{\kappa}(x) = 20.0\,\max(0, \hat{\kappa}(x) - 0.70)^2 + \mathbb{1}[\neg\text{wants\_shaping}] \cdot 8.0\,(w_i + w_o)$,
- $P_{\text{regret}}(x) = 6.0\,\max(0, (w_p + w_n) / \max(w_r, 10^{-6}) - c_{\text{cap}})^2$ with $c_{\text{cap}} = 2.1$ for equal-physical intents and $1.45$ otherwise,
- $P_{\text{gate}}(x) = 0.5\,(1.0 - \theta_q)^2$ when $\mu_{\max}/\mu_{\min} > 1.5$, $\varepsilon_{\text{load}} \le 0.65$, $\theta_q < 1.0$, and $\varepsilon^{\text{target}}_{\text{load}} \ge 0.30$ (zero otherwise).

Search and post-certificate repair parameters:
1. **Stage 1 (structured grid):** evaluates the anchor target plus $3 \times 3 \times 3 = 27$ perturbations over `scale_p in {0.6, 1.0, 1.25}`, `scale_n in {0.6, 1.0, 1.25}`, and `tau_shift in {-0.25, 0.0, +0.25}` (`28` candidates, plus `3` shaping scales `{0.0, 0.5, 1.0}` when `wants_shaping` is true).
2. **Stage 2 (projected Nelder-Mead):** runs up to `nelder_mead_iters = 20` iterations from the best grid candidate with standard reflection (`1.0`), expansion (`2.0`), contraction (`0.5`), and shrink (`0.5`) coefficients, box projection after every vertex proposal, convergence tolerance `scores[-1] - scores[0] <= 1e-9`, and drops weights below `0.005` during serialization.
3. **Closed-loop repair (`repair_spec`):** clears shaping and halves `time_scale_ms` (floor `100.0 ms`) if $\kappa > 1.0$; decays non-response physical weights by `0.5x` (round 0) or `0.25x` (round $\ge 1$, pruning `< 0.05`) if $\rho < 0.90$ or $\text{Regret}_1 > 0$; relaxes `epsilon_load` by `+0.15` (ceiling `0.95`) and raises `queue_gate_ms` to `5.0 ms` if `shield_yield < 0.95`; strips unapplied `tier_mask` keys or projects unsatisfiable masks onto safe tiers; and declines unrepairable placement-separability rejections.

## `MDD_gate(W)` Linear Dispersion Calibration, LOOCV Audit, Censoring Audit & Exact Statistics

### Linear Heteroscedastic Floor and Leave-One-Workload-Out Cross-Validation (LOOCV)

`workload_scaled_gate_mdd_ms` (`fogbus6_core/pramana/online_gate.py`) computes the single-shot ($n_s = 1$) heteroscedastic mode-routing floor:

$$\mathrm{MDD}_{\text{gate}}(W) = (z_{1 - \alpha_{\text{one}}} + z_{1 - \beta})\sqrt{\hat{\sigma}_{\text{fused}}(W)^2 + \hat{\sigma}_{\text{dist}}(W)^2}, \qquad \hat{\sigma}_{m}(W) = \sigma_{0,m} + c_m \max(0, \widehat{J}_m(W)),$$

with shipped upper-envelope constants $(\sigma_{0,\text{fused}}, c_{\text{fused}}) = (0.35\text{ ms}, 0.035)$, $(\sigma_{0,\text{dist}}, c_{\text{dist}}) = (0.55\text{ ms}, 0.085)$, power $1 - \beta = 0.80$, $n_c = 1$, and conservative one-sided $\alpha_{\text{one}} = 0.025$ ($z_{0.975} + z_{0.80} = 2.801585$; sensitivity at $\alpha_{\text{one}} = 0.05$ uses $z_{0.95} + z_{0.80} = 2.486475$).

`audit_mdd_gate_loocv(e20_doc)` in `experiments/fogbus6/statistical_analyses.py` validates this calibration across all 9 live Warm-Pool DAGs in `e20_continuum_modes.json`. Each merged warm cell contains `15` zero-spawn steady-state warm-pool trials (`e20_continuum_modes_warm_*.json`, `spawned = 0`) plus `4` cgroup resource-profiling trials (`e20_res_warm_*.json`, where distributed teardown triggered `5` to `6` container spawns). Evaluating both the zero-spawn steady-state cohort (`n = 15`, sample SD) and the full merged cohort (`n = 19`, robust Gaussian-consistent $\hat{\sigma}_{\text{IQR}} = \text{IQR} / 1.34898$) yields:

| Cohort & Mode | Full OLS $(\hat{b}_0\text{ ms}, \hat{b}_1)$ | In-Sample $R^2$ | LOOCV RMSE (ms) | LOOCV $R^2$ | Shipped Envelope Coverage | Held-Out LOOCV vs. Shipped `Eq. (9)` Routing Agreement |
| :-- | :-- | --: | --: | --: | --: | --: |
| Steady-state Warm-Pool (`n = 15`, sample SD), Fused | `(-0.5349, 0.04040)` | `0.4331` | `2.8107` | `-0.1348` | `6/9` SD (`8/9` IQR) | `9/9` (`100%`) |
| Steady-state Warm-Pool (`n = 15`, sample SD), Distributed | `(1.2928, 0.02717)` | `0.6557` | `1.1125` | `0.2997` | `9/9` SD (`9/9` IQR) | `9/9` (`100%`) |
| Steady-state Combined `MDD_gate(W)` vs. Empirical Single-Shot MDD | shipped `(0.35, 0.035)` / `(0.55, 0.085)` | n/a | n/a | n/a | `8/9` (`88.9%`) | `9/9` (`100%`) |
| Full Merged Warm-Pool (`n = 19`, robust IQR $\hat{\sigma}$), Fused | `(-1.2959, 0.04727)` | `0.5100` | `2.7756` | `0.0669` | `8/9` (`88.9%`) | `9/9` (`100%`) |
| Full Merged Warm-Pool (`n = 19`, robust IQR $\hat{\sigma}$), Distributed | `(1.8608, 0.04981)` | `0.5876` | `2.3685` | `0.1690` | `8/9` (`88.9%`) | `9/9` (`100%`) |

For completeness, raw uncleaned sample SD over all `n = 19` merged warm-distributed rows is dominated by the `4` `e20_res_warm_distributed` spawn-teardown outliers (`68.36` to `376.75 ms`, wall-clock SD `1.51` to `4.40 s`), whereas zero-spawn steady-state warm-pool distributed active SD stays within `1.78` to `6.52 ms` (wall-clock SD `18.0` to `78.2 ms`), fully covered `9/9` by `(0.55, 0.085)`. Across every steady-state and robust-IQR LOOCV fold, held-out `MDD_gate(W)` agrees `9/9` (`100%`) with shipped `Eq. (9)` (`SurveillanceCascade9` routes distributed; all 8 non-cascade DAGs fuse).

### Cold-Timeout Right-Censoring Audit and Exact Non-Parametric Tests

- **Cold-timeout right-censoring (`audit_cold_timeout_censoring`):** Across the `18` cold-spawn cells in `e20_continuum_modes.json` (`13` scheduled timed runs per cell), cold-fused experienced `0` timeouts (`n = 13` on all 9 DAGs), whereas `4` cold-distributed cells recorded `n = 12` (`S08`, `S09`, `S47` hit the `180 s` client timeout; `S10` hit a `60.521 s` spawn-count anomaly). Imputing each dropped run at the `60,000.0 ms` (`60 s`) ceiling or at `+inf` order statistics leaves all 9 cold-fused medians unchanged, raises the 4 censored cold-distributed medians (`S08`: `5,846 -> 5,877 ms`, `S09`: `5,723 -> 5,742 ms`, `S10`: `5,665.5 -> 5,709 ms`, `S47`: `5,705.5 -> 5,715 ms`), strictly preserves or increases all 9 cold-distributed order-statistic P95s, and strictly preserves or increases every workflow's cold speedup (overall band unchanged at `[5.66x, 15.36x]`).
- **Exact midrank permutation statistics (`mann_whitney_u_two_sided`, `wilcoxon_signed_rank_two_sided`):** In `experiments/fogbus6/statistical_analyses.py`, all two-sample comparisons with $n_1 + n_2 \le 40$ compute exact midrank permutation two-sided p-values via integer doubled-rank subset-sum DP (retaining `p_asymptotic` for auditability), and all paired signed-rank comparisons with $1 \le n \le 25$ compute exact $2^n$ sign-flip midrank permutation two-sided p-values even in the presence of ties (yielding $p = 2/256 = 0.0078125$ on the 8 tied non-cascade `e20` DAG medians and $p = 60/512 = 0.1171875$ across all 9 DAGs).

## WfCommons and Alibaba v2018 Public Trace Sampling Seeds & Continuum Scaling Rules

All public trace inputs are pinned by byte size and SHA-256 digest in `experiments/fogbus6/data/public_traces/manifest.json` and replayed deterministically by `experiments/fogbus6/e25_public_dag_traces.py` against the calibrated 14-Actor three-site profile (`continuum_3site_profile.json`, host core slots: Cloud `4`, Fog `2`, Edge `1`, `DISPATCH_MS = 0.884765625 ms`, `CNO_OVERHEAD = 0.017`, `DEFAULT_BANDWIDTH_BYTES_PER_MS = 125,000.0`, `wan60` cloud one-way latency `30.0 ms`).

### Part A: WfCommons / Pegasus Scientific Workflows (15 Traces)

- **Selection:** `15` real Chameleon-Cloud execution traces (WfCommons schema 1.4) stratified across `5` canonical families (`montage`, `seismology`, `epigenomics`, `1000genome`, `cycles`), `3` scale tiers per family (`58` to `1,983` tasks, `88` to `2,910` directed edges). In `--quick` mode, `_quick_subset` takes the smallest instance per family (`5` workflows).
- **Compute and payload scaling (`_parse_wfcommons_file`):**
  - Task compute demand: $w_u = \max(0.05,\; \text{runtimeInSeconds}_u \times 1000.0)\text{ ms}$ (fallback `0.001 s` if missing or non-numeric).
  - Edge payload: sum of `sizeInBytes` across all files listed as `output` of `src` and `input` of `dst` with matching file names; falls back to `4,096.0` bytes when no named shared file is recorded.
- **Timing, bypass, and stratified certificate seeds:**
  - `PramanaGate` scaling (`_measure_gate_scaling`): `gate_reps = 15` repetitions per workflow comparing unbypassed gate against structural bypass (`max_fused_tasks = 32`, `bypass_parallel_width = True`).
  - `K = 1,500` certificate timing (`_measure_certificate_scaling`): `5` representative files (`montage-chameleon-2mass-01d-001.json`, `seismology-chameleon-100p-001.json`, `epigenomics-chameleon-hep-2seq-50k-001.json`, `1000genome-chameleon-10ch-100k-001.json`, `cycles-chameleon-10l-1c-9p-001.json`) evaluated over `10` deterministic seeds `rng_seed in 0..9` under `ModelParams(contention_enabled=False)`.
  - Stratified vs. uniform audit (`run_stratified_vs_uniform_audit`): `k_budget = 1,500` with `rng_seed = 0`, benchmarked against exact enumeration (for spaces $\le 150{,}000$) or `ref_k = 25,000` 4-stratum reference with `rng_seed = 99` (`A_anchor`, `A_frontier ~35%`, `A_extreme ~15%`, `A_unif ~50%`).

### Part B: Alibaba Cluster Trace v2018 Bursty Production DAGs (600 Jobs)

- **Extraction and stratification (`alibaba_v2018_dags.json`):** `600,000` contiguous rows scanned from `batch_task.csv` (`batch_task.tar.gz`) yielding `40,184` valid multi-stage DAGs across the trace window `arrival_time_s in [84386, 95444]` (`11,058 s` raw span, raw mean arrival rate `0.054169 jobs/s`, `21` zero-gap simultaneous burst pairs), from which `600` multi-stage DAGs are selected (`|V| in [4, 42]`, `|E| in [3, 49]`; size distribution: `293` jobs with `4` to `5` tasks, `200` with `6` to `10`, `85` with `11` to `20`, and `22` with `21` to `42` tasks). `--quick` replays the first `120` jobs.
- **Continuum compute, payload, and arrival-rate scaling (`_build_alibaba_task_graph`, `_scaled_alibaba_arrivals`):**
  - Task compute (log-compressed from multi-second batch durations into millisecond edge-fog-cloud continuum scale):
    $$w_u = \operatorname{round}\!\left(\min\!\left(240.0,\; \max\!\left(1.5,\; 12.0\,\ln(1 + \max(0, \text{duration\_s}_u))\,\max(0.25, \text{plan\_cpu}_u / 100.0)\right)\right),\; 3\right)\text{ ms}$$
    (yields `w_u in [4.159, 88.237] ms`, median `19.313 ms`, across raw `duration_s in [1, 6941] s` and `plan_cpu in [50, 100]`).
  - Edge payload: $b_{u,v} = \operatorname{round}(\max(4096.0,\; \text{plan\_mem}_u \times 32768.0),\; 1)\text{ bytes}$ (yields `[4,587.5, 25,886.7]` bytes, median `9,830.4` bytes, across raw `plan_mem in [0.14, 0.97]`).
  - Burst-preserving arrival time scaling to target mean arrival rates $\lambda \in \{2, 6, 12, 20\}\text{ req/s}$:
    $$t_i(\lambda) = (t_i^{\text{raw}} - t_0^{\text{raw}}) \cdot \frac{\lambda_{\text{raw}}}{\lambda} \cdot 1000.0\text{ ms}, \qquad \lambda_{\text{raw}} = \frac{N - 1}{t_{N-1}^{\text{raw}} - t_0^{\text{raw}}} = 0.054169\text{ jobs/s},$$
    yielding scaled replay spans of `299.50`, `99.83`, `49.92`, and `29.95 s` while preserving all relative inter-arrival ratios and `21` simultaneous zero-gap bursts.
- **Synthetic residency mask & deterministic bootstrap seeds (`simulate_alibaba_arm`):**
  - Even-indexed jobs (`idx % 2 == 0`, exactly `300/600` = `50%`) restrict all root/entry ingestion stages (`in_degree = 0`) to `("edge", "fog")` with `epsilon_load = 0.65`; remaining stages may run on `("edge", "fog", "cloud")`.
  - Percentile 95% bootstrap CIs use deterministic per-arm, per-policy seeds: `seed_base = 9173 + sum(ord(ch) for ch in f"{arm}:{mdd_mode}") * 13` (median uses `seed_base`, P95 uses `seed_base + 1`, mean uses `seed_base + 2`; CLI default `400` resamples, library constant `FULL_BOOTSTRAP = 500`, `QUICK_BOOTSTRAP = 250`).

## Complete 20 Operator Intent Prompts Used in Live Multi-LLM & Symbolic Repair

| Intent # | Intent ID | Operator Natural-Language Intent Prompt |
| --: | :-- | :-- |
| 1 | `ocr-latency` | Minimise end-to-end response time for the video OCR pipeline; tail latency matters more than cost. |
| 2 | `batch-cost` | This is the overnight batch job: processing cost matters most, but do not let response time drift more than a little. |
| 3 | `privacy-edge` | Raw video frames (video_ingest, frame_decode) may not leave the edge tier; derived outputs may run anywhere. |
| 4 | `privacy-class-keys` | PHI-style rule by task class: the ingest, perception and fusion classes must all stay on edge actors. |
| 5 | `bandwidth-hop` | The 2 MB ingest-to-decode hop dominates; weight network cost above processing cost. |
| 6 | `security-strict` | Only actors with live risk below 0.10 may receive work. |
| 7 | `throughput` | Throughput over latency: admit the largest placement set the shield can keep feasible. |
| 8 | `strict-balance` | Never let one actor carry more than 15% of its service budget. |
| 9 | `incident-response` | Incident response: keep the request on verified actors only; tolerance for degradation is low. |
| 10 | `burst-tolerant` | Burst-tolerant: finish on the fastest actors even if projected load is uneven. |
| 11 | `balanced` | Weight response, processing and network equally. |
| 12 | `shaping-heavy` | Add strong load-imbalance and overload penalties so the learner spreads work across actors. |
| 13 | `overload-averse` | Penalise projected overload lightly, keeping the reward mostly physical. |
| 14 | `response-only` | The operator only cares about response time; the other physical terms are secondary. |
| 15 | `cost-sensitive` | Processing cost matters more than response time for this request. |
| 16 | `network-heavy` | Network transfer is the bottleneck on the 100 Mbps cross-tier links. |
| 17 | `latency-slo` | Latency SLO of 500 ms; keep the objective physical and the constraints loose enough to admit placements. |
| 18 | `debug-conservative` | Debug run: conservative thresholds on both load and risk. |
| 19 | `cloud-pinned` | Pin every task to the cloud tier and keep the objective physical. |
| 20 | `edge-pinned` | Pin every task to the edge tier to keep data on-premises. |
