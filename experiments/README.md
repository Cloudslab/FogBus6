# FogBus6 experiments

This directory contains the reproducible experiment drivers, committed result
envelopes, public trace bundles, host templates and offline tests that accompany
the FogBus6 software paper. Every number in the paper is derived from the JSON
files under `fogbus6/results/`; `fogbus6/verify_results.py` checks the key
invariants directly from those committed files without contacting any host.

## Layout

- `apps/`: application catalogue (`catalog.json`, `CATALOG.md`) and provenance
  audit (`PROVENANCE.md`). The catalogue carries the declared stage costs and
  task graph shapes for the workloads used by the twin and the live fleet.
- `fogbus6/`: experiment drivers, collectors, analyses and the offline verifier.
  Drivers write one envelope per experiment to `fogbus6/results/<eid>.json`.
  `fogbus6/external/` holds the external comparison arms (HEFT, CPOP, RT-SANE,
  GA-DRL) and the certificate audit helpers.
- `fogbus6/data/public_traces/`: the public trace bundle used by `e25`: the
  Alibaba Cluster Trace v2018 task DAG sample (`alibaba_v2018_dags.json`), the
  15 WfCommons Pegasus scientific workflow DAGs under `wfcommons_pegasus/`, and
  `manifest.json` with byte counts and SHA-256 digests.
- `fogbus6/results/`: committed envelopes for the paper claims. The top-level
  JSON files are the merged experiment artefacts (including calibrated 14-Actor
  `continuum_3site_profile.json`, 24-Actor `continuum_24actor_profile.json`,
  `statistical_analyses.json`, `surrogate_and_branching_ablation.json`,
  `protocol_sensitivity_audits.json`, and `multiseed_twin_sweeps.json`);
  `m1_3site/`, `m1_3site_public/`, and `m1_24actor/` hold the three-site and
  24-Actor host calibration records. Generated probe directories and campaign
  archives are intentionally excluded.
- `traces/`: recorded request-clock and scheduler traces (`phase-sched-*.json`
  and `phase-sched-request-clock/`).
- `hosts/`: portable deployment templates and helpers. `hosts.example.tsv` and
  `actors-3site.example.tsv` use RFC 5737 documentation addresses; replace them
  with your own hosts before a live run. `deploy_cluster.sh` syncs a checkout,
  generates an ephemeral TLS key pair under `experiments/hosts/certs/` and
  installs it on the master. `netem_wan.sh` applies and clears the 60 ms WAN
  cloud delay on Cloud-tier actors.
- `tests/`: offline unit tests for the drivers, analyses, archive helpers and
  figure generator. The opt-in `test_warm_reuse_e2e.py` starts a local
  deployment only when `FB6_E2E=1` is set.

## Offline verification

Run the committed-result verifier and the test suite from the repository root:

```bash
uv run python experiments/fogbus6/verify_results.py
uv run pytest -q tests experiments/tests
```

`verify_results.py` is standard-library only. It checks the committed envelopes
and public trace manifest, prints each passing invariant and exits non-zero on
any mismatch.

## Regenerating figures

The six publication figures are rendered from the committed result envelopes:

```bash
uv run python experiments/fogbus6/make_paper_figures.py
```

By default the PDFs are written to `output/figures/` (relative to the
repository root). Pass `--out-dir PATH` to choose another directory and
`--from-dir PATH` to render from an alternative results directory.

## Offline and twin drivers

The deterministic twin, cached-LLM and public-trace paths do not require a
fleet. Run them from `experiments/fogbus6/` (or pass absolute paths):

```bash
cd experiments/fogbus6
uv run python e3_crossover.py
uv run python e21_concurrent_load.py --twin --requests 120 \
    --out /tmp/e21_twin.json
uv run python e22_sota_schedulers.py --twin --requests 1 --warmup 0 \
    --out /tmp/e22_twin.json
uv run python e23_live_security_ablation.py --twin --requests 5 --trials 12 \
    --out /tmp/e23_twin.json
uv run python e24_multi_llm_repair.py \
    --profile results/continuum_3site_profile.json \
    --imbalance-scale normalized \
    --out /tmp/e24_cached.json
uv run python e25_public_dag_traces.py --quick --out /tmp/e25_quick.json
```

The drivers discover the repository root from `FOGBUS6_ROOT` or from their own
location in the tree. `e25_public_dag_traces.py` reads
`fogbus6/data/public_traces/`, `e24_multi_llm_repair.py` replays the cached
scripted transcript, and the twin arms use the calibrated continuum profile in
`fogbus6/results/continuum_3site_profile.json`.

## Live multi-host campaigns

1. Copy `experiments/hosts/hosts.example.tsv` and
   `experiments/hosts/actors-3site.example.tsv` to your own `.local.tsv` files
   and replace the documentation addresses, ssh aliases, quotas and ports with
   real values. The `.local.tsv` files and `experiments/hosts/certs/` are
   git-ignored.
2. Deploy the checkout and TLS key pair to every host:

   ```bash
   experiments/hosts/deploy_cluster.sh \
       --hosts-file experiments/hosts/hosts.local.tsv \
       --remote-root '~/fogbus6'
   ```

   The script generates `experiments/hosts/certs/server.crt` and `server.key`
   with `openssl` when absent and installs them on the master host.
3. For the 60 ms WAN cloud regime, apply the Cloud actor delay before the
   relevant campaign and clear it afterwards:

   ```bash
   experiments/hosts/netem_wan.sh apply \
       --hosts-file experiments/hosts/hosts.local.tsv
   experiments/hosts/netem_wan.sh clear \
       --hosts-file experiments/hosts/hosts.local.tsv
   ```

4. Point the campaign drivers at your inventory through `FB6_HOSTS`,
   `FB6_ACTORS_FILE`, `FB6_MASTER`, `FB6_REMOTE_ROOT` and `FB6_REMOTE_USER`, and
   run them from `experiments/fogbus6/` with the runtime checkout at
   `FOGBUS6_ROOT`.
