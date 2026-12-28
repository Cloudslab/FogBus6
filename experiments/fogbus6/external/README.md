# External comparison arms

> **Note:** For the multi-site scheduler and decision-resource benchmarks (`e18_decision_resources.py`, `e22_sota_schedulers.py`), see [REPRODUCIBILITY.md](../../../REPRODUCIBILITY.md).

Implementation of the independent placement methods the manuscript compares
against, plus the certificate audit that applies the paper's own decision rule to
their decisions. This is the code the testbed campaign runs; the smoke run here
uses the twin only.

The core external baseline set implemented here is:

| arm | module | external method |
| --- | --- | --- |
| HEFT / CPOP | `heft.py` | Topcuoglu, Hariri, Wu, *IEEE TPDS* 13(3):260–274, 2002 |
| RT-SANE | `rtsane.py` | Singh, Auluck, Rana, Jones, Nepal, *IEEE TSC* 14(6):1981–1994, 2021 |
| GA-DRL | `gadrl.py` | Liu et al., *IEEE TNSM* 21(4):4226–4242, 2024 |
| certificate audit | `audit.py` | the paper's Δ/floor/κ/ρ plus naive, significance, TOST and conformal rules |

`base.py` carries the shared contract: read-only candidate-set reconstruction,
placement validation, and the twin cost helpers the heuristic arms use.

## Run the tests

From the repository root:

```bash
uv run pytest experiments/tests/test_external_arms.py -q
```

The suite pins:

- the candidate-set reconstruction against `pramana.certify`'s own report
  (`space_size`, `evaluated`, sampling seed, fused intersection);
- mask binding and the missing-task check every arm's answer passes;
- HEFT/CPOP determinism and HEFT's optimum on W1;
- RT-SANE's private / semi-private / public branches and its mask-conflict
  fallback;
- GA-DRL's feature shapes, initial mask, valid placement, training step, and
  checkpoint round-trip;
- the t distribution, conformal quantile, zero-noise and high-noise audit
  behaviour, and the out-of-set flag.

## Run the smoke

From the repository root:

```bash
uv run python experiments/fogbus6/external/run_smoke.py \
    --workloads W1,W2,W3 --families fused,all \
    --draws 100 --gadrl-episodes 120 \
    --out /tmp/external_smoke.json
```

It certifies each workload/family cell, rebuilds the exact candidate set the
certificate graded, runs the four arms, validates each placement against the
residency mask, and simulates the five decision rules. The envelope is a
`ResultSet` with `provenance: twin`; no live number enters.

GA-DRL is trained on the selected workloads before evaluation, so the smoke's
GA-DRL rows are **in-sample** and say so in `gadrl_training`. That is acceptable
for a smoke run and not acceptable for the paper: train on one set and evaluate
on held-out workloads with `train_gadrl.py` and `--gadrl-checkpoint`.

```bash
uv run python experiments/fogbus6/external/train_gadrl.py \
    --workloads W1,W2,W3 --episodes 400 --seed 7 \
    --out /tmp/gadrl-400.pt --report /tmp/gadrl-400-history.json

uv run python experiments/fogbus6/external/run_smoke.py \
    --workloads S08,S09,S10,S15,S41,S46,S47 \
    --gadrl-checkpoint /tmp/gadrl-400.pt --draws 100 \
    --out /tmp/external_heldout.json
```

## What the arms are and are not

All four arms are **twin-side policies**: they take a `TaskGraph`, a
`TwinSnapshot` and a `ControlSpec`, and return a placement. They are not the
published systems in full, and each module states its adaptation:

- **HEFT/CPOP** use the twin's `service_time_ms`/`transfer_time_ms` instead of
  the paper's cost model, and omit the host-availability term because the twin
  models occupancy as contention. The upward rank and EFT selection are the
  published structure.
- **RT-SANE** derives private/semi-private/public tags from the workload's
  residency mask, maps edge/fog/cloud to trusted/semi-trusted/untrusted, and
  never reads live security state. That is the published method and the reason
  the commit-time experiment exists.
- **GA-DRL** is a dense two-way GAT plus DDQN over (ready task, host) pairs. It
  omits the paper's non-uniform neighbour sampling (unnecessary at 4–13 tasks),
  uses snapshot host features instead of a vehicular-cloud model, and rewards
  `-log1p(makespan)`. The encoder, DDQN, target network and replay buffer are
  the published structure.
- **The audit** is a simulation, not a measurement: Gaussian noise with the
  certificate's σ and n_s, the twin's form-A makespan as truth. It reports
  material flips (regret above the floor) separately from exact flips, because a
  different placement with the same makespan is not a failure.
- **The certificate's commit is set-level, not pairwise.** It ranks when the
  set's range clears the floor; it does not test the top two placements against
  each other. The significance, TOST and conformal rules do test a pair, so the
  audit reports both answers rather than treating one as wrong. On W1's full set
  the certificate commits while the pairwise rules refuse, and the committed
  choice's regret is far below the floor: the two rules are answering different
  questions.

## Testbed integration

The fleet campaign needs one of two adapters; neither changes the arm code.

1. **Offline placement, live pinning (recommended first).** The twin is already
   the source of the certificate and the gate. Evaluate the arm on the twin
   snapshot, then pin the resulting placement in the live run with the existing
   `ForcedPlacement` / `FixedHost` master policy (the E1/M2 campaigns already do
   this). This keeps the policy comparison on the same placement and lets the
   fleet measure only the runtime's execution of it.
2. **Native `sec_conec_policy` plugin.** The runtime's scheduler package exposes
   `_schedule(*args, **kwargs) -> Decision` with `user.application` and
   `allActors`. A plugin converts `application.tasksWithDependency` to a
   `TaskGraph`, the actors to a `ContinuumState` using the fleet's calibrated
   rates, calls the arm, and maps `{task: host}` back to `indexToHostID`. That
   adapter belongs in the runtime checkout, not here; it should be a thin
   wrapper and must not duplicate the arm's search.

The arm contract is deliberately narrow so either adapter can be tested with
fake actors before the fleet is available.

## Before the paper campaign

- **Train/test split for GA-DRL.** The smoke is in-sample. The paper needs a
  held-out workload set, equal training budget against the lineage's PPO arm,
  and a learning-curve table.
- **Sampled sets.** On large workloads the certificate samples (1,500 of 46,656
  on W2, far more on W3). An arm can return a placement outside the sample; the
  audit flags it (`in_certified_set=False`) and reports the gap to the sample's
  oracle, but a true regret needs an oracle or a larger sample. The paper should
  use the enumerable cells for the refusal audit and the sampled cells for
  placement quality only.
- **Conformal coverage.** Split conformal on six fused placements has three
  calibration points; `simulate_rules` reports
  `conformal_coverage_reliable=False` there. Do not quote coverage from those
  cells.
- **Security comparison.** `rtsane.py` records static-tag conflicts, but the
  120-compromise experiment is the E5 injection path on the fleet; it needs the
  live snapshot-to-submit window, not the twin alone.
- **Fused-family cells.** HEFT, CPOP, RT-SANE and GA-DRL optimize placements,
  not single-host families; on a `fused` cell they may return a multi-host
  placement, which the smoke flags with `!` and `family_violation`. Do not score
  those rows as a fused-family result: use the `all` family for placement
  quality, and use the fused cells only for the certificate's own verdict and
  the decision-rule audit.
- **Deadline assignment.** The driver uses `deadline_factor × the set's oracle`.
  That is a workload parameter, not policy knowledge, but state the factor in
  the paper and use the same one for every arm.
- **Decision time.** GA-DRL's first call warms the network outside the timed
  path; all arms must be warmed once before timing on the fleet, as the E-series
  drivers already do for the schedulers.
