# FogBus6 experiment protocol

Pre-registered experiment protocol for the FogBus6 evaluation suite. Every
experiment below declares, in advance: the hypothesis, the measurement, the
estimator, the stopping rule, and what result would falsify the claim it
supports. A result that does not fit is reported as a falsification, not
re-analysed until it agrees.

Shared rules, applying to all experiments:

- **Provenance is recorded per record and is not cosmetic.** `live` means the
  number came from the deployment; `twin` means the digital twin computed it;
  `synthetic` means a workload model generated it. A twin-derived number may
  never be reported as live. The trace writer rejects a `live` record whose
  metrics came from twin evaluation.
- **Report intervals, not points, for anything derived from a model.** The
  placement range Δ is reported as `[delta_lower, delta_upper]` with a named
  basis. A single Δ is a claim about one model form.
- **Seeds are pre-declared and paired.** Where two conditions are compared, the
  same seed drives both, and the analysis is on paired differences.
- **Multiplicity is corrected and stated.** Family size, correction, and the
  resulting critical value are printed in every table.
- **Failed runs are counted.** A run that errors or times out is reported in the
  denominator; it is not silently dropped, and its cause is classified.
- **Every experiment writes its decision under
  `experiments/fogbus6/results/<eid>.json`** (one envelope per experiment), with a
  header carrying the git commit of both repositories.

---

## E1  -  Does the gate route on identifiability, and does the fused path pay?

**Hypothesis.** For the micro workload (W1, 8 µs per task) the placement range is
below the detection floor, so routing every request to the fused fast path loses
nothing in objective value and wins a large latency reduction; for a compute-heavy
workload (W2, 40–250 ms per task) the reverse holds and the gate must route to the
shielded distributed path.

**Measurement.** For each of {W1, W2, W3} × {always-distributed, always-DRL,
gate-routed}: end-to-end response time over N paired requests against the live
deployment, plus the gate's own decision record (`delta_hat_ms`,
`mdd_online_ms`, `fused_ms`, `best_local_ms`, `elapsed_ms`).

**Estimator.** Median response time per cell; paired bootstrap confidence
intervals; the gate's routing accuracy against a twin-computed ground truth.

**Decision rule.** E1 supports the claim iff (a) on W1 the gate routes ≥ 95 % of
requests to the fused path and the fused path's median response is lower than the
distributed median by more than the paired CI, and (b) on W2 the gate routes
≥ 95 % to the distributed path. If (a) fails on latency, the fused fast path does
not pay and the mechanism claim is withdrawn.

**Falsifier.** The fused path being slower than distributed on W1, or the gate
routing W2 to the fused path on most requests.

**Known confound.** The live deployment's actors share one host, so W1's measured
response time is *not* comparable to a distributed continuum's. E1 measures the
routing decision and the fused-vs-standard gap on the apparatus we have; the
emulated-continuum version of the same comparison is E3, and the two are reported
separately, never pooled.

---

## E2  -  Does the shield actually bind, and at what cost?

**Hypothesis.** `TwinShield` prunes on 100 % of multi-choice steps (by
construction) while keeping the admissible set non-empty, and it does so without
raising the achieved makespan relative to an unshielded policy.

**Measurement.** Over seeds and ε_load ∈ {0.15, 0.25, 0.35, 0.50}: the strict
binding rate, the pruning rate, the empty-set rate, the fraction of episodes
placing all tasks on one actor, and the achieved makespan. Shaping share
`C_shape / (C_phys + C_shape)` and κ, ρ per cell.

**Decision rule.** Supports the claim iff the empty-set rate is 0, the
single-actor-episode rate is 0, and the shielded makespan is not worse than
unshielded by more than the paired CI. The 100 % pruning rate is reported as a
constructive property and is explicitly *not* offered as evidence of merit.

**Falsifier.** Any step where the admissible set is empty while an actor passed
the security mask; or shielded makespan materially worse (a shield that trades
real performance for constraint satisfaction is a cost to report, not to hide).

**Known limitation.** The strict ε_load bound on the *global* load CoV cannot
discriminate the first task of a placement (every candidate yields the same
statistic). The experiment therefore also reports the strict binding rate over
placement depth, so a reader can see that discrimination comes from ranking.

---

## E3  -  Where does placement become identifiable?

**Hypothesis.** The placement range Δ crosses the detection floor at a task size
comparable to the per-task dispatch cost, i.e. placement is unidentifiable for
micro-tasks and identifiable for heavy ones, with a crossover in between.

**Measurement.** The synthesiser grid over {shape} × {T} × {actors per tier} ×
{h} × {transfer bytes} × {compute}; for each point, Δ under both model forms,
MDD for a stated design, κ, ρ, and the shield feasibility yield.

**Decision rule.** Supports the claim iff the crossover compute size is
reproducible across shapes within a factor of two, and iff the two model forms
agree about the sign of "identifiable" for at least 90 % of grid points. Where
they disagree, the point is reported as undetermined  -  that disagreement is the
baseline measurement floor and must not be papered over.

**Falsifier.** No crossover in the swept range, or a crossover that moves by more
than 10× across shapes (which would mean the phenomenon is about the DAG, not
about task size).

**Reporting requirement.** Any point whose Δ comes from sampling rather than
enumeration is flagged, because a sample range can only understate Δ, which is
the unsafe direction for a rejection.

---

## E4  -  Do learned policies differ, once the decision is identifiable?

**Hypothesis.** On W1 the differences between PPO, A2C, DQN and IMPALA lie inside
the permutation null; on a certified instance they separate.

**Measurement.** 40 paired seeds per (algorithm × workload), Rliable-style
bootstrap intervals, permutation test on the algorithm factor.

**Decision rule.** Supports the claim iff the permutation p-value is > 0.05 on
W1 and the effect is significant with non-overlapping intervals on a certified
workload. Both outcomes are informative and both are reported.

**Falsifier.** Algorithms separating on W1 (which would mean the placement
decision matters where the certificate says it cannot).

---

## E5  -  Does pre-commit security validation beat reactive polling?

**Hypothesis.** Injecting a MITRE ATT&CK event during the snapshot-to-submit
window is caught before artifact transfer, whereas the reactive baseline commits
the placement and discovers the compromise afterwards.

**Measurement.** For T1204.003, T1496, T1498: detection latency, whether the
placement was committed, bytes transferred on behalf of a compromised placement,
and under-attack tail latency. Baseline: validation at snapshot time only.

**Decision rule.** Supports the claim iff, for every injected event, the
FogBus6 path commits zero compromised placements and the baseline commits at
least one  -  with the injection repeated enough times that "zero" is credible.

**Falsifier.** Any injected event that slips through pre-commit validation.

---

## E6  -  Can an LLM advisor be made safe by certification?

**Hypothesis.** Unverified advisor proposals fail identifiability or shield
feasibility on a large fraction of intents; the certificate-guided repair loop
converts most of them into certified specifications without running a physical
episode.

**Measurement.** For each of 20 operator intents: proposal validity rate
unverified; repair rounds needed; final validity; the cost of a check. Three
advisors: LLM, cached LLM replay (determinism control), symbolic tuner
(baseline).

**Decision rule.** Supports the claim iff the unverified proposal failure rate is
materially above zero, the repair loop succeeds on a large majority, and the
cached replay reproduces the live trajectory exactly. **The LLM's advantage over
the symbolic tuner is reported as measured; if there is none, that is the
finding.**

**Falsifier.** The repair loop certifying a specification that the acceptance
policy rejects, or the cached replay diverging from the live run.

---

## What would make us withdraw a claim

Collected here so it cannot be decided after seeing the numbers: if the fused
path does not pay on W1 (E1), if the shield ever empties the admissible set (E2),
if no crossover exists in the swept compute range (E3), if algorithms separate on
the unidentifiable workload (E4), if any injected attack slips through (E5), or if
repair cannot be reproduced deterministically (E6), then the corresponding claim
is withdrawn rather than reframed.
