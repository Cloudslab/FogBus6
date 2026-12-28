"""The certificate audit: what the external arms' decisions are worth.

The paper's claim is not that FogBus6 places better than HEFT, RT-SANE or
GA-DRL.  It is that a commitment is only justified when the comparison behind it
is resolvable, the constraint set is non-empty and the target's state is current.
This module measures that claim on the same candidate set the certificate
graded:

* each arm's placement is scored against the twin oracle, and the certificate's
  verdict on that set is recorded, so a placement chosen on an ``undetermined``
  set is visible as a commitment the certificate would refuse;
* four decision rules are simulated on repeated noisy measurements of the same
  set -- naive argmin, a two-sample significance test, TOST equivalence, and
  split conformal -- and each rule's refusal rate, rank-flip rate and regret are
  reported next to the certificate's;
* the conformal rule's empirical coverage is reported, because an interval that
  does not cover is not an alternative to the certificate, it is a bug.

The simulation is explicit about what it is.  Noise is Gaussian with the
certificate's ``sigma_ep_ms`` and ``n_samples``; the twin's form-A makespan is
the ground truth; no live measurement enters.  That makes the audit a statement
about decision rules under a stated noise model, not a prediction of the fleet.

Why TOST with the detection floor as its margin: the certificate asks whether
the *range* clears the floor, while TOST asks whether the *difference between two
placements* is inside an equivalence margin.  Using the floor as the margin makes
the two rules answer the same question at the same resolution, which is the only
comparison that is not rigged for either side.  It is still a different
statistic, and the audit says so rather than declaring a winner.
"""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from external.base import (
    ArmDecision,
    CandidateSet,
    ExternalArmError,
    evaluate_placement_ms,
)
from fogbus6_core.contracts import (
    CertificateReport,
    TwinSnapshot,
)
from fogbus6_core.twin import DEFAULT_PARAMS, ModelParams, TaskGraph

#: Rule names, in the order the audit reports them.
RULES = ("naive", "significance", "tost", "conformal", "certificate")


# ---------------------------------------------------------------------------
# distributions, in the standard library only
# ---------------------------------------------------------------------------


def normal_quantile(probability: float) -> float:
    """Inverse standard-normal CDF (``statistics.NormalDist``, no scipy)."""
    if not 0.0 < probability < 1.0:
        raise ValueError("probability must be strictly between 0 and 1")
    return statistics.NormalDist().inv_cdf(probability)


def _betacf(a: float, b: float, x: float, *, iterations: int = 200) -> float:
    """Continued fraction for the regularised incomplete beta (Lentz)."""
    tiny = 1e-30
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, iterations + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3.0e-12:
            break
    return h


def _regularised_beta(a: float, b: float, x: float) -> float:
    """``I_x(a, b)``: the regularised incomplete beta function."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    front = math.exp(log_front)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def student_t_cdf(t: float, df: float) -> float:
    """CDF of Student's t with ``df`` degrees of freedom."""
    if df <= 0.0:
        raise ValueError("df must be positive")
    if not math.isfinite(t):
        return 0.0 if t < 0 else 1.0
    x = df / (df + t * t)
    tail = 0.5 * _regularised_beta(df / 2.0, 0.5, x)
    return 1.0 - tail if t >= 0.0 else tail


def student_t_quantile(probability: float, df: float) -> float:
    """Inverse t CDF by bisection; accurate enough for the audit's interval."""
    if not 0.0 < probability < 1.0:
        raise ValueError("probability must be strictly between 0 and 1")
    if df <= 0.0:
        raise ValueError("df must be positive")
    if probability == 0.5:
        return 0.0
    low, high = -1.0e4, 1.0e4
    for _ in range(200):
        middle = (low + high) / 2.0
        if student_t_cdf(middle, df) < probability:
            low = middle
        else:
            high = middle
    return (low + high) / 2.0


def _two_sample_test(
    sample_a: Sequence[float], sample_b: Sequence[float]
) -> tuple[float, float, float, float]:
    """Welch t test; returns ``(difference, standard_error, df, p_value)``."""
    if len(sample_a) < 2 or len(sample_b) < 2:
        raise ValueError("a two-sample test needs at least two samples per arm")
    mean_a, mean_b = statistics.fmean(sample_a), statistics.fmean(sample_b)
    var_a = statistics.variance(sample_a)
    var_b = statistics.variance(sample_b)
    diff = mean_a - mean_b
    se = math.sqrt(var_a / len(sample_a) + var_b / len(sample_b))
    if se == 0.0:
        return diff, 0.0, float("inf"), 0.0 if diff != 0.0 else 1.0
    df = (var_a / len(sample_a) + var_b / len(sample_b)) ** 2 / (
        (var_a / len(sample_a)) ** 2 / (len(sample_a) - 1)
        + (var_b / len(sample_b)) ** 2 / (len(sample_b) - 1)
    )
    t = diff / se
    p = 2.0 * (1.0 - student_t_cdf(abs(t), df))
    return diff, se, df, min(1.0, max(0.0, p))


def conformal_quantile(residuals: Sequence[float], alpha: float) -> float:
    """Split-conformal quantile: the ``ceil((n+1)(1-alpha))``-th residual."""
    if not residuals:
        raise ValueError("cannot calibrate on an empty residual set")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between 0 and 1")
    ordered = sorted(float(value) for value in residuals)
    index = math.ceil((len(ordered) + 1) * (1.0 - alpha)) - 1
    return ordered[min(max(index, 0), len(ordered) - 1)]


# ---------------------------------------------------------------------------
# rule simulation
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RuleSummary:
    """One decision rule's behaviour over the audit's repeated measurements."""

    rule: str
    draws: int
    commits: int
    refusals: int
    equivalent: int
    mean_regret_ms: float | None
    p95_regret_ms: float | None
    exact_flip_rate: float | None
    material_flip_rate: float | None
    oracle_hit_rate: float | None
    near_optimal_rate: float | None = None
    coverage: float | None = None

    def __post_init__(self) -> None:
        if self.rule not in RULES:
            raise ExternalArmError(f"unknown rule {self.rule!r}")
        for value in (self.mean_regret_ms, self.p95_regret_ms):
            if value is not None and (not math.isfinite(value) or value < 0.0):
                raise ExternalArmError("regret must be finite and non-negative")
        for value in (
            self.exact_flip_rate,
            self.material_flip_rate,
            self.oracle_hit_rate,
            self.near_optimal_rate,
            self.coverage,
        ):
            if value is not None and not 0.0 <= value <= 1.0:
                raise ExternalArmError("rates must lie in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule": self.rule,
            "draws": self.draws,
            "commits": self.commits,
            "refusals": self.refusals,
            "equivalent": self.equivalent,
            "commit_rate": (
                self.commits / self.draws if self.draws else None
            ),
            "mean_regret_ms": self.mean_regret_ms,
            "p95_regret_ms": self.p95_regret_ms,
            "exact_flip_rate": self.exact_flip_rate,
            "material_flip_rate": self.material_flip_rate,
            "oracle_hit_rate": self.oracle_hit_rate,
            "near_optimal_rate": self.near_optimal_rate,
            "coverage": self.coverage,
        }


def _summarise(
    rule: str,
    *,
    draws: int,
    commits: int,
    refusals: int,
    equivalent: int,
    regrets: Sequence[float],
    exact_flips: int,
    material_flips: int,
    oracle_hits: int,
    near_optimal: int,
    coverage_hits: int | None = None,
    coverage_total: int | None = None,
) -> RuleSummary:
    mean_regret = statistics.fmean(regrets) if regrets else None
    p95 = (
        sorted(regrets)[max(0, math.ceil(0.95 * len(regrets)) - 1)]
        if regrets
        else None
    )
    return RuleSummary(
        rule=rule,
        draws=draws,
        commits=commits,
        refusals=refusals,
        equivalent=equivalent,
        mean_regret_ms=mean_regret,
        p95_regret_ms=p95,
        exact_flip_rate=(exact_flips / commits) if commits else None,
        material_flip_rate=(material_flips / commits) if commits else None,
        oracle_hit_rate=(oracle_hits / commits) if commits else None,
        near_optimal_rate=(near_optimal / commits) if commits else None,
        coverage=(
            coverage_hits / coverage_total
            if coverage_hits is not None and coverage_total
            else None
        ),
    )


def _conformal_calibration(
    candidate_set: CandidateSet,
    *,
    sigma_ms: float,
    n_samples: int,
    alpha: float,
    rng: random.Random,
) -> tuple[float, set[int]]:
    """Calibrate on alternating placements; return ``(q, evaluation indices)``.

    The split is deterministic (even indices calibrate, odd evaluate), so a
    seeded audit reproduces both the calibration set and the q.  Calibration
    residuals are ``|mean of n samples - twin makespan|`` for the *calibrating*
    placements; the evaluation placements are then scored with an interval
    ``estimate +/- q``.
    """
    count = len(candidate_set)
    if count < 4:
        raise ExternalArmError(
            "split conformal needs at least four placements to calibrate and "
            "evaluate"
        )
    calibration = set(range(0, count, 2))
    evaluation = set(range(1, count, 2))
    residuals: list[float] = []
    for index in sorted(calibration):
        truth = candidate_set.makespans_ms[index]
        mean = statistics.fmean(
            rng.gauss(truth, sigma_ms) for _ in range(n_samples)
        )
        residuals.append(abs(mean - truth))
    return conformal_quantile(residuals, alpha), evaluation


def simulate_rules(
    report: CertificateReport,
    candidate_set: CandidateSet,
    *,
    sigma_ms: float,
    n_samples: int = 4,
    alpha: float = 0.05,
    draws: int = 200,
    seed: int = 0,
    params: ModelParams = DEFAULT_PARAMS,
) -> dict[str, Any]:
    """Simulate the four statistical rules and the certificate on one set.

    Every rule sees the same noisy measurements in a draw, so a difference
    between rules is a difference in decision rule, not in data.  The
    certificate's verdict is the report's own; this function does not recompute
    it and refuses to audit a report whose recorded verdict is missing.
    """
    if draws < 1:
        raise ExternalArmError("draws must be a positive integer")
    if n_samples < 2:
        raise ExternalArmError("n_samples must be at least two for a variance")
    if sigma_ms < 0.0 or not math.isfinite(sigma_ms):
        raise ExternalArmError("sigma_ms must be finite and non-negative")
    verdict = str((getattr(report, "detail", {}) or {}).get("separation", ""))
    if verdict not in {"separable", "undetermined", "none"}:
        raise ExternalArmError(
            "the report carries no three-state separation verdict; rebuild it "
            "with pramana.certify(detail=True)"
        )
    certificate_commit = verdict == "separable"
    floor_ms = float(report.mdd_ms)
    truth = tuple(float(value) for value in candidate_set.makespans_ms)
    count = len(truth)
    oracle = min(range(count), key=lambda index: truth[index])

    rng = random.Random(int(seed))
    q, conformal_eval = _conformal_calibration(
        candidate_set,
        sigma_ms=sigma_ms,
        n_samples=n_samples,
        alpha=alpha,
        rng=rng,
    )

    # Per-rule accumulators.
    commits = {rule: 0 for rule in RULES}
    refusals = {rule: 0 for rule in RULES}
    equivalents = {rule: 0 for rule in RULES}
    regrets: dict[str, list[float]] = {rule: [] for rule in RULES}
    exact_flips = {rule: 0 for rule in RULES}
    material_flips = {rule: 0 for rule in RULES}
    oracle_hits = {rule: 0 for rule in RULES}
    near_optimal = {rule: 0 for rule in RULES}
    coverage_hits = 0
    coverage_total = 0

    def record(rule: str, chosen: int, committed: bool) -> None:
        if not committed:
            refusals[rule] += 1
            return
        commits[rule] += 1
        regret = truth[chosen] - truth[oracle]
        regrets[rule].append(regret)
        # A different placement with the same makespan is not a rank flip; only
        # a strictly worse committed placement is.  Comparing indices instead
        # would count an arbitrary tie-break as a failure and overstate every
        # rule's flip rate on sets with symmetric placements.
        if regret > 1.0e-9:
            exact_flips[rule] += 1
        else:
            oracle_hits[rule] += 1
        if regret > floor_ms:
            material_flips[rule] += 1
        else:
            near_optimal[rule] += 1

    for _ in range(draws):
        samples = [
            [rng.gauss(truth[index], sigma_ms) for _ in range(n_samples)]
            for index in range(count)
        ]
        means = [statistics.fmean(row) for row in samples]
        sds = [statistics.stdev(row) for row in samples]
        order = sorted(range(count), key=lambda index: (means[index], index))
        best, second = order[0], order[1]

        # naive argmin
        record("naive", best, True)

        # significance test on the two best measured placements
        _, _, _, p_value = _two_sample_test(samples[best], samples[second])
        if p_value < alpha and means[best] < means[second]:
            record("significance", best, True)
        else:
            refusals["significance"] += 1

        # TOST at the detection floor
        diff, se, df, _ = _two_sample_test(samples[best], samples[second])
        if se == 0.0:
            ci_low = ci_high = diff
        else:
            critical = student_t_quantile(1.0 - alpha, df)
            ci_low, ci_high = diff - critical * se, diff + critical * se
        inside_margin = ci_low >= -floor_ms and ci_high <= floor_ms
        excludes_zero = ci_low > 0.0 or ci_high < 0.0
        if inside_margin:
            equivalents["tost"] += 1
            refusals["tost"] += 1
        elif excludes_zero and diff < 0.0:
            record("tost", best, True)
        else:
            refusals["tost"] += 1

        # split conformal: rank only if the best interval is disjoint from and
        # below the runner-up's interval.
        intervals = [
            (means[index] - q, means[index] + q) for index in range(count)
        ]
        if intervals[best][1] < intervals[second][0]:
            record("conformal", best, True)
        else:
            refusals["conformal"] += 1
        for index in sorted(conformal_eval):
            coverage_total += 1
            if intervals[index][0] <= truth[index] <= intervals[index][1]:
                coverage_hits += 1

        # certificate: rank only when the report says the set is separable
        if certificate_commit:
            record("certificate", best, True)
        else:
            refusals["certificate"] += 1

    summaries = {
        rule: _summarise(
            rule,
            draws=draws,
            commits=commits[rule],
            refusals=refusals[rule],
            equivalent=equivalents[rule],
            regrets=regrets[rule],
            exact_flips=exact_flips[rule],
            material_flips=material_flips[rule],
            oracle_hits=oracle_hits[rule],
            near_optimal=near_optimal[rule],
            coverage_hits=coverage_hits if rule == "conformal" else None,
            coverage_total=coverage_total if rule == "conformal" else None,
        )
        for rule in RULES
    }
    return {
        "verdict": verdict,
        "certificate_separable": bool(certificate_commit),
        "floor_ms": floor_ms,
        "sigma_ms": float(sigma_ms),
        "n_samples": int(n_samples),
        "alpha": float(alpha),
        "draws": int(draws),
        "seed": int(seed),
        "placements": count,
        "sampled": candidate_set.sampled,
        "conformal_q_ms": q,
        "conformal_calibration_placements": len(candidate_set) - len(conformal_eval),
        "conformal_evaluation_placements": len(conformal_eval),
        "conformal_coverage_samples": coverage_total,
        "conformal_coverage_reliable": coverage_total >= 200,
        "rules": {rule: summary.to_dict() for rule, summary in summaries.items()},
    }


# ---------------------------------------------------------------------------
# arm audit
# ---------------------------------------------------------------------------


def audit_decision(
    report: CertificateReport,
    candidate_set: CandidateSet,
    decision: ArmDecision,
    *,
    graph: TaskGraph,
    snapshot: TwinSnapshot,
    params: ModelParams = DEFAULT_PARAMS,
) -> dict[str, Any]:
    """Score one arm's decision against the report and the twin's ground truth.

    A placement inside the certified set gets a true regret against that set's
    oracle.  A placement outside the set is evaluated directly and flagged: for
    a sampled certificate the set is only a sample, so "outside" is not
    automatically wrong, but the certificate's verdict does not apply to it and
    the row must not be pooled with in-set rows.
    """
    truth = candidate_set.makespans_ms
    oracle = candidate_set.oracle_ms
    index = candidate_set.index_of(decision.placement)
    if index is None:
        makespan = evaluate_placement_ms(
            graph, decision.placement, snapshot.state, params=params
        )
        in_set = False
        regret = None
        gap = float(makespan - oracle)
    else:
        makespan = float(truth[index])
        in_set = True
        regret = float(makespan - oracle)
        gap = regret
    verdict = str((getattr(report, "detail", {}) or {}).get("separation", ""))
    return {
        "arm": decision.arm,
        "placement": dict(decision.placement),
        "makespan_ms": makespan,
        "oracle_ms": float(oracle),
        "in_certified_set": in_set,
        "regret_ms": regret,
        "gap_to_sample_oracle_ms": gap,
        "certificate_verdict": verdict,
        "committed_on_undetermined": (
            in_set and verdict == "undetermined"
        ),
        "committed_without_separable": (
            in_set and verdict != "separable"
        ),
        "decision_ms": float(decision.decision_ms),
        "security_violations": int(decision.security_violations),
        "deadline_ms": decision.deadline_ms,
        "deadline_met_estimate": decision.deadline_met_estimate,
        "notes": dict(decision.notes),
    }


def audit_arms(
    report: CertificateReport,
    candidate_set: CandidateSet,
    decisions: Sequence[ArmDecision],
    *,
    graph: TaskGraph,
    snapshot: TwinSnapshot,
    params: ModelParams = DEFAULT_PARAMS,
) -> list[dict[str, Any]]:
    """Audit a sequence of arm decisions; one row per arm."""
    rows = [
        audit_decision(
            report,
            candidate_set,
            decision,
            graph=graph,
            snapshot=snapshot,
            params=params,
        )
        for decision in decisions
    ]
    return rows


__all__ = [
    "RULES",
    "RuleSummary",
    "audit_arms",
    "audit_decision",
    "conformal_quantile",
    "normal_quantile",
    "simulate_rules",
    "student_t_cdf",
    "student_t_quantile",
]
