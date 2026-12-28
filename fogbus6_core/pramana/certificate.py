"""The identifiability certificate: decide what a workload can prove.

This module implements the slow-plane offline Decision Certificate. It
answers four independent questions about a ``(task graph, snapshot,
ControlSpec)`` triple **without running a policy**, so the answers cannot be
tuned to a policy outcome:

D1 -- placement identifiability
    Is the physical objective actually sensitive to placement? The placement
    range ``Delta`` is compared with a minimum detectable difference ``MDD``
    computed from the same design's noise model.

D2 -- objective identifiability
    Does the reward rank placements the way the objective does? Two numbers:
    shaping dominance ``kappa`` and ordinal alignment ``rho``.

Shield feasibility ``Y_shield``
    Can the strict, capacity-normalised load bound of Section 4.3 be met at all
    along a sequential placement?

The fifth condition of Section 4.4's ``CertValid`` (a non-empty
security-verified actor set) is enforced by construction: an empty feasible set
raises rather than producing a certificate.

Units
-----
Every ``_ms`` suffix is milliseconds, ``_bytes`` bytes,
``_bytes_per_ms`` bytes per millisecond. ``kappa``, ``rho`` and ``Y_shield``
are dimensionless. Loads ``L_j`` are dimensionless work-per-service-rate (they
are *not* clipped to ``[0, 1]``; see :func:`fogbus6_core.twin.projected_loads`).

Delta is an interval, and that is the point
-------------------------------------------
Single-size workflow logs cannot distinguish whether a micro-chain placement
range is ``0.0025 ms`` or ``0.26-0.32 ms``. The diagnosis is structural rather
than statistical: the two numbers arise from the same logs under two
*functional forms* of host heterogeneity, both of which fit placement-only data.

1. **Multiplicative rates on execution time.** A service rate ``mu_j``
   multiplies the task's execution cost, so the placement range scales with the
   per-task compute only. With the deployed 8 us tasks and the trace-fitted
   rate spread this gives ``Delta ~ 0.0025 ms``.
2. **Additive host effects on the per-task overhead.** The host changes the
   fixed per-task dispatch/IPC cost (0.885 ms in the session that fitted
   ``DISPATCH_MS``, 2.26 ms in the calibrated continuum session) rather
   than the 8 us of work. This gives ``Delta ~ 0.29 ms``.

Both are consistent with any experiment that varies *placement* only, because
placement varies which host factor is applied but never the coefficient it
multiplies. The discriminating variable is **task size**. Therefore this module
computes ``Delta`` under both forms and reports ``[min, max]`` as
``delta_lower_ms`` / ``delta_upper_ms`` with ``delta_basis="bounded"``; the two
point values and the parameters behind them are recorded in ``detail``.

Consequence for the verdict: ``CertificateReport.separable`` tests the *lower*
bound, so a workload whose two forms straddle the detection floor is **not**
separable and is reported with ``detail["separation"] == "undetermined"``,
naming the two bounds in the failure string. That is the honest verdict: the
certificate cannot decide, and only a compute sweep can.

Scope of the interval, stated so it cannot be over-read: the two bounds are the
ranges of the **two named forms**. A third attribution -- the host factor
multiplying a convex mixture of the execution and overhead coefficients -- need
not land inside the interval, because the placement range is a convex function
of that coefficient and a convex function can dip between its endpoints
(``detail["delta"]["interval_scope"]`` says so in every artefact). The interval
is therefore a statement about the two forms the blueprint's placement data
admit, and ``separable`` is a claim about those two, not about every model that
could be written down.

A caller who supplies a measured ``Delta`` (``delta_override_ms``) or who
deliberately pins one form (``delta_basis="model_multiplicative_rate"`` /
``"model_additive_overhead"``) gets a point certificate. **A point certificate
is a claim about one form**, it is recorded verbatim in
``detail["delta"]["pinned_form"]``, and it is exactly the mistake that made the
single-form models unresolvable -- so it is available but never the default.

The two forms, precisely
------------------------
Let ``r_j = max_k mu_k / mu_j >= 1`` be host ``j``'s slow-down relative to the
fastest actor, and ``delta_disp`` the per-task dispatch cost
(``ModelParams.dispatch_ms``). Writing ``W_v`` for the task's own demand and
``Q_v`` for the queue-plus-sibling-contention work at ``v``:

* form A (``model_multiplicative_rate``) is the twin exactly:
  ``T_comp(v, j) = delta_disp + (q_j + W_v + gamma * sum_sib W_u) / mu_j``.
  Evaluated by ``evaluate_makespan`` against the snapshot's own state.
* form B (``model_additive_overhead``) is the same recurrence with the host
  factor moved off the quotient and onto the fixed per-task cost:
  ``T_comp(v, j) = delta_disp * r_j + (q_j + W_v + gamma * sum_sib W_u)``.
  It is evaluated through the *same* ``evaluate_makespan`` by passing a state
  whose service rates are all 1.0 and ``queue_wait_override_ms[j] =
  q_j + delta_disp * (r_j - 1)`` -- the twin's documented "per-host wall-clock
  wait" override is exactly the additive per-task term, so no second
  recurrence is invented here.

Only the product ``delta_disp * (r_max - r_min)`` is identified by
placement-only data. ``detail["delta"]["per_task_host_spread_ms"]`` reports it
(~0.073 ms/task for the deployed trace) so an independent reader can check the form-B
range against the trace rather than against whichever per-task scale happened
to be in the model.

Ordinal alignment (rho): the sign convention is load-bearing
------------------------------------------------------------
``rho`` is the concordance rate over **comparable ordered pairs** of distinct
feasible placements. A pair is comparable when ``dJ != 0``; it is
**concordant when ``dR != 0`` and ``sgn(dR) == -sgn(dJ)``**. The opposite sign
is correct: the reward is a benefit (higher is better) while ``J`` is a cost
(lower is better), so agreement means the two differences carry opposite signs,
and reward ties on distinct makespan (``dJ != 0, dR == 0``) count inside the
comparable set as non-concordant (``conc = 0``). Written the other way round, a
reward that prefers slower placements or collapses to a constant would score as
aligned. Every certificate records the counts behind the rate (``comparable``,
``concordant``, ``discordant``, ``tied_objective``, ``tied_reward``,
``tied_both``) and the accounting identity

    considered = comparable + tied_objective

so an auditor can inspect every tie category from the artefact.

MDD: two statistics, both reported
----------------------------------
MDD is the minimum detectable difference of the design's cell means:

    MDD_z = (z_{1-alpha/(2m)} + z_{1-beta}) * sqrt(2) * s_cell
    s_cell = sqrt(sigma_seed_ms**2 + sigma_ep_ms**2 / n_s)

with ``m = K(K-1)/2`` comparisons among ``K`` policies, ``n_s`` samples per
placement, ``sigma_ep_ms`` one request's within-placement standard deviation,
and ``sigma_seed_ms`` the *between-run component of the cell mean*. The
a Bonferroni bound is simpler and strictly more conservative than Sidak; it is a
**Bonferroni** correction and is called that here. Because the paper's Section
5.3.3 asks for the Tukey studentized-range form in the same table, both are
computed:

    MDD_q = (q_{1-alpha; K, nu} / sqrt(2) + z_{1-beta}) * sqrt(2) * s_cell

with ``nu = K (n_s - 1)`` within-cell degrees of freedom and ``q`` the
studentized range quantile (computed here by quadrature of the exact
distribution, validated in the tests against published tables). The two forms
coincide at ``K = 2``, ``nu = inf`` because ``q_{1-alpha; 2, inf} = sqrt(2) *
z_{1-alpha/2}``; for ``K > 2`` the studentized-range value is the larger of the
two. ``mdd_ms`` (the value the D1 verdict uses) is always the Bonferroni-z
form, which is the definition Section 4.2 specifies; ``mdd_statistic="both"``
and ``detail["mdd"]`` carry both numbers plus the intermediate quantities.

Two details of ``s_cell`` are load-bearing. First, the between-run component
enters the cell-mean standard error **once**: averaging more samples inside a
run shrinks ``sigma_ep**2 / n_s`` and cannot shrink ``sigma_seed**2``
(``s = sqrt(sigma_seed**2 + sigma_ep**2 / n_e)``, with the two-sample factor
``sqrt(2)`` written out here). Multiplying a combined within-run standard
deviation by ``sqrt(2 / n_s)`` would divide the between-run component by ``n_s``
as well and understate the floor. Second, with ``sigma_seed_ms = None`` the seed
term is zero and ``s_cell`` collapses to ``sigma_ep / sqrt(n_s)``, so ``MDD_z``
is algebraically the within-placement value ``(z) * sigma_ep * sqrt(2 / n_s)``.

``sigma_seed_ms`` is *not* derivable from the workload and design: it is a
property of the learner on the workload and has to be piloted -- so it is an
explicit optional argument and its absence is recorded as
``sigma_seed_source="absent"`` with an explicit optimism warning, never
silently assumed to be zero-as-measured.

Y_shield: the strict rule and degenerate-fallback pitfall
-------------------------------------------------------
``Y_shield`` is the fraction of sequential task steps at which the *strict*
bound of Section 4.3 is met by at least one actor. The blueprint's Section 4.3
conflates two different sets under one symbol, so all of them are computed and
exactly one decides, named by ``certify(..., shield_yield_rule=...)``:

* the **capacity rule** (``"capacity"``): ``N_strict(k) = {j in N_sec : L_j(k)
  <= epsilon_load}``, where ``L_j(k)`` is the projected load of ``j`` after
  placing task ``k`` on it -- a wall-clock utilisation ``(q_j + placed demand) /
  (mu_j * capacity_ms_j)`` when every verified host declares a capacity, and the
  blueprint's bare ``(q_j + placed demand) / mu_j`` otherwise. ``detail["shield"]
  ["load_normalisation"]`` records which, because the two do not mean the same
  thing.
* the **imbalance rule** (``"imbalance"``):
  ``C_load(j) = std(L) / (mean(L) + delta_0)`` of the projected load vector,
  which the blueprint writes as a scalar and then indexes by actor.
* the **normalised rule** (``"normalised"``, the default): the scheduler's own
  ``TwinShield`` admission statistic, so the certificate and the runtime cannot
  drift apart on what "feasible" means.

``CertificateReport.shield_yield`` carries the value of the rule named by
``shield_yield_rule`` -- not the capacity rule -- and the failure string in
``failures`` is built from **that rule's own** per-step evidence (its miss list
and the least-loaded candidate at those steps), because a diagnosis drawn from a
different rule contradicts the number it is explaining.

No quantile fallback is applied to either: the fallback is the shield's job
(TwinShield), and including it would make ``Y_shield`` equal to 1.0 by construction and
the condition vacuous.

A raw-load imbalance rule over heterogeneous tiers can bind on only
1.5%-9.4% of steps. ``C_load`` of a load vector with one non-zero entry out of
``N`` is ``sqrt(N-1)`` -- 1.41 for three actors, 2.24 for six -- and
``epsilon_load`` is a ratio in ``[0, 1]``, so the strict set under that criterion
is *unsatisfiable at the first placement of every episode*, whatever the policy
does. That is a property of the criterion, not of the workload, and reporting
``imbalance_yield_fraction`` alongside the capacity yield makes the difference
checkable instead of arguable.

Sampling caveat
---------------
When ``N**T`` exceeds ``placement_sample_limit`` the space is sampled and the
fact is recorded in ``detail["placement_set"]["sampling"]``. A sample range can
only **understate** the true range. For D1 that is the *safe* direction for
acceptance (a sampled certificate can fail separability spuriously, never pass
it spuriously) and the *unsafe* direction for concluding that a workload has no
headroom. A rejection decided on a sampled instance is therefore not evidence
about the workload.

Contract-mandated sentinel
--------------------------
``kappa`` is ``+inf`` when ``spread(C_phys) == 0``, but
``CertificateReport`` requires a finite non-negative value and ``rho`` in
``[0, 1]``. Unbounded / undefined values are therefore reported as
``KAPPA_UNBOUNDED`` and ``0.0`` respectively, flagged in ``detail``, and made
into a named failure -- never silently as a passing number.
"""

from __future__ import annotations

import functools
import math
import random
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from statistics import NormalDist
from time import perf_counter
from typing import Any

import numpy as np

from fogbus6_core.contracts import (
    PHYSICAL_TERMS,
    SHAPING_TERMS,
    CertificateReport,
    ContinuumState,
    ControlSpec,
    NodeState,
    Placement,
    TwinSnapshot,
    resolve_tier_allow_list,
    tier_mask_key,
)
from fogbus6_core.twin import (
    DEFAULT_PARAMS,
    DegenerateBandwidthError,
    MissingLinkError,
    ModelParams,
    TaskGraph,
    effective_parallelism,
    projected_loads,
)

__all__ = [
    "ALTERNATIVE_FORMS",
    "DEFAULT_ALPHA",
    "DEFAULT_AMDAHL_ETA",
    "DEFAULT_AMDAHL_MU_REF",
    "FORM_ADDITIVE",
    "FORM_AMDAHL",
    "FORM_MULTIPLICATIVE",
    "LOAD_NORMALISATION_CAPACITY",
    "LOAD_NORMALISATION_RATE",
    "DEFAULT_PLACEMENT_LIMIT",
    "DEFAULT_POWER",
    "IMBALANCE_SCALES",
    "KAPPA_MAX",
    "KAPPA_UNBOUNDED",
    "MAX_PAIRS",
    "MDD_DECIDES",
    "PHYSICAL_TERMS",
    "RHO_MIN",
    "SAMPLING_STRATEGIES",
    "SHAPING_TERMS",
    "SHIELD_YIELD_MIN",
    "SHIPPED_REWARD_WEIGHTS",
    "CertificationError",
    "DeltaInterval",
    "MddReport",
    "ObjectiveCondition",
    "PlacementMetrics",
    "PlacementSpaceError",
    "PlacementSet",
    "ShieldReport",
    "bonferroni_z_mdd",
    "certify",
    "certify_objective",
    "feasible_hosts",
    "minimum_detectable_difference",
    "net_policy_gain",
    "normal_quantile",
    "placement_metrics",
    "placement_space_size",
    "reward_cost_terms",
    "shield_feasibility",
    "studentized_range_cdf",
    "studentized_range_quantile",
    "studentized_range_mdd",
]

# ---------------------------------------------------------------------------
# constants, each with the provenance of its value
# ---------------------------------------------------------------------------

#: Family-wise significance level of the D1 test (blueprint Section 4.2, and
#: the standard default).
DEFAULT_ALPHA: float = 0.05

#: Power of the D1 test; ``beta = 1 - power`` enters the MDD as ``z_{1-beta}``.
#: 0.8 is the conventional statistical power target.
DEFAULT_POWER: float = 0.8

#: Acceptance thresholds, duplicated from
#: ``intelligence.verifier_loop.CertificatePolicy`` **deliberately**: this module
#: must not import the verifier (the loop injects a certifier, and a cycle would
#: invert that). ``tests/test_fogbus6_pramana.py`` asserts the two agree, so the
#: duplication cannot drift.
KAPPA_MAX: float = 1.0
RHO_MIN: float = 0.90
#: Default threshold for the shield-feasibility condition.
#:
#: The blueprint proposes 0.95, and that number cannot be met by any of the three
#: rules on a continuum with three or more actors at ``epsilon_load < 1``:
#:
#: * the raw CoV bound is unsatisfiable in ``[0, 1]`` at all (measured yield 0.00
#:   on W1 at every epsilon, because the statistic peaks at ``sqrt(N - 1)``);
#: * the capacity-utilisation bound never binds while the accounting window dwarfs
#:   a task's demand (measured yield 1.00, i.e. vacuous);
#: * the normalised rule binds from the second placement step onward, which caps
#:   the strict rate at ``(steps - 1) / steps`` for a well-behaved policy -- 0.75
#:   on a four-task request, 0.875 on an eight-task one.
#:
#: The default is therefore 0.0: the condition is opt-in, and an experiment that
#: wants a threshold takes it from the measured distribution rather than from a
#: number chosen before the distribution was seen. E2 reports that distribution.
SHIELD_YIELD_MIN: float = 0.0

#: Report value for a mathematically infinite ``kappa``.
#:
#: ``CertificateReport.__post_init__`` requires ``kappa`` to be finite and
#: non-negative, so the correct answer (``+inf`` when the objective-derived cost
#: is constant across placements) cannot be reported as itself. 1e12 is larger
#: than any ratio a finite workload produces and small enough to stay a float;
#: ``detail["objective"]["kappa_unbounded"]`` records that it is a sentinel.
KAPPA_UNBOUNDED: float = 1e12

#: Default cap on the number of placements evaluated.
#:
#: 4096 is the default ``sample_limit`` (``experiments/pramana/
#: certificate.py``). A full enumeration of 4096 placements costs a fraction of
#: a second; beyond that the caller must ask for sampling explicitly by passing
#: a limit, which is recorded in the certificate.
DEFAULT_PLACEMENT_LIMIT: int = 4096

#: Hard ceiling on the *enumerated* space when the caller passes no limit.
#:
#: ``N**T`` for the largest synthesizer point is ``6**8 = 1_679_616``; evaluating
#: that many placements would take minutes. Above this ceiling ``certify``
#: raises and tells the caller to pass ``placement_sample_limit`` (i.e. to ask
#: for sampling), because a silent fall-back to sampling would hide the sampling
#: caveat from the artefact.
HARD_ENUMERATION_CEILING: int = 4 * DEFAULT_PLACEMENT_LIMIT

#: Maximum size of the ordered-pair set walked when computing ``rho``.
#:
#: 200_000 is the default ``max_pairs``. Above it the pair set is sampled
#: uniformly with replacement and the fact
#: is recorded.
MAX_PAIRS: int = 200_000

#: Which of the two MDD statistics decides the D1 verdict.
#:
#: Section 4.2 defines D1 against ``MDD_z``, so the Bonferroni-z value decides
#: and the studentized-range value is reported alongside it (Section 5.3.3's
#: "both numbers in a single table").
MDD_DECIDES: str = "bonferroni_z"

#: Reward terms that are objective-derived, keyed as they are in ``ControlSpec``
#: and in the shipped reward (``containers/master/sources/sec_conec_drl/
#: reward.py``). Each maps a metric to ``log1p(metric / time_scale_ms)``.
#:
#: The tuples themselves are defined in :mod:`fogbus6_core.contracts` (beside
#: ``ControlSpec``) so that an advisor validating a model reply and this
#: certifier rejecting it cannot disagree about the vocabulary. They are
#: re-exported here because this is where callers have always imported them.

#: The shipped reward weights (``sec_conec_drl/config.py`` lines 147-154), for
#: callers that want to certify the deployed reward without constructing a
#: ``ControlSpec``. Values are copied, not imported: this package must not depend
#: on the container tree.
SHIPPED_REWARD_WEIGHTS: Mapping[str, float] = {
    "response": 1.0,
    "processing": 0.15,
    "network": 0.20,
    "imbalance": 0.25,
    "overload": 0.50,
}

#: Default Amdahl CPU-elasticity parameter ``eta in (0, 1]`` for
#: :data:`FORM_AMDAHL` (50% rate-elastic CPU fraction, 50% fixed-rate
#: memory/I/O fraction anchored at :data:`DEFAULT_AMDAHL_MU_REF`).
DEFAULT_AMDAHL_ETA: float = 0.50

#: Default reference service rate ``mu_ref > 0`` for :data:`FORM_AMDAHL`.
DEFAULT_AMDAHL_MU_REF: float = 1.0

#: Supported placement-sampling strategies when ``space > placement_sample_limit``.
SAMPLING_STRATEGIES: tuple[str, ...] = ("stratified", "uniform")

#: Supported secondary model forms paired with :data:`FORM_MULTIPLICATIVE` when
#: ``delta_basis`` is ``None`` (bounded interval).
ALTERNATIVE_FORMS: tuple[str, ...] = ("amdahl", "additive")

#: Supported load-imbalance scales for offline objective certification:
#:
#: * ``"normalized"`` (default): ``iota_elig(L) = (1 / sqrt(n_eff - 1)) *
#:   std(L) / mean(L)`` clamped to ``[0, 1]``, matching ``TwinShield``
#:   Definition 6 so ``kappa`` and ``w_i`` are invariant to cluster size ``N``.
#: * ``"raw_cov"``: unnormalized ``std(L) / mean(L)`` used by legacy ``ReinFog``
#:   (``SHIPPED_REWARD_WEIGHTS``), equivalent to multiplying ``w_i`` by
#:   ``sqrt(n_eff - 1)``.
IMBALANCE_SCALES: tuple[str, ...] = ("normalized", "raw_cov")

#: The blueprint's ``delta_0`` in ``C_load = std(L) / (mean(L) + delta_0)``.
#:
#: 0.0 is safe *because* the candidate's own demand is always included in the
#: projected vector, so ``mean(L) > 0`` at every step this module evaluates. The
#: guard in ``_normalised_imbalance`` raises rather than dividing by zero if that
#: ever stops holding. The blueprint does not give a value for ``delta_0``.
LOAD_IMBALANCE_OFFSET: float = 0.0

_NORMAL = NormalDist()
_SQRT2 = math.sqrt(2.0)


# ---------------------------------------------------------------------------
# errors
# ---------------------------------------------------------------------------


class CertificationError(ValueError):
    """A certificate cannot be issued for the supplied inputs.

    Raised instead of returning a report with invented numbers: an empty
    feasible set, a malformed design parameter, or an unknown reward term are
    all conditions under which the certificate's quantities are undefined.
    """


class PlacementSpaceError(CertificationError):
    """The feasible placement space is too large to enumerate.

    The caller must pass ``placement_sample_limit`` to ask for sampling
    explicitly; the certificate will then record that it sampled.
    """


# ---------------------------------------------------------------------------
# normal quantiles and the two MDD statistics
# ---------------------------------------------------------------------------


def normal_quantile(p: float) -> float:
    """Inverse standard normal CDF, by ``statistics.NormalDist``.

    Exact to double precision via rational approximation rather than bisection-on-erf
    helper. Raises ``CertificationError`` for ``p`` outside ``(0, 1)``.
    """
    if not 0.0 < p < 1.0:
        raise CertificationError(f"normal quantile needs 0 < p < 1, got {p!r}")
    return float(_NORMAL.inv_cdf(p))


def _log_gamma_normaliser(df: float) -> float:
    """``-lgamma(df/2)``: the part of the chi-square normaliser that is fixed."""
    return -math.lgamma(0.5 * df)


def _gamma_p(a: float, x: float, log_gamma: float) -> float:
    """Regularised lower incomplete gamma ``P(a, x)`` by its series."""
    if x <= 0.0:
        return 0.0
    ap = a
    total = 1.0 / a
    delta = total
    # 5000 terms is two orders beyond what the series needs for double precision
    # at any (a, x) this module produces; the cap is a guard, not a tolerance.
    for _ in range(5000):
        ap += 1.0
        delta *= x / ap
        total += delta
        if abs(delta) < abs(total) * 1e-15:
            break
    return total * math.exp(-x + a * math.log(x) + log_gamma)


def _gamma_q(a: float, x: float, log_gamma: float) -> float:
    """Regularised upper incomplete gamma ``Q(a, x)`` by its continued fraction."""
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for index in range(1, 5000):  # same guard as the series above
        an = -index * (index - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return math.exp(-x + a * math.log(x) + log_gamma) * h


def chi_square_cdf(x: float, df: float) -> float:
    """``P(X <= x)`` for ``X ~ chi2(df)``, i.e. ``P(df/2, x/2)``."""
    if df <= 0.0:
        raise CertificationError(f"chi-square df must be positive, got {df!r}")
    if x <= 0.0:
        return 0.0
    a = 0.5 * df
    half = 0.5 * x
    log_gamma = _log_gamma_normaliser(df)
    if half < a + 1.0:
        return _gamma_p(a, half, log_gamma)
    return 1.0 - _gamma_q(a, half, log_gamma)


def chi_square_quantile(p: float, df: float) -> float:
    """Inverse chi-square CDF: bisection from a Wilson-Hilferty bracket.

    The bracket is only a starting point; the returned value is the bisection
    limit to a relative tolerance of 1e-13, and the tests pin it against
    published table values (e.g. ``chi2(0.95, 10) = 18.307038``).
    """
    if not 0.0 < p < 1.0:
        raise CertificationError(
            f"chi-square quantile needs 0 < p < 1, got {p!r}"
        )
    a = 2.0 / (9.0 * df)
    z = normal_quantile(p)
    shifted = 1.0 - a + z * math.sqrt(a)
    estimate = df * shifted**3
    if not (estimate > 0.0) or not math.isfinite(estimate):
        estimate = min(1e-6, df)
    low = estimate / 8.0
    high = estimate * 8.0
    while low > 1e-300 and chi_square_cdf(low, df) > p:
        low *= 0.125
    if chi_square_cdf(low, df) > p:
        low = 1e-300
    for _ in range(200):  # 8**200 is far past any representable quantile
        if chi_square_cdf(high, df) >= p:
            break
        high *= 8.0
    else:  # pragma: no cover - unreachable for a monotone CDF
        raise CertificationError(
            f"chi-square bracket for p={p!r}, df={df!r} did not close"
        )
    # 80 halvings take any bracket this module opens to machine precision.
    for _ in range(80):
        middle = 0.5 * (low + high)
        if chi_square_cdf(middle, df) < p:
            low = middle
        else:
            high = middle
        if high - low <= 1e-13 * max(1.0, high):
            break
    return 0.5 * (low + high)


@dataclass(frozen=True, slots=True)
class _RangeTable:
    """Tabulated CDF of the range of ``k`` standard normals, on a grid."""

    radius: np.ndarray
    cdf: np.ndarray


_ERF_A = (
    3.16112374387056560e00,
    1.13864154151050156e02,
    3.77485237685302021e02,
    3.20937758913846947e03,
    1.85777706184603153e-1,
)
_ERF_B = (
    2.36012909523441209e01,
    2.44024637934444173e02,
    1.28261652607737228e03,
    2.84423683343917062e03,
)
_ERF_C = (
    5.64188496988670089e-1,
    8.88314979438837594e00,
    6.61191906371416295e01,
    2.98635138197400131e02,
    8.81952221241769090e02,
    1.71204761263407058e03,
    2.05107837782607147e03,
    1.23033935479799725e03,
    2.15311535474403846e-8,
)
_ERF_D = (
    1.57449261107098347e01,
    1.17693950891312499e02,
    5.37181101862009858e02,
    1.62138957456669019e03,
    3.29079923573345963e03,
    4.36261909014324716e03,
    3.43936767414372164e03,
    1.23033935480374942e03,
)
_ERF_P = (
    3.05326634961232344e-1,
    3.60344899949804439e-1,
    1.25781726111229246e-1,
    1.60837851487422766e-2,
    6.58749161529837803e-4,
    1.63153871373020978e-2,
)
_ERF_Q = (
    2.56852019228982242e00,
    1.87295284992346047e00,
    5.27905102951428412e-1,
    6.05183413124413191e-2,
    2.33520497626869185e-3,
)
_INV_SQRT_PI = 1.0 / math.sqrt(math.pi)


def _erf_vec(values: np.ndarray) -> np.ndarray:
    """Vectorized float64 error function (Cody rational Chebyshev, < 1e-15)."""
    arr = np.asarray(values, dtype=np.float64)
    ax = np.abs(arr)
    out = np.ones_like(ax)
    m1 = ax <= 0.46875
    if np.any(m1):
        y = ax[m1]
        y2 = y * y
        num = (
            (((_ERF_A[4] * y2 + _ERF_A[0]) * y2 + _ERF_A[1]) * y2 + _ERF_A[2])
            * y2
            + _ERF_A[3]
        )
        den = (
            (((y2 + _ERF_B[0]) * y2 + _ERF_B[1]) * y2 + _ERF_B[2]) * y2
            + _ERF_B[3]
        )
        out[m1] = y * (num / den)
    m2 = (~m1) & (ax <= 4.0)
    if np.any(m2):
        y = ax[m2]
        num = (
            (((((((_ERF_C[8] * y + _ERF_C[0]) * y + _ERF_C[1]) * y + _ERF_C[2]) * y
                + _ERF_C[3]) * y + _ERF_C[4]) * y + _ERF_C[5]) * y + _ERF_C[6]) * y
            + _ERF_C[7]
        )
        den = (
            (((((((y + _ERF_D[0]) * y + _ERF_D[1]) * y + _ERF_D[2]) * y
                + _ERF_D[3]) * y + _ERF_D[4]) * y + _ERF_D[5]) * y + _ERF_D[6]) * y
            + _ERF_D[7]
        )
        out[m2] = 1.0 - np.exp(-y * y) * (num / den)
    m3 = (ax > 4.0) & (ax < 26.543)
    if np.any(m3):
        y = ax[m3]
        inv_y2 = 1.0 / (y * y)
        num = (
            ((((_ERF_P[5] * inv_y2 + _ERF_P[0]) * inv_y2 + _ERF_P[1]) * inv_y2
              + _ERF_P[2]) * inv_y2 + _ERF_P[3]) * inv_y2
            + _ERF_P[4]
        )
        den = (
            ((((inv_y2 + _ERF_Q[0]) * inv_y2 + _ERF_Q[1]) * inv_y2
              + _ERF_Q[2]) * inv_y2 + _ERF_Q[3]) * inv_y2
            + _ERF_Q[4]
        )
        erfc = (np.exp(-y * y) / y) * (_INV_SQRT_PI - inv_y2 * (num / den))
        out[m3] = 1.0 - erfc
    return np.copysign(out, arr)


def _normal_pdf(values: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * values * values) / math.sqrt(2.0 * math.pi)


def _normal_cdf(values: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + _erf_vec(values / _SQRT2))


def _chi_square_cdf_vec(x: np.ndarray, df: float) -> np.ndarray:
    """Vectorized chi-square CDF over a 1D float64 array."""
    a = 0.5 * df
    half = 0.5 * x
    log_gamma = _log_gamma_normaliser(df)
    out = np.zeros_like(x, dtype=np.float64)
    pos = half > 0.0
    m_ser = pos & (half < a + 1.0)
    m_cf = pos & (~m_ser)
    if np.any(m_ser):
        xs_s = half[m_ser]
        ap = a
        total = np.full_like(xs_s, 1.0 / a)
        delta = total.copy()
        for _ in range(5000):
            ap += 1.0
            delta *= xs_s / ap
            total += delta
            if np.all(np.abs(delta) < np.abs(total) * 1e-15):
                break
        out[m_ser] = total * np.exp(-xs_s + a * np.log(xs_s) + log_gamma)
    if np.any(m_cf):
        xs_c = half[m_cf]
        tiny = 1e-300
        b = xs_c + 1.0 - a
        c = np.full_like(xs_c, 1.0 / tiny)
        d = 1.0 / b
        h = d.copy()
        for idx in range(1, 5000):
            an = -idx * (idx - a)
            b = b + 2.0
            d = an * d + b
            d = np.where(np.abs(d) < tiny, tiny, d)
            c = b + an / c
            c = np.where(np.abs(c) < tiny, tiny, c)
            d = 1.0 / d
            delta = d * c
            h *= delta
            if np.all(np.abs(delta - 1.0) < 1e-15):
                break
        out[m_cf] = 1.0 - np.exp(-xs_c + a * np.log(xs_c) + log_gamma) * h
    return out


_RANGE_TABLES: dict[int, _RangeTable] = {}
_CHI_SQUARE_GRIDS: dict[float, np.ndarray] = {}

#: Radius grid resolution and quadrature order for the range CDF. 1201 points
#: over [0, 40] and 240 Gauss-Legendre nodes over [-9, 9] resolve the integrand
#: far below the 1e-3 accuracy the reported statistic needs (the tests pin the
#: resulting quantiles against published tables to 5e-4 relative).
_RANGE_POINTS: int = 1201
_RANGE_RADIUS: float = 40.0
_RANGE_NODES: int = 240

#: Number of probability grid points used for the chi-square mixture integral
#: that defines the studentized range. 512 midpoint nodes put the quantile
#: within 1e-4 relative of the published tables (tested); the grid is computed
#: once per ``df`` and cached, which is what keeps repeated certification cheap.
_CHI_SQUARE_GRID_POINTS: int = 512


def _range_table(k: int) -> _RangeTable:
    """``P(range of k iid N(0,1) <= r)`` tabulated on ``[0, 40]``.

    The integrand ``k * phi(z) * (Phi(z) - Phi(z - r))**(k-1)`` is analytic in
    both variables, so Gauss-Legendre converges geometrically. Tables are cached
    per ``k`` because E3 certifies thousands of workloads at one design.
    """
    if k < 2:
        raise CertificationError(f"the range statistic needs k >= 2, got {k!r}")
    cached = _RANGE_TABLES.get(k)
    if cached is not None:
        return cached
    nodes, weights = np.polynomial.legendre.leggauss(_RANGE_NODES)
    # [-9, 9] in z: phi(9) = 1e-18, so truncating there is below double
    # precision for an integrand bounded by phi.
    z = 9.0 * nodes
    weights = 9.0 * weights
    phi = _normal_pdf(z)
    phi_cdf = _normal_cdf(z)
    radius = np.linspace(0.0, _RANGE_RADIUS, _RANGE_POINTS)
    difference = phi_cdf[None, :] - _normal_cdf(z[None, :] - radius[:, None])
    power = np.clip(difference, 0.0, None) ** (k - 1)
    values = k * np.sum(phi[None, :] * power * weights[None, :], axis=1)
    table = _RangeTable(radius=radius, cdf=np.clip(values, 0.0, 1.0))
    _RANGE_TABLES[k] = table
    return table


def _chi_square_grid(df: float) -> np.ndarray:
    """Midpoint probability grid of ``chi2(df)`` quantiles, cached per ``df``."""
    cached = _CHI_SQUARE_GRIDS.get(df)
    if cached is not None:
        return cached
    count = _CHI_SQUARE_GRID_POINTS
    p = (np.arange(count, dtype=np.float64) + 0.5) / count
    z = np.fromiter(
        (_NORMAL.inv_cdf(float(pi)) for pi in p),
        dtype=np.float64,
        count=count,
    )
    a_wh = 2.0 / (9.0 * df)
    estimate = df * (1.0 - a_wh + z * math.sqrt(a_wh)) ** 3
    estimate = np.where((estimate > 0.0) & np.isfinite(estimate), estimate, min(1e-6, df))
    low = estimate / 8.0
    high = estimate * 8.0
    while True:
        mask = (low > 1e-300) & (_chi_square_cdf_vec(low, df) > p)
        if not np.any(mask):
            break
        low = np.where(mask, low * 0.125, low)
    low = np.where(_chi_square_cdf_vec(low, df) > p, 1e-300, low)
    for _ in range(200):
        mask = _chi_square_cdf_vec(high, df) < p
        if not np.any(mask):
            break
        high = np.where(mask, high * 8.0, high)
    for _ in range(80):
        mid = 0.5 * (low + high)
        less = _chi_square_cdf_vec(mid, df) < p
        low = np.where(less, mid, low)
        high = np.where(less, high, mid)
        if np.all(high - low <= 1e-13 * np.maximum(1.0, high)):
            break
    grid = 0.5 * (low + high)
    _CHI_SQUARE_GRIDS[df] = grid
    return grid


def studentized_range_cdf(q: float, k: int, df: float) -> float:
    """``P(Q <= q)`` for the studentized range with ``k`` groups and ``df``.

    The statistic is ``(max - min) / S`` for ``k`` iid standard normals and an
    independent ``S`` with ``S**2 ~ chi2(df)/df``. Conditioning on ``S = s``
    gives the range CDF at ``q * s``; the outer expectation is taken by the
    probability integral transform over ``chi2(df)``, which needs no density
    approximation. ``df = inf`` means ``S == 1`` and the answer is the range CDF
    directly (the analytically checkable case: ``q(0.95; 2, inf) = sqrt(2) *
    z_{0.975} = 2.771808``).
    """
    if k < 2:
        raise CertificationError(f"the range statistic needs k >= 2, got {k!r}")
    if q <= 0.0:
        return 0.0
    table = _range_table(k)
    if math.isinf(df):
        return float(np.interp(q, table.radius, table.cdf))
    if df <= 0.0:
        raise CertificationError(
            f"studentized range needs df > 0 (or inf), got {df!r}; with n_s = 1 "
            "there are no within-cell degrees of freedom"
        )
    scale = np.sqrt(_chi_square_grid(df) / df)
    radii = np.clip(q * scale, 0.0, _RANGE_RADIUS)
    return float(np.mean(np.interp(radii, table.radius, table.cdf)))


@functools.lru_cache(maxsize=512)
def _studentized_range_quantile_cached(p: float, k: int, df: float) -> float:
    low, high = 0.0, 1.0
    for _ in range(200):
        if studentized_range_cdf(high, k, df) >= p:
            break
        high *= 2.0
    else:  # pragma: no cover - the CDF reaches 1
        raise CertificationError(
            f"studentized range bracket for p={p!r}, k={k!r}, df={df!r} failed"
        )
    for _ in range(80):  # 80 halvings of a bracket of 1 is well below 1e-10
        middle = 0.5 * (low + high)
        if studentized_range_cdf(middle, k, df) < p:
            low = middle
        else:
            high = middle
        if high - low < 1e-10:
            break
    return 0.5 * (low + high)


def studentized_range_quantile(p: float, k: int, df: float) -> float:
    """Inverse studentized range CDF, by bisection on :func:`studentized_range_cdf`.

    Bisection rather than Newton because the CDF is flat-tailed: the quantile
    for small ``p`` is near 0 and Newton steps are unreliable there. 80
    bisections reach a 1e-10 absolute tolerance from a bracket of 1, and the
    tests pin the result against published Harter table values to 5e-4 relative.
    """
    if not 0.0 < p < 1.0:
        raise CertificationError(
            f"studentized range quantile needs 0 < p < 1, got {p!r}"
        )
    if k < 2:
        raise CertificationError(f"the range statistic needs k >= 2, got {k!r}")
    if not math.isinf(df) and df <= 0.0:
        raise CertificationError(
            f"studentized range needs df > 0 (or inf), got {df!r}; with n_s = 1 "
            "there are no within-cell degrees of freedom"
        )
    return _studentized_range_quantile_cached(float(p), int(k), float(df))


@functools.lru_cache(maxsize=512)
def _mdd_quantile_terms(
    n_samples: int, policies: int, alpha: float, power: float
) -> tuple[float, float, float, int, int]:
    """``(z_alpha, z_beta, q_alpha, comparisons, degrees_of_freedom)``.

    One place computes the four quantiles the two MDD statistics are built from,
    so the Bonferroni-z and studentized-range forms cannot drift apart on their
    multiplicity correction or their degrees of freedom.
    """
    comparisons = policies * (policies - 1) // 2
    z_alpha = normal_quantile(1.0 - alpha / (2.0 * comparisons))
    z_beta = normal_quantile(power)
    degrees = policies * (n_samples - 1)
    q_alpha = studentized_range_quantile(1.0 - alpha, policies, float(degrees))
    return z_alpha, z_beta, q_alpha, comparisons, degrees


@functools.lru_cache(maxsize=512)
def _bonferroni_z_mdd_cached(
    sigma_ms: float,
    n_samples: int,
    policies: int,
    alpha: float,
    power: float,
) -> tuple[float, float, float, float]:
    z_alpha, z_beta, _, comparisons, _ = _mdd_quantile_terms(
        n_samples, policies, alpha, power
    )
    value = (z_alpha + z_beta) * sigma_ms * math.sqrt(2.0 / n_samples)
    return value, z_alpha, z_beta, float(comparisons)


def bonferroni_z_mdd(
    *,
    sigma_ms: float,
    n_samples: int,
    policies: int,
    alpha: float = DEFAULT_ALPHA,
    power: float = DEFAULT_POWER,
) -> tuple[float, dict[str, float]]:
    """``MDD_z`` and the intermediate quantities, per blueprint Section 4.2."""
    _check_mdd_inputs(sigma_ms, n_samples, policies, alpha, power)
    value, z_alpha, z_beta, comparisons = _bonferroni_z_mdd_cached(
        float(sigma_ms), int(n_samples), int(policies), float(alpha), float(power)
    )
    return value, {
        "z_alpha": z_alpha,
        "z_beta": z_beta,
        "comparisons": comparisons,
    }


@functools.lru_cache(maxsize=512)
def _studentized_range_mdd_cached(
    sigma_ms: float,
    n_samples: int,
    policies: int,
    alpha: float,
    power: float,
) -> tuple[float, float, float, float]:
    _, z_beta, q_alpha, _, degrees = _mdd_quantile_terms(
        n_samples, policies, alpha, power
    )
    value = (q_alpha / _SQRT2 + z_beta) * sigma_ms * math.sqrt(2.0 / n_samples)
    return value, q_alpha, float(degrees), z_beta


def studentized_range_mdd(
    *,
    sigma_ms: float,
    n_samples: int,
    policies: int,
    alpha: float = DEFAULT_ALPHA,
    power: float = DEFAULT_POWER,
) -> tuple[float, dict[str, float]]:
    """``MDD_q``, the Tukey studentized-range form of the same quantity."""
    _check_mdd_inputs(sigma_ms, n_samples, policies, alpha, power)
    value, q_alpha, degrees, z_beta = _studentized_range_mdd_cached(
        float(sigma_ms), int(n_samples), int(policies), float(alpha), float(power)
    )
    return value, {
        "q_alpha": q_alpha,
        "degrees_of_freedom": degrees,
        "z_beta": z_beta,
    }


def _check_mdd_inputs(
    sigma_ms: float, n_samples: int, policies: int, alpha: float, power: float
) -> None:
    if isinstance(sigma_ms, bool) or not isinstance(sigma_ms, (int, float)):
        raise CertificationError(
            f"sigma_ep_ms must be numeric, got {type(sigma_ms).__name__}"
        )
    if not math.isfinite(float(sigma_ms)) or float(sigma_ms) < 0.0:
        raise CertificationError(
            f"sigma_ep_ms must be finite and non-negative, got {sigma_ms!r}"
        )
    if isinstance(n_samples, bool) or not isinstance(n_samples, int):
        raise CertificationError(
            f"n_samples must be an int, got {type(n_samples).__name__}"
        )
    if n_samples < 2:
        raise CertificationError(
            "n_samples must be >= 2: with one sample per placement there is no "
            "within-cell variance to detect a difference against, got "
            f"{n_samples}"
        )
    if (
        isinstance(policies, bool)
        or not isinstance(policies, int)
        or policies < 2
    ):
        raise CertificationError(
            f"policies must be an int >= 2 (a comparison needs two arms), "
            f"got {policies!r}"
        )
    if not 0.0 < alpha < 1.0:
        raise CertificationError(f"alpha must lie in (0, 1), got {alpha!r}")
    if not 0.0 < power < 1.0:
        raise CertificationError(f"power must lie in (0, 1), got {power!r}")


def net_policy_gain(
    makespan_pi_ms: float,
    makespan_baseline_ms: float,
    decision_pi_ms: float,
    decision_baseline_ms: float = 0.0,
) -> tuple[float, float]:
    """Directional policy gain and net gain (Definition 4).

    Returns ``(delta_ms, delta_net_ms)`` where
    ``delta_ms = J(pi_0) - J(pi)`` (positive only when ``pi`` achieves a shorter
    makespan than baseline ``pi_0``) and
    ``delta_net_ms = delta_ms - (T_dec(pi) - T_dec(pi_0))``.
    """
    for label, val in (
        ("makespan_pi_ms", makespan_pi_ms),
        ("makespan_baseline_ms", makespan_baseline_ms),
        ("decision_pi_ms", decision_pi_ms),
        ("decision_baseline_ms", decision_baseline_ms),
    ):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise CertificationError(
                f"{label} must be numeric, got {type(val).__name__}"
            )
        num = float(val)
        if not math.isfinite(num) or num < 0.0:
            raise CertificationError(
                f"{label} must be finite and non-negative, got {val!r}"
            )
    delta_ms = float(makespan_baseline_ms) - float(makespan_pi_ms)
    delta_net_ms = delta_ms - (float(decision_pi_ms) - float(decision_baseline_ms))
    return delta_ms, delta_net_ms


@dataclass(frozen=True, slots=True)
class MddReport:
    """Both MDD statistics and everything needed to rebuild them.

    ``mdd_ms`` is the Bonferroni-z value and is the one the D1 verdict uses
    (``MDD_DECIDES``); ``studentized_range_ms`` is reported alongside it exactly
    as Section 5.3.3 requires. All times are milliseconds.
    """

    mdd_ms: float
    studentized_range_ms: float
    sigma_ms: float
    sigma_ep_ms: float
    sigma_seed_ms: float
    sigma_seed_source: str
    n_samples: int
    policies: int
    alpha: float
    power: float
    comparisons: int
    degrees_of_freedom: int
    z_alpha: float
    z_beta: float
    q_alpha: float
    #: Standard error of one cell mean, ``sqrt(sigma_seed**2 + sigma_ep**2 /
    #: n_s)``, in milliseconds. This -- not ``sigma_ms`` -- is the scale both
    #: MDD statistics are built from: ``MDD = (quantile term) * sqrt(2) *
    #: sigma_cell_mean_ms``. Defaulted only so older pickled reports still load.
    sigma_cell_mean_ms: float = 0.0
    statistic: str = "both"
    decides: str = MDD_DECIDES
    formula: str = (
        "MDD_z = (z_{1-alpha/(2m)} + z_{1-beta}) * sqrt(2) * s, "
        "s = sqrt(sigma_seed^2 + sigma_ep^2/n_s), m = K(K-1)/2 (Bonferroni); "
        "MDD_q = (q_{1-alpha;K,nu}/sqrt(2) + z_{1-beta}) * sqrt(2) * s, "
        "nu = K(n_s-1); sigma_seed absent reduces s to sigma_ep/sqrt(n_s), "
        "i.e. the within-placement floor (z)*sigma_ep*sqrt(2/n_s)"
    )

    @property
    def optimistic_sigma_seed(self) -> bool:
        """Whether ``s`` omits a between-run component nobody measured."""
        return self.sigma_seed_source == "absent"

    def to_dict(self) -> dict[str, Any]:
        return {
            "mdd_ms": self.mdd_ms,
            "bonferroni_z_ms": self.mdd_ms,
            "studentized_range_q_ms": self.studentized_range_ms,
            "statistic": self.statistic,
            "decides": self.decides,
            "formula": self.formula,
            "sigma_ms": self.sigma_ms,
            "sigma_cell_mean_ms": self.sigma_cell_mean_ms,
            "sigma_ep_ms": self.sigma_ep_ms,
            "sigma_seed_ms": self.sigma_seed_ms,
            "sigma_seed_source": self.sigma_seed_source,
            "optimistic_sigma_seed": self.optimistic_sigma_seed,
            "n_samples": self.n_samples,
            "policies": self.policies,
            "alpha": self.alpha,
            "power": self.power,
            "comparisons": self.comparisons,
            "degrees_of_freedom": self.degrees_of_freedom,
            "z_alpha": self.z_alpha,
            "z_beta": self.z_beta,
            "q_alpha": self.q_alpha,
        }


def minimum_detectable_difference(
    *,
    sigma_ep_ms: float,
    n_samples: int,
    alpha: float = DEFAULT_ALPHA,
    power: float = DEFAULT_POWER,
    policies: int = 2,
    sigma_seed_ms: float | None = None,
) -> MddReport:
    """Compute both MDD statistics from the design's variance model.

    The scale is the standard error of one *cell mean*,

        ``s = sqrt(sigma_seed_ms**2 + sigma_ep_ms**2 / n_samples)``,

    and the two statistics are ``MDD = (quantile term) * sqrt(2) * s`` (see the
    module docstring). Two properties matter:

    * ``sigma_seed_ms`` is the between-run component **of the cell mean**, so it
      enters ``s`` once and is not divided by ``n_samples`` again. Averaging
      more samples inside a run shrinks only the episode term
      ``sigma_ep_ms**2 / n_samples``. This is the
      ``experiments/pramana/certificate.py`` convention
      (``s = sqrt(sigma_seed**2 + sigma_ep**2 / n_e)``) with the two-sample
      factor written out.
    * ``sigma_seed_ms=None`` means *no pilot was supplied*: the seed term is
      zero, ``s`` reduces to ``sigma_ep_ms / sqrt(n_samples)`` and the floor is
      algebraically the within-placement one, unchanged. The source is recorded
      as ``"absent"`` with ``optimistic_sigma_seed=True``, because a between-run
      component of the cell mean would raise the floor.

    ``MddReport.sigma_ms`` remains the combined within-placement standard
    deviation ``sqrt(sigma_ep_ms**2 + sigma_seed_ms**2)``; the scale the formula
    uses is ``MddReport.sigma_cell_mean_ms``.

    Raises:
        CertificationError: a design parameter is outside its domain.
    """
    if isinstance(sigma_ep_ms, bool) or not isinstance(sigma_ep_ms, (int, float)):
        raise CertificationError(
            f"sigma_ep_ms must be numeric, got {type(sigma_ep_ms).__name__}"
        )
    sigma_ep = float(sigma_ep_ms)
    if not math.isfinite(sigma_ep) or sigma_ep < 0.0:
        # Checked *before* squaring: a negative value would otherwise enter the
        # variance model as a positive one and never be noticed.
        raise CertificationError(
            f"sigma_ep_ms must be finite and non-negative, got {sigma_ep!r}"
        )
    if sigma_seed_ms is None:
        sigma_seed = 0.0
        source = "absent"
    else:
        if isinstance(sigma_seed_ms, bool) or not isinstance(
            sigma_seed_ms, (int, float)
        ):
            raise CertificationError(
                "sigma_seed_ms must be numeric or None, got "
                f"{type(sigma_seed_ms).__name__}"
            )
        sigma_seed = float(sigma_seed_ms)
        if not math.isfinite(sigma_seed) or sigma_seed < 0.0:
            raise CertificationError(
                "sigma_seed_ms must be finite and non-negative, got "
                f"{sigma_seed!r}"
            )
        source = "pilot"
    _check_mdd_inputs(sigma_ep, n_samples, policies, alpha, power)
    z_alpha, z_beta, q_alpha, comparisons, degrees = _mdd_quantile_terms(
        n_samples, policies, alpha, power
    )
    # The between-run component of the cell mean is not shrunk by within-run
    # sample count; only the episode term scales with 1 / n_samples.
    sigma_cell = math.sqrt(sigma_seed**2 + sigma_ep**2 / float(n_samples))
    z_value = (z_alpha + z_beta) * _SQRT2 * sigma_cell
    q_value = (q_alpha / _SQRT2 + z_beta) * _SQRT2 * sigma_cell
    return MddReport(
        mdd_ms=z_value,
        studentized_range_ms=q_value,
        sigma_ms=math.sqrt(sigma_ep**2 + sigma_seed**2),
        sigma_ep_ms=sigma_ep,
        sigma_seed_ms=sigma_seed,
        sigma_seed_source=source,
        n_samples=int(n_samples),
        policies=int(policies),
        alpha=float(alpha),
        power=float(power),
        comparisons=int(comparisons),
        degrees_of_freedom=int(degrees),
        z_alpha=z_alpha,
        z_beta=z_beta,
        q_alpha=q_alpha,
        sigma_cell_mean_ms=sigma_cell,
    )


# ---------------------------------------------------------------------------
# per-placement metrics
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PlacementMetrics:
    """Everything the certificate needs about one placement of the request.

    Produced by one ``evaluate_makespan`` plus one ``projected_loads``, so a
    certificate costs one twin pass per placement and nothing is re-evaluated
    downstream (``certify_objective`` consumes these records directly). Times
    are milliseconds; ``load_imbalance`` and ``overload_ratio`` are
    dimensionless.
    """

    placement: Mapping[str, str]
    makespan_ms: float
    processing_ms: float
    network_ms: float
    load_imbalance: float
    overload_ratio: float

    def hosts_used(self) -> tuple[str, ...]:
        return tuple(sorted(set(self.placement.values())))

    def to_dict(self) -> dict[str, Any]:
        return {
            "placement": dict(self.placement),
            "makespan_ms": self.makespan_ms,
            "processing_ms": self.processing_ms,
            "network_ms": self.network_ms,
            "load_imbalance": self.load_imbalance,
            "overload_ratio": self.overload_ratio,
        }


def _validate_imbalance_scale(imbalance_scale: str) -> str:
    if imbalance_scale not in IMBALANCE_SCALES:
        raise CertificationError(
            f"imbalance_scale must be one of {list(IMBALANCE_SCALES)}, "
            f"got {imbalance_scale!r}"
        )
    return imbalance_scale


def _normalised_imbalance(
    loads: Mapping[str, float],
    *,
    eligible_hosts: Sequence[str] | None = None,
    imbalance_scale: str = "normalized",
) -> float:
    """Projected load imbalance over eligible (or all) hosts.

    When ``eligible_hosts`` is supplied, the mean and standard deviation are
    computed strictly over ``H_elig = union_u N_sec(u) union {j : q_j > 0}`` so
    masked-out or security-rejected zero-load actors do not inflate imbalance;
    when ``n_eff <= 1`` the imbalance is ``0.0`` (after checking positivity of
    the denominator).

    When ``imbalance_scale == "normalized"`` (default for FogBus6), the
    coefficient of variation is divided by ``sqrt(n_eff - 1)`` and clamped to
    ``[0, 1]``, matching ``TwinShield`` Definition 6 (``iota_elig(L) in [0, 1]``)
    so ``kappa`` and ``w_i`` are invariant to cluster size ``N``. When
    ``imbalance_scale == "raw_cov"``, returns the unnormalized ``std(L) /
    (mean(L) + delta_0)`` used by legacy ``ReinFog``'s shipped reward.
    """
    scale = _validate_imbalance_scale(imbalance_scale)
    if eligible_hosts is not None:
        values = [float(loads[host]) for host in eligible_hosts if host in loads]
    else:
        values = [float(value) for value in loads.values()]
    if not values:
        raise CertificationError("cannot normalise an empty load vector")
    mean = sum(values) / len(values)
    if mean < 0.0:
        raise CertificationError(
            "load imbalance is undefined: mean projected load is "
            f"{mean!r} and delta_0 is {LOAD_IMBALANCE_OFFSET!r}"
        )
    denominator = mean + LOAD_IMBALANCE_OFFSET
    if denominator == 0.0:
        return 0.0
    if denominator < 0.0:
        raise CertificationError(
            "load imbalance is undefined: mean projected load is "
            f"{mean!r} and delta_0 is {LOAD_IMBALANCE_OFFSET!r}"
        )
    n_eff = len(values)
    if n_eff <= 1:
        return 0.0
    variance = sum((value - mean) ** 2 for value in values) / n_eff
    cov = math.sqrt(variance) / denominator
    if scale == "normalized":
        return min(1.0, max(0.0, cov / math.sqrt(n_eff - 1)))
    return cov


def _overload_ratio(
    loads: Mapping[str, float],
    capacities: Mapping[str, float] | None = None,
    *,
    eligible_hosts: Sequence[str] | None = None,
) -> float:
    """Fraction of eligible (or all) hosts whose projected load exceeds capacity.

    ``loads`` are the twin's projected loads, i.e. ``(q_j + demand_j) / mu_j``
    service *milliseconds*. A load of 1 ms is not "at capacity" on a host whose
    wall-clock budget is 500 or 4000 ms, so when the state declares
    ``NodeState.capacity_ms`` the load must be divided by it first -- that is
    the same capacity normalisation the shield's strict rule uses. ``capacities``
    supplies those budgets (typically
    ``{host: node.capacity_ms for host in loads}``); a host with no finite,
    positive budget keeps the rate-normalised value and is compared against 1.0
    as a service time, rather than comparing raw milliseconds against 1.0 (which
    would reduce the term to a fraction-of-hosts-used step function and overstate
    ``kappa``).

    When ``eligible_hosts`` is provided and non-empty, both the numerator and
    denominator are restricted to ``h in eligible_hosts`` present in ``loads``
    (matching :func:`_normalised_imbalance`), making ``overload_ratio``
    invariant to idle hosts added outside the eligible set.

    The shipped reward's ``overload_ratio`` reads live CPU/memory utilisation
    (``sec_conec_drl/feedback.py``), which is a property of the *state* and
    therefore identical for every placement -- it would contribute zero spread
    and make the shaping term invisible to ``kappa``. The certificate uses the
    placement-dependent definition instead
    (``experiments/pramana/model.py``: "fraction of actors whose projected load
    exceeds capacity"). ``detail["objective"]["overload_definition"]`` says so
    in every artefact.

    Raises:
        CertificationError: ``loads`` (after eligible-host filtering) is empty,
            or ``capacities`` omits a selected host.
    """
    if eligible_hosts:
        selected_hosts = list(
            dict.fromkeys(host for host in eligible_hosts if host in loads)
        )
    else:
        selected_hosts = list(loads.keys())
    if not selected_hosts:
        raise CertificationError(
            "cannot score overload on an empty load vector"
        )
    if capacities is None:
        normalised_values = [float(loads[host]) for host in selected_hosts]
    else:
        missing = sorted(set(selected_hosts) - set(capacities))
        if missing:
            raise CertificationError(
                f"capacities is missing the hosts {missing}; every host in the "
                "load vector needs its budget or the overload score would mix "
                "two normalisations"
            )
        normalised_values = []
        for host in selected_hosts:
            value = float(loads[host])
            capacity = float(capacities[host])
            normalised_values.append(
                value / capacity
                if math.isfinite(capacity) and capacity > 0.0
                else value
            )
    return sum(
        1 for value in normalised_values if value > 1.0
    ) / len(normalised_values)


def placement_metrics(
    graph: TaskGraph,
    placement: Mapping[str, str] | Placement,
    report: Any,
    state: ContinuumState,
    *,
    eligible_hosts: Sequence[str] | None = None,
    imbalance_scale: str = "normalized",
    hijack_loss: Mapping[str, float] | None = None,
) -> PlacementMetrics:
    """Build one :class:`PlacementMetrics` from a twin evaluation.

    ``report`` is the ``MakespanReport`` from
    :func:`fogbus6_core.twin.evaluate_makespan` for the same ``(graph,
    placement, state)``; it is passed in rather than recomputed so the caller's
    one twin pass is the only one.

    ``processing_ms`` (``p`` in Eq. 4) conserves individual task CPU work ``w_u``
    and drains each distinct used host's initial queue backlog once:
    - under ``fused`` on ``h_0``:
      ``p = d_0 + (q_{h_0} + sum_{u in V} w_u) / (mu_{h_0} * (1 - phi_{h_0}))``;
    - under ``standard`` (``dist``):
      ``p = sum_{h in used_hosts(a)} q_h / (mu_h * (1 - phi_h))
          + sum_{u in V} (d_0 + w_u / (mu_{a(u)} * (1 - phi_{a(u)})))``.

    ``load_imbalance`` uses ``imbalance_scale="normalized"`` (``iota_elig(L)``
    in ``[0, 1]``) by default, or legacy ``imbalance_scale="raw_cov"``
    (``std(L) / (mean(L) + delta_0)``), over ``eligible_hosts`` when supplied
    (or over all hosts otherwise). ``overload_ratio`` is scored on the
    capacity-normalised loads when the state declares budgets, so "overloaded"
    means "above this actor's wall-clock service budget", not "above one
    millisecond".

    Raises:
        CertificationError: the report is not a ``MakespanReport``, or
            ``imbalance_scale`` is invalid.
    """
    _validate_imbalance_scale(imbalance_scale)
    if not hasattr(report, "makespan_ms") or not hasattr(report, "compute_ms"):
        raise CertificationError(
            "report must be a fogbus6_core.twin.MakespanReport, got "
            f"{type(report).__name__}"
        )
    assignment = dict(placement.assignment if isinstance(placement, Placement)
                      else placement)
    loads = projected_loads(state, assignment, graph.compute_ms)
    used_hosts = set(assignment.values())
    eff_rates: dict[str, float] = {}
    for host in used_hosts:
        node = state.node(host)
        phi = float(hijack_loss.get(host, 0.0)) if hijack_loss else 0.0
        eff_rates[host] = float(node.service_rate) * (1.0 - phi)
    queue_total = sum(
        float(state.node(host).queue_backlog_ms) / eff_rates[host]
        for host in used_hosts
    )
    work_total = sum(
        float(graph.compute_ms[task]) / eff_rates[assignment[task]]
        for task in graph.task_names
    )
    dispatch_total = float(
        getattr(report, "dispatch_ms", 0.0)
    )
    processing_ms = dispatch_total + queue_total + work_total
    return PlacementMetrics(
        placement=assignment,
        makespan_ms=float(report.makespan_ms),
        processing_ms=float(processing_ms),
        network_ms=float(report.transfer_total_ms),
        load_imbalance=_normalised_imbalance(
            loads,
            eligible_hosts=eligible_hosts,
            imbalance_scale=imbalance_scale,
        ),
        overload_ratio=_overload_ratio(
            loads,
            {
                host: float(state.node(host).capacity_ms)
                for host in loads
            },
            eligible_hosts=eligible_hosts,
        ),
    )


# ---------------------------------------------------------------------------
# the reward under audit: C_phys vs C_shape
# ---------------------------------------------------------------------------


def reward_cost_terms(
    spec: ControlSpec,
    reward_weights: Mapping[str, float] | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Split a reward's term weights into its physical and shaping parts.

    ``reward_weights`` (when supplied) *is* the reward under audit and replaces
    the specification's weights; otherwise the specification's
    ``weights_physical`` / ``weights_shaping`` are used, which is the path the
    verifier loop takes. A term name outside :data:`PHYSICAL_TERMS` and
    :data:`SHAPING_TERMS` is an error rather than an ignored term: silently
    dropping an unknown term would understate the shaping spread it contributes
    to ``kappa``, which is the exact failure mode the audit exists to catch.

    Returns:
        ``(physical, shaping)``: term name -> non-negative weight.

    Raises:
        CertificationError: unknown term name, negative or non-finite weight, or
            a ``reward_weights`` with no physical term.
    """
    if reward_weights is None:
        physical = dict(spec.weights_physical)
        shaping = dict(spec.weights_shaping)
        source = "spec"
    else:
        if not isinstance(reward_weights, Mapping):
            raise CertificationError(
                "reward_weights must be a Mapping[str, float], got "
                f"{type(reward_weights).__name__}"
            )
        physical = {}
        shaping = {}
        for term, weight in reward_weights.items():
            if term in PHYSICAL_TERMS:
                physical[term] = weight
            elif term in SHAPING_TERMS:
                shaping[term] = weight
            else:
                raise CertificationError(
                    f"unknown reward term {term!r} in reward_weights; known "
                    f"physical terms are {PHYSICAL_TERMS} and known shaping "
                    f"terms are {SHAPING_TERMS}"
                )
        source = "reward_weights"
    for label, terms in (("physical", physical), ("shaping", shaping)):
        for term, weight in terms.items():
            if term not in PHYSICAL_TERMS + SHAPING_TERMS:
                raise CertificationError(
                    f"unknown {label} term {term!r}; known physical terms are "
                    f"{PHYSICAL_TERMS} and known shaping terms are "
                    f"{SHAPING_TERMS}"
                )
            if isinstance(weight, bool) or not isinstance(weight, (int, float)):
                raise CertificationError(
                    f"reward weight for {term!r} must be numeric, got "
                    f"{type(weight).__name__} (source: {source})"
                )
            if not math.isfinite(float(weight)) or float(weight) < 0.0:
                raise CertificationError(
                    f"reward weight for {term!r} must be finite and "
                    f"non-negative, got {weight!r} (source: {source})"
                )
    return (
        {term: float(weight) for term, weight in physical.items()},
        {term: float(weight) for term, weight in shaping.items()},
    )


def _reward_term_values(
    metrics: PlacementMetrics, time_scale_ms: float
) -> dict[str, float]:
    """The five reward terms of one placement, before weighting.

    The three physical terms are ``log1p(x / tau)`` exactly as the shipped
    reward computes them (``sec_conec_drl/reward.py``); the two shaping terms are
    the dimensionless load measures documented on :func:`_overload_ratio`.
    """
    return {
        "response": math.log1p(metrics.makespan_ms / time_scale_ms),
        "processing": math.log1p(metrics.processing_ms / time_scale_ms),
        "network": math.log1p(metrics.network_ms / time_scale_ms),
        "imbalance": metrics.load_imbalance,
        "overload": metrics.overload_ratio,
    }


@dataclass(frozen=True, slots=True)
class ObjectiveCondition:
    """The D2 verdict (``kappa``, ``rho``) with every count behind it.

    ``kappa`` is reported as :data:`KAPPA_UNBOUNDED` when the objective-derived
    cost is constant across placements (the true value is ``+inf``, which the
    frozen ``CertificateReport`` cannot carry); ``kappa_unbounded`` records
    that. ``rho`` is reported as ``0.0`` when no ordered pair is comparable
    (no pair differs in both quantities); ``rho_defined`` records that.

    ``costs`` keeps ``(makespan_ms, c_phys, c_shape)`` per placement so E2 can
    report the ``C_phys`` / ``C_shape`` shares without re-running the twin; it
    is deliberately excluded from :meth:`to_dict`, which is what lands in the
    certificate (a 1440-point grid must not embed 1440 rows per report).
    """

    kappa: float
    rho: float
    spread_physical: float
    spread_shaping: float
    kappa_unbounded: bool
    rho_defined: bool
    concordant: int
    discordant: int
    comparable: int
    tied_objective: int
    tied_reward: int
    tied_both: int
    considered: int
    pair_set_size: int
    pairs_sampled: bool
    pair_sample_size: int | None
    rho_interpretation: str
    physical_weights: Mapping[str, float]
    shaping_weights: Mapping[str, float]
    time_scale_ms: float
    placements: int
    costs: tuple[tuple[float, float, float], ...] = ()
    _mean_physical_override: float | None = field(
        default=None, repr=False, compare=False
    )
    _mean_shaping_override: float | None = field(
        default=None, repr=False, compare=False
    )
    top1_regret_ms: float = 0.0
    top_decile_rho: float = 1.0
    rho_uniform_stratum: float | None = None
    eligible_hosts: tuple[str, ...] = ()
    normalize_imbalance_over_eligible: bool = True
    imbalance_scale: str = "normalized"
    rho_definition: str = (
        "rho = concordant / comparable over ordered pairs of distinct feasible "
        "placements; a pair is comparable when dJ != 0, and concordant when "
        "dR != 0 and sgn(dR) == -sgn(dJ) (the reward is a benefit, J is a "
        "cost); objective ties (dJ == 0) are excluded while reward ties on "
        "distinct makespan (dJ != 0, dR == 0) count as non-concordant"
    )

    @property
    def mean_physical(self) -> float:
        if self._mean_physical_override is not None:
            return self._mean_physical_override
        if not self.costs:
            return 0.0
        return sum(row[1] for row in self.costs) / len(self.costs)

    @property
    def mean_shaping(self) -> float:
        if self._mean_shaping_override is not None:
            return self._mean_shaping_override
        if not self.costs:
            return 0.0
        return sum(row[2] for row in self.costs) / len(self.costs)

    @property
    def shaping_share(self) -> float:
        """``C_shape / (C_phys + C_shape)`` on the placement means."""
        total = self.mean_physical + self.mean_shaping
        if total <= 0.0:
            return 0.0
        return self.mean_shaping / total

    def to_dict(self) -> dict[str, Any]:
        return {
            "kappa": self.kappa,
            "kappa_unbounded": self.kappa_unbounded,
            "kappa_definition": (
                "kappa = spread(C_shape) / spread(C_phys) over the feasible "
                "placement set, spread(x) = max(x) - min(x); 0.0 when "
                "spread(C_phys) == spread(C_shape) == 0, and reported as "
                "KAPPA_UNBOUNDED when spread(C_phys) == 0 < spread(C_shape)"
            ),
            "rho": self.rho,
            "rho_defined": self.rho_defined,
            "rho_interpretation": self.rho_interpretation,
            "rho_definition": self.rho_definition,
            "spread_physical": self.spread_physical,
            "spread_shaping": self.spread_shaping,
            "placements": self.placements,
            "pairs_considered": self.considered,
            "comparable_pairs": self.comparable,
            "comparable_fraction": (
                self.comparable / self.considered if self.considered else 0.0
            ),
            "concordant_pairs": self.concordant,
            "discordant_pairs": self.discordant,
            "pairs_tied_objective": self.tied_objective,
            "pairs_tied_reward": self.tied_reward,
            "pairs_tied_both": self.tied_both,
            "pairs_sampled": self.pairs_sampled,
            "pair_sample_size": self.pair_sample_size,
            "pair_set_size": self.pair_set_size,
            "literal_rho_ties_as_disagreements": (
                self.concordant / self.considered if self.considered else 0.0
            ),
            "physical_weights": dict(self.physical_weights),
            "shaping_weights": dict(self.shaping_weights),
            "time_scale_ms": self.time_scale_ms,
            "mean_physical_cost": self.mean_physical,
            "mean_shaping_cost": self.mean_shaping,
            "shaping_share": self.shaping_share,
            "top1_regret_ms": self.top1_regret_ms,
            "regret_top1_ms": self.top1_regret_ms,
            "top_decile_rho": self.top_decile_rho,
            "rho_uniform_stratum": self.rho_uniform_stratum,
            "normalize_imbalance_over_eligible": (
                self.normalize_imbalance_over_eligible
            ),
            "imbalance_scale": self.imbalance_scale,
            "eligible_hosts": list(self.eligible_hosts),
            "imbalance_definition": (
                (
                    "normalized eligible-host imbalance iota_elig(L) = "
                    "(1 / sqrt(|H_elig| - 1)) * (std(L_elig) / (mean(L_elig) + delta_0)) "
                    "clamped to [0, 1] over eligible hosts H_elig = union_u N_sec(u) "
                    "union {j : q_j > 0} (0.0 when |H_elig| <= 1), where "
                    "L_j = (q_j + sum_{u:a(u)=j} w_u) / mu_j"
                    if self.normalize_imbalance_over_eligible
                    else "normalized load imbalance iota(L) = (1 / sqrt(|H| - 1)) * "
                    "(std(L) / (mean(L) + delta_0)) clamped to [0, 1] over all hosts H "
                    "(0.0 when |H| <= 1), where L_j = (q_j + sum_{u:a(u)=j} w_u) / mu_j"
                )
                if self.imbalance_scale == "normalized"
                else (
                    "legacy ReinFog unnormalized coefficient of variation "
                    "std(L_elig) / (mean(L_elig) + delta_0) over eligible hosts "
                    "H_elig = union_u N_sec(u) union {j : q_j > 0} (0.0 when "
                    "|H_elig| <= 1), where L_j = (q_j + sum_{u:a(u)=j} w_u) / mu_j"
                    if self.normalize_imbalance_over_eligible
                    else "legacy ReinFog unnormalized coefficient of variation "
                    "std(L) / (mean(L) + delta_0) over all hosts H, where "
                    "L_j = (q_j + sum_{u:a(u)=j} w_u) / mu_j"
                )
            ),
            "overload_definition": (
                (
                    "fraction of eligible hosts (1/|H_elig|) * sum_{j in H_elig} "
                    "I[L_j / capacity_ms_j > 1] "
                    if self.eligible_hosts
                    else "fraction of hosts (1/|H|) * sum_{j in H} I[L_j / capacity_ms_j > 1] "
                )
                + "whose capacity-normalised projected load L_j = (q_j + placed demand)/mu_j "
                "/ capacity_ms exceeds 1, i.e. above the actor's wall-clock service "
                "budget; a host with no finite capacity_ms keeps the rate-normalised "
                "service time I[L_j > 1] (the shield's LOAD_NORMALISATION_RATE fallback). "
                "The shipped reward reads live CPU/memory utilisation instead, which is "
                "placement-invariant and would make the shaping spread zero"
            ),
        }


def _pair_indices(
    count: int, max_pairs: int, rng: random.Random
) -> tuple[np.ndarray, np.ndarray, bool, int | None]:
    """Ordered index pairs (``left != right``) to score for ``rho``.

    Returns ``(left, right, sampled, pair_sample_size)``. The full set is walked
    when it fits in ``max_pairs``; otherwise ``max_pairs`` draws are taken with
    replacement and self-pairs are dropped. The
    caller records that ``rho`` is then an unbiased estimate of the full-set
    rate rather than the rate itself.
    """
    total = count * (count - 1)
    if count < 2:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, False, None
    if total <= max_pairs:
        left = np.repeat(np.arange(count, dtype=np.int64), count)
        right = np.tile(np.arange(count, dtype=np.int64), count)
        keep = left != right
        return left[keep], right[keep], False, None
    generator = np.random.default_rng(rng.randrange(2**63))
    left = generator.integers(0, count, size=max_pairs)
    right = generator.integers(0, count, size=max_pairs)
    keep = left != right
    return left[keep], right[keep], True, int(max_pairs)


def _certify_objective_arrays(
    spec: ControlSpec,
    makespans: np.ndarray,
    processing: np.ndarray,
    network: np.ndarray,
    imbalance: np.ndarray,
    overload: np.ndarray,
    *,
    reward_weights: Mapping[str, float] | None = None,
    max_pairs: int = MAX_PAIRS,
    rng_seed: int = 0,
    include_costs: bool = True,
    rho_uniform_stratum: float | None = None,
    eligible_hosts: Sequence[str] = (),
    normalize_imbalance_over_eligible: bool = True,
    imbalance_scale: str = "normalized",
) -> ObjectiveCondition:
    scale_mode = _validate_imbalance_scale(imbalance_scale)
    if not isinstance(spec, ControlSpec):
        raise CertificationError(
            f"spec must be a ControlSpec, got {type(spec).__name__}"
        )
    n_rows = int(makespans.size)
    if n_rows == 0:
        raise CertificationError(
            "certify_objective needs at least one placement's metrics"
        )
    if (
        isinstance(max_pairs, bool)
        or not isinstance(max_pairs, int)
        or max_pairs < 1
    ):
        raise CertificationError(
            f"max_pairs must be an int >= 1, got {max_pairs!r}"
        )
    physical_weights, shaping_weights = reward_cost_terms(spec, reward_weights)
    scale = float(spec.time_scale_ms)

    physical = np.zeros(n_rows, dtype=np.float64)
    shaping = np.zeros(n_rows, dtype=np.float64)
    term_arrays: dict[str, np.ndarray] = {}
    for terms_map, target in (
        (physical_weights, physical),
        (shaping_weights, shaping),
    ):
        for term, weight in terms_map.items():
            if weight == 0.0:
                continue
            arr = term_arrays.get(term)
            if arr is None:
                if term == "response":
                    arr = np.log1p(makespans / scale)
                elif term == "processing":
                    arr = np.log1p(processing / scale)
                elif term == "network":
                    arr = np.log1p(network / scale)
                elif term == "imbalance":
                    arr = imbalance
                else:
                    arr = overload
                term_arrays[term] = arr
            target += weight * arr

    spread_physical = float(np.max(physical) - np.min(physical))
    spread_shaping = float(np.max(shaping) - np.min(shaping))
    if spread_physical <= 0.0:
        if spread_shaping <= 0.0:
            kappa_unbounded = False
            kappa = 0.0
        else:
            kappa_unbounded = True
            kappa = KAPPA_UNBOUNDED
    else:
        kappa_unbounded = False
        kappa = spread_shaping / spread_physical

    rng = random.Random(int(rng_seed))
    left, right, sampled, pair_sample_size = _pair_indices(
        n_rows, max_pairs, rng
    )
    considered = int(left.size)
    delta_j = makespans[left] - makespans[right]
    total_cost = physical + shaping
    delta_r = -(total_cost[left] - total_cost[right])
    tie_eps = 16.0 * sys.float_info.epsilon
    j_tol = tie_eps * np.maximum(
        np.abs(makespans[left]), np.abs(makespans[right])
    )
    r_tol = tie_eps * np.maximum(
        np.abs(total_cost[left]), np.abs(total_cost[right])
    )
    zero_j = np.abs(delta_j) <= j_tol
    zero_r = np.abs(delta_r) <= r_tol
    tied_objective = int(np.count_nonzero(zero_j))
    tied_reward = int(np.count_nonzero(zero_r))
    tied_both = int(np.count_nonzero(zero_j & zero_r))
    comparable_mask = ~zero_j
    comparable = int(np.count_nonzero(comparable_mask))
    concordant = int(
        np.count_nonzero(
            comparable_mask & (~zero_r) & ((delta_r > 0.0) != (delta_j > 0.0))
        )
    )
    discordant = comparable - concordant
    if considered != comparable + tied_objective:
        raise CertificationError(
            "pair accounting does not partition the ordered-pair set: "
            f"considered={considered}, comparable={comparable}, "
            f"tied_objective={tied_objective}, tied_reward={tied_reward}, "
            f"tied_both={tied_both}"
        )
    rho_defined = comparable > 0
    rho = (concordant / comparable) if rho_defined else 0.0
    if not rho_defined:
        interpretation = "undefined: no comparable pairs"
    elif rho < 0.5:
        interpretation = "anti-aligned: the reward prefers worse placements"
    elif rho < RHO_MIN:
        interpretation = "uninformative: the reward does not rank placements"
    else:
        interpretation = "aligned"
    costs_tuple = (
        tuple(
            (float(makespans[idx]), float(physical[idx]), float(shaping[idx]))
            for idx in range(n_rows)
        )
        if include_costs
        else ()
    )
    best_j = float(np.min(makespans))
    min_cost = float(np.min(total_cost))
    tied_min = makespans[np.abs(total_cost - min_cost) <= 1e-12]
    top1_regret = max(0.0, float(np.max(tied_min) - best_j)) if tied_min.size else 0.0
    top_decile_rho = 1.0
    if n_rows >= 2:
        top_k = max(2, min(n_rows, int(math.ceil(0.10 * n_rows))))
        top_idx = np.argsort(makespans, kind="mergesort")[:top_k]
        sub_j = makespans[top_idx]
        sub_c = total_cost[top_idx]
        t_left, t_right, _, _ = _pair_indices(
            int(top_idx.size), max_pairs, random.Random(int(rng_seed) + 17)
        )
        dj_top = sub_j[t_left] - sub_j[t_right]
        dr_top = -(sub_c[t_left] - sub_c[t_right])
        jt_tol = tie_eps * np.maximum(
            np.abs(sub_j[t_left]), np.abs(sub_j[t_right])
        )
        rt_tol = tie_eps * np.maximum(
            np.abs(sub_c[t_left]), np.abs(sub_c[t_right])
        )
        comp_top = np.abs(dj_top) > jt_tol
        n_comp_top = int(np.count_nonzero(comp_top))
        if n_comp_top > 0:
            n_conc_top = int(
                np.count_nonzero(
                    comp_top
                    & (np.abs(dr_top) > rt_tol)
                    & ((dr_top > 0.0) != (dj_top > 0.0))
                )
            )
            top_decile_rho = n_conc_top / n_comp_top
    return ObjectiveCondition(
        kappa=float(kappa),
        rho=float(rho),
        spread_physical=spread_physical,
        spread_shaping=spread_shaping,
        kappa_unbounded=kappa_unbounded,
        rho_defined=rho_defined,
        concordant=concordant,
        discordant=discordant,
        comparable=comparable,
        tied_objective=tied_objective,
        tied_reward=tied_reward,
        tied_both=tied_both,
        considered=considered,
        pair_set_size=n_rows * (n_rows - 1),
        pairs_sampled=sampled,
        pair_sample_size=pair_sample_size,
        rho_interpretation=interpretation,
        physical_weights=physical_weights,
        shaping_weights=shaping_weights,
        time_scale_ms=scale,
        placements=n_rows,
        costs=costs_tuple,
        _mean_physical_override=float(np.mean(physical)),
        _mean_shaping_override=float(np.mean(shaping)),
        top1_regret_ms=top1_regret,
        top_decile_rho=float(top_decile_rho),
        rho_uniform_stratum=rho_uniform_stratum,
        eligible_hosts=tuple(eligible_hosts),
        normalize_imbalance_over_eligible=bool(normalize_imbalance_over_eligible),
        imbalance_scale=scale_mode,
    )


def certify_objective(
    spec: ControlSpec,
    placements_metrics: Sequence[PlacementMetrics],
    *,
    reward_weights: Mapping[str, float] | None = None,
    max_pairs: int = MAX_PAIRS,
    rng_seed: int = 0,
    imbalance_scale: str = "normalized",
) -> ObjectiveCondition:
    """Compute ``C_phys``/``C_shape``, ``kappa`` and ``rho`` from metrics rows."""
    _validate_imbalance_scale(imbalance_scale)
    if not isinstance(spec, ControlSpec):
        raise CertificationError(
            f"spec must be a ControlSpec, got {type(spec).__name__}"
        )
    rows = tuple(placements_metrics)
    if not rows:
        raise CertificationError(
            "certify_objective needs at least one placement's metrics"
        )
    makespans = np.fromiter(
        (row.makespan_ms for row in rows), dtype=np.float64, count=len(rows)
    )
    processing = np.fromiter(
        (row.processing_ms for row in rows), dtype=np.float64, count=len(rows)
    )
    network = np.fromiter(
        (row.network_ms for row in rows), dtype=np.float64, count=len(rows)
    )
    imbalance = np.fromiter(
        (row.load_imbalance for row in rows), dtype=np.float64, count=len(rows)
    )
    overload = np.fromiter(
        (row.overload_ratio for row in rows), dtype=np.float64, count=len(rows)
    )
    return _certify_objective_arrays(
        spec,
        makespans,
        processing,
        network,
        imbalance,
        overload,
        reward_weights=reward_weights,
        max_pairs=max_pairs,
        rng_seed=rng_seed,
        include_costs=True,
        imbalance_scale=imbalance_scale,
    )


# ---------------------------------------------------------------------------
# the feasible placement set
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Feasibility:
    """Which hosts each task may legally use, and why the others may not.

    ``verified_hosts`` is the blueprint's ``N_sec``: trusted, not quarantined by
    the security plane, and with live risk at or below ``ControlSpec.
    epsilon_sec``. Both the placement range and the shield yield are computed
    over this set, so D1, D2 and ``Y_shield`` never disagree about what a legal
    placement is.
    """

    hosts_by_task: Mapping[str, tuple[str, ...]]
    verified_hosts: tuple[str, ...]
    rejected: Mapping[str, str]
    unapplied_masks: tuple[str, ...]
    epsilon_sec: float

    @property
    def space_size(self) -> int:
        total = 1
        for options in self.hosts_by_task.values():
            total *= len(options)
        return total

    def to_dict(self) -> dict[str, Any]:
        return {
            "verified_hosts": list(self.verified_hosts),
            "hosts_by_task": {
                task: list(options)
                for task, options in self.hosts_by_task.items()
            },
            "hosts_rejected": dict(self.rejected),
            "tier_mask_unapplied_keys": list(self.unapplied_masks),
            "epsilon_sec": self.epsilon_sec,
            "space_size": self.space_size,
            "definition": (
                "N_sec = hosts with signature_valid and not quarantined, not "
                "blocked by the security plane, and live risk <= epsilon_sec"
            ),
        }


def _resolve_allowed_tiers(
    tier_mask: Mapping[str, tuple[str, ...]],
    task: str,
    classes: Mapping[str, str],
) -> tuple[str, ...] | None:
    """The tier allow-list that applies to ``task``, or ``None`` if none does.

    ``None`` means *no key applies* (a task with no task key, no class key and
    no wildcard), which is the only reading under which the task is unconstrained.
    A present-but-empty tuple is returned as ``()`` so the caller fails closed
    instead of mistaking it for "no mask".

    The resolution order itself lives in :func:`fogbus6_core.contracts.
    resolve_tier_allow_list`, shared with the shield and the commit-time check:
    this function used to own a copy, as did the shield, and a residency rule
    read two ways on two paths is a rule enforced on one of them.
    """
    return resolve_tier_allow_list(tier_mask, task, classes)


def _mask_key_for(
    tier_mask: Mapping[str, tuple[str, ...]],
    task: str,
    classes: Mapping[str, str],
) -> str | None:
    """The key that supplied ``task``'s allow-list, for error messages."""
    return tier_mask_key(tier_mask, task, classes)


def feasible_hosts(
    graph: TaskGraph,
    snapshot: TwinSnapshot,
    spec: ControlSpec,
    *,
    task_classes: Mapping[str, str] | None = None,
    task_rss_mb: Mapping[str, float] | None = None,
    host_memory_max_mb: Mapping[str, float] | None = None,
) -> Feasibility:
    """Compute ``N_sec`` and the per-task candidate lists over it.

    ``ControlSpec.tier_mask`` is keyed by *task class*, and the schema promises
    exactly that, but a task graph carries only task names. So a key applies when
    it names a task, a class supplied through ``task_classes``, or the wildcard
    ``"*"``.

    A key that matches none of those now **fails the certificate** rather than
    being recorded and passed over. This is deliberate and security-relevant: a
    mask an operator believes is enforcing a residency rule, but which matches no
    task, is worse than no mask at all, and certifying it as passed is exactly the
    silent-no-op failure this project exists to prevent. A caller that wants a
    class-keyed mask must supply ``task_classes``; one that supplies an
    unusable key gets told so.

    An **explicitly empty** allow-list (``tier_mask={"phi": ()}``) also fails the
    certificate: it is the strictest mask an operator can write ("this class may
    run nowhere") and must fail closed rather than falling through to a wildcard
    or unconstrained host set. ``None``
    from :func:`_resolve_allowed_tiers` (no key applies) is the only case that
    leaves a task unconstrained.

    Raises:
        CertificationError: ``graph``/``snapshot``/``spec`` is the wrong type, a
            tier mask key matches nothing, a task's allow-list is explicitly
            empty, or a task has no verified host.
    """
    if not isinstance(graph, TaskGraph):
        raise CertificationError(
            f"graph must be a TaskGraph, got {type(graph).__name__}"
        )
    if not isinstance(snapshot, TwinSnapshot):
        raise CertificationError(
            f"snapshot must be a TwinSnapshot, got {type(snapshot).__name__}"
        )
    if not isinstance(spec, ControlSpec):
        raise CertificationError(
            f"spec must be a ControlSpec, got {type(spec).__name__}"
        )
    rejected: dict[str, str] = {}
    verified: list[str] = []
    for node in snapshot.state.nodes:
        if not node.signature_valid:
            rejected[node.host_id] = "deny_signature"
        elif node.quarantined or snapshot.security.blocked(node.host_id):
            rejected[node.host_id] = "deny_quarantine"
        elif snapshot.security.risk_of(node.host_id) > spec.epsilon_sec:
            rejected[node.host_id] = "deny_risk"
        else:
            verified.append(node.host_id)
    if not verified:
        raise CertificationError(
            "no security-verified actor: every host in the snapshot is "
            "untrusted, quarantined, unsigned or above epsilon_sec "
            f"({spec.epsilon_sec}); the certificate has no feasible "
            "placement set"
        )
    if not spec.tier_mask:
        verified_tuple = tuple(verified)
        if task_rss_mb and host_memory_max_mb:
            hosts_by_task = {}
            for task in graph._task_names:
                req_rss = float(task_rss_mb.get(task, 0.0))
                opts = tuple(
                    host
                    for host in verified_tuple
                    if host not in host_memory_max_mb
                    or not math.isfinite(float(host_memory_max_mb[host]))
                    or req_rss <= float(host_memory_max_mb[host])
                )
                if not opts:
                    raise CertificationError(
                        f"task {task!r} requires {req_rss:.1f} MB RSS, exceeding "
                        f"memory.max on every security-verified host {verified_tuple}"
                    )
                hosts_by_task[task] = opts
        else:
            hosts_by_task = {task: verified_tuple for task in graph._task_names}
        return Feasibility(
            hosts_by_task=hosts_by_task,
            verified_hosts=verified_tuple,
            rejected=rejected,
            unapplied_masks=(),
            epsilon_sec=float(spec.epsilon_sec),
        )
    task_names = set(graph.task_names)
    classes = {str(k): str(v) for k, v in (task_classes or {}).items()}
    class_names = set(classes.values())
    unapplied = tuple(
        sorted(
            key
            for key in spec.tier_mask
            if key != "*" and key not in task_names and key not in class_names
        )
    )
    if unapplied:
        raise CertificationError(
            f"tier_mask keys {unapplied} match no task and no task class, so the "
            "constraint would be silently unenforced. Supply task_classes to "
            "apply class-keyed masks, or remove the key. A security constraint "
            "that is advertised but not applied is worse than no constraint."
        )
    hosts_by_task: dict[str, tuple[str, ...]] = {}
    for task in graph.task_names:
        allowed_tiers = _resolve_allowed_tiers(spec.tier_mask, task, classes)
        if allowed_tiers is None:
            # No key applies (no task key, no class key, no wildcard): the mask
            # says nothing about this task, so every verified host is permitted.
            options = tuple(verified)
        elif not allowed_tiers:
            # A present key with an EMPTY allow-list is the strictest mask an
            # operator can write ("this class may run nowhere"); fail closed
            # rather than treating an empty tuple as "no mask".
            key = _mask_key_for(spec.tier_mask, task, classes)
            raise CertificationError(
                f"task {task!r} resolves to an explicitly empty tier allow-list "
                f"(tier_mask key {key!r}), so no host may run it. An empty "
                "allow-list is read as a real constraint and fails the "
                "certificate; it is not treated as 'no mask' -- a residency "
                "constraint that binds nothing is worse than no constraint."
            )
        else:
            options = tuple(
                host
                for host in verified
                if snapshot.state.node(host).tier in allowed_tiers
            )
        if task_rss_mb and host_memory_max_mb and options:
            req_rss = float(task_rss_mb.get(task, 0.0))
            options = tuple(
                host
                for host in options
                if host not in host_memory_max_mb
                or not math.isfinite(float(host_memory_max_mb[host]))
                or req_rss <= float(host_memory_max_mb[host])
            )
        if not options:
            raise CertificationError(
                f"task {task!r} has no security-verified host under tier_mask "
                f"{allowed_tiers!r}; verified hosts are {tuple(verified)}"
            )
        hosts_by_task[task] = options
    return Feasibility(
        hosts_by_task=hosts_by_task,
        verified_hosts=tuple(verified),
        rejected=rejected,
        unapplied_masks=unapplied,
        epsilon_sec=float(spec.epsilon_sec),
    )


@dataclass(frozen=True, slots=True)
class PlacementSet:
    """The feasible placements the certificate actually evaluated.

    ``sampled`` means the space was larger than the caller's limit and only
    ``sample_size`` distinct placements were drawn. The sample range can only
    understate the true range, so a sampled certificate can fail separability
    spuriously but can never pass it spuriously; see the module docstring.
    """

    placements: tuple[Mapping[str, str], ...]
    space_size: int
    sampled: bool
    sample_size: int | None = None
    #: Seed of the placement sample, recorded so a sampled certificate can be
    #: regenerated exactly. ``None`` when the space was
    #: enumerated, where the seed is irrelevant.
    rng_seed: int | None = None
    sampling_strategy: str = "stratified"
    stratum_counts: Mapping[str, int] | None = None
    uniform_slice: tuple[int, int] | None = None
    rho_uniform_stratum: float | None = None
    _evaluated_override: int | None = field(
        default=None, repr=False, compare=False
    )

    @property
    def evaluated(self) -> int:
        if self._evaluated_override is not None:
            return self._evaluated_override
        return len(self.placements)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "space_size": self.space_size,
            "evaluated": self.evaluated,
            "sampled": self.sampled,
            "rng_seed": self.rng_seed,
            "sampling_strategy": self.sampling_strategy if self.sampled else None,
            "sampling": None,
        }
        if self.sampled:
            counts = dict(self.stratum_counts or {})
            n_anchor = int(counts.get("anchor", 0))
            n_frontier = int(counts.get("frontier", 0))
            n_extreme = int(counts.get("extreme", 0))
            n_uniform = int(
                counts.get(
                    "uniform",
                    self.sample_size if self.sample_size is not None else self.evaluated,
                )
            )
            strata = {
                "strategy": self.sampling_strategy,
                "anchor": n_anchor,
                "frontier": n_frontier,
                "extreme": n_extreme,
                "uniform": n_uniform,
            }
            if self.sampling_strategy == "stratified":
                note = (
                    "the sample range can only understate the placement range "
                    "and extremes: 4-stratum stratified sampling combines "
                    "heuristic frontier anchors (A_anchor), k-hop frontier "
                    "perturbations (A_frontier), concentration/tier extremes "
                    "(A_extreme), and an independent uniform random stratum "
                    "(A_unif) so large heterogeneous DAGs do not miss "
                    "low-makespan frontiers or shaping extremes; "
                    "rho_uniform_stratum reports the unbiased concordance on "
                    "A_unif"
                )
            else:
                note = (
                    "the sample range can only understate the placement range: a "
                    "sampled certificate can fail separability without the "
                    "workload lacking headroom, and never passes it without "
                    "headroom, so a rejection decided on a sampled instance is "
                    "not evidence about the workload; the draw is reproducible "
                    "from (space_size, sampled, rng_seed) with "
                    "random.Random(rng_seed).sample(range(space_size), sampled), "
                    "sorted"
                )
            payload["sampling"] = {
                "sampled": self.sample_size,
                "space_size": self.space_size,
                "rng_seed": self.rng_seed,
                "strategy": self.sampling_strategy,
                "strata": strata,
                "anchor": n_anchor,
                "frontier": n_frontier,
                "extreme": n_extreme,
                "uniform": n_uniform,
                "rho_uniform_stratum": self.rho_uniform_stratum,
                "estimator": "sample_range_max_minus_min",
                "biased_towards": "understating the range",
                "note": note,
            }
        return payload


def _sample_space_indices(rng: random.Random, space: int, count: int) -> list[int]:
    """Uniformly sample ``count`` distinct placement indices, supporting ``space > sys.maxsize``."""
    if space <= sys.maxsize:
        return sorted(rng.sample(range(space), count))
    selected: set[int] = set()
    while len(selected) < count:
        selected.add(rng.randrange(space))
    return sorted(selected)


def placement_space_size(hosts_by_task: Mapping[str, Sequence[str]]) -> int:
    """``prod_j N_j``: the size of the feasible placement space."""
    total = 1
    for options in hosts_by_task.values():
        total *= len(options)
    return total


def _decode_index(
    index: int, tasks: Sequence[str], options: Sequence[Sequence[str]]
) -> dict[str, str]:
    """Mixed-radix decode; the last task varies fastest, matching ``product``."""
    chosen: list[str] = []
    remainder = index
    for hosts in reversed(options):
        remainder, digit = divmod(remainder, len(hosts))
        chosen.append(hosts[digit])
    chosen.reverse()
    return dict(zip(tasks, chosen, strict=True))


def _fused_family_hosts(feasibility: Feasibility) -> tuple[str, ...]:
    """Hosts that are an admissible **fused** placement: permitted for *every* task.

    A fused fast path runs the whole request in one process on one actor, so a
    single host is a legal fused placement only when every task's candidate list
    contains it -- the **intersection** of ``hosts_by_task`` rather than their
    union: on a heterogeneous tier mask, taking the union would admit single-actor
    placements that violate per-task residency constraints (e.g., all-cloud
    placements forbidden by a PHI mask) and distort the D1 interval endpoints.
    The intersection is also what ``PramanaGate`` uses for its
    fused target, so the certificate and the router agree on the fused family.

    Returns an empty tuple when no host is permitted for every task; the caller
    fails closed rather than certifying an empty family.
    """
    permitted: set[str] | None = None
    for options in feasibility.hosts_by_task.values():
        allowed = set(options)
        permitted = allowed if permitted is None else permitted & allowed
        if not permitted:
            return ()
    return tuple(sorted(permitted or ()))


def _placement_set(
    graph: TaskGraph,
    feasibility: Feasibility,
    *,
    placement_sample_limit: int | None,
    rng_seed: int,
    candidate_family: str = "all",
    sampling_strategy: str = "stratified",
    state: ContinuumState | None = None,
    params: ModelParams = DEFAULT_PARAMS,
) -> PlacementSet:
    """Enumerate the space, or sample it when the caller asks for that.

    ``placement_sample_limit=None`` means "enumerate, or refuse": above
    :data:`HARD_ENUMERATION_CEILING` the call raises rather than silently
    sampling, because the artefact would otherwise carry a sampled range
    without the caller having decided to accept one.

    ``candidate_family="fused"`` evaluates only single-host placements, and only
    the hosts permitted for **every** task (see :func:`_fused_family_hosts`).
    An empty fused family raises ``CertificationError``: certifying a controller
    whose only action set is empty would be a no-op wearing a pass.

    When ``space > placement_sample_limit`` and ``sampling_strategy ==
    "stratified"`` (with ``state`` supplied), delegates to
    :func:`_placement_matrix` to draw the 4-stratum pool
    (``A_anchor``, ``A_frontier``, ``A_extreme``, ``A_unif``) and decodes each
    row back into a placement dict.

    Raises:
        PlacementSpaceError: the space is too large and no limit was given.
        CertificationError: the limit is not a positive integer, the sampling
            strategy is unknown, or the fused family is empty.
    """
    if sampling_strategy not in SAMPLING_STRATEGIES:
        raise CertificationError(
            f"sampling_strategy must be one of {list(SAMPLING_STRATEGIES)}, "
            f"got {sampling_strategy!r}"
        )
    tasks = graph.task_names
    options = [feasibility.hosts_by_task[task] for task in tasks]
    if candidate_family == "fused":
        # The action set of a fused fast path: every task on one host. It is a
        # subset of the full space, so its range cannot exceed the full one --
        # which is exactly why D1 must be evaluated over the family the
        # certified controller can actually choose. The host list is the
        # INTERSECTION of the per-task candidate lists, not their union: a fused
        # placement is admissible only when the residency mask permits every
        # task there.
        hosts = _fused_family_hosts(feasibility)
        if not hosts:
            raise CertificationError(
                "the fused candidate family is empty: no security-verified host "
                "is permitted for every task by the tier mask "
                f"(per-task candidates: "
                f"{ {task: list(feasibility.hosts_by_task[task]) for task in tasks} }"
                "), so no single-host placement is admissible and a fused "
                "certificate would grade a family the mask forbids. Certify the "
                "full family instead, or remove the mask that forbids every "
                "single-host placement."
            )
        placements = tuple({task: host for task in tasks} for host in hosts)
        return PlacementSet(
            placements=placements, space_size=len(placements), sampled=False
        )
    space = placement_space_size(feasibility.hosts_by_task)
    if placement_sample_limit is not None:
        if (
            isinstance(placement_sample_limit, bool)
            or not isinstance(placement_sample_limit, int)
            or placement_sample_limit < 1
        ):
            raise CertificationError(
                "placement_sample_limit must be a positive int or None, got "
                f"{placement_sample_limit!r}"
            )
    enumerable = space <= (
        HARD_ENUMERATION_CEILING
        if placement_sample_limit is None
        else placement_sample_limit
    )
    if enumerable:
        placements = tuple(
            _decode_index(index, tasks, options) for index in range(space)
        )
        return PlacementSet(
            placements=placements, space_size=space, sampled=False
        )
    if placement_sample_limit is None:
        raise PlacementSpaceError(
            f"the feasible placement space is {space} placements (limit "
            f"{HARD_ENUMERATION_CEILING}); pass placement_sample_limit to "
            "sample it, which the certificate will record"
        )
    if sampling_strategy == "stratified" and state is not None:
        matrix, pset = _placement_matrix(
            graph,
            feasibility,
            state,
            placement_sample_limit=placement_sample_limit,
            rng_seed=rng_seed,
            candidate_family=candidate_family,
            sampling_strategy="stratified",
            params=params,
        )
        host_ids = state._host_ids
        placements = tuple(
            {
                tasks[col]: host_ids[int(matrix[row_idx, col])]
                for col in range(len(tasks))
            }
            for row_idx in range(matrix.shape[0])
        )
        return replace(pset, placements=placements, _evaluated_override=None)
    count = min(placement_sample_limit, space)
    rng = random.Random(int(rng_seed))
    indices = _sample_space_indices(rng, space, count)
    placements = tuple(
        _decode_index(index, tasks, options) for index in indices
    )
    return PlacementSet(
        placements=placements,
        space_size=space,
        sampled=True,
        sample_size=count,
        rng_seed=int(rng_seed),
        sampling_strategy="uniform",
        stratum_counts={"anchor": 0, "frontier": 0, "extreme": 0, "uniform": count},
        uniform_slice=(0, count),
    )


# ---------------------------------------------------------------------------
# Delta under model forms
# ---------------------------------------------------------------------------

#: Name of the form in which a host's service rate multiplies the task's
#: execution cost. This is the twin's own physics.
FORM_MULTIPLICATIVE = "model_multiplicative_rate"

#: Name of the Amdahl partial-scaling form in which a fraction ``eta`` of
#: execution work scales with ``1 / mu_j`` while ``1 - eta`` stays anchored at
#: reference rate ``mu_ref``. Inter-host differences scale proportionally with
#: task size ``w_v`` and ``eta = 1`` recovers :data:`FORM_MULTIPLICATIVE`.
FORM_AMDAHL = "model_amdahl_partial"

#: Name of the legacy form in which a host's effect is additive in the fixed
#: per-task cost. Kept for diagnostic reporting and backward compatibility.
FORM_ADDITIVE = "model_additive_overhead"

_DELTA_BASES = (
    FORM_MULTIPLICATIVE,
    FORM_AMDAHL,
    FORM_ADDITIVE,
    "bounded",
    "measured",
)


@dataclass(frozen=True, slots=True)
class DeltaInterval:
    """The placement range under the bracketed model forms, and how the bounds arose.

    ``lower_ms``/``upper_ms`` are what the ``CertificateReport`` carries.
    ``lower_basis``/``upper_basis`` name the form behind each bound, so an
    artefact never prints an interval without saying which model produced which
    end of it. All three point ranges (``multiplicative_rate_ms``,
    ``amdahl_partial_ms``, and legacy ``additive_overhead_ms``) are recorded so
    diagnostic fields never disappear regardless of ``alternative_form``.
    """

    lower_ms: float
    upper_ms: float
    multiplicative_rate_ms: float
    additive_overhead_ms: float
    basis: str
    lower_basis: str
    upper_basis: str
    rate_min: float
    rate_max: float
    overhead_scale_ms: float
    per_task_host_spread_ms: float
    pinned_form: str | None = None
    #: Hosts whose service rates defined ``rate_min``/``rate_max`` for form B:
    #: the hosts that at least one task may legally use, not every node in the
    #: state. Empty only for reports built before this field.
    rate_scale_hosts: tuple[str, ...] = ()
    amdahl_partial_ms: float = 0.0
    amdahl_eta: float = DEFAULT_AMDAHL_ETA
    amdahl_mu_ref: float = DEFAULT_AMDAHL_MU_REF
    alternative_form: str = "amdahl"
    fused_single_startup: bool = False

    @property
    def straddles(self) -> bool:
        """Whether the two forms disagree about the size of the range."""
        return self.lower_ms < self.upper_ms

    @property
    def width_ratio(self) -> float:
        """``upper / lower``; ``inf`` when the lower bound is exactly zero."""
        if self.lower_ms <= 0.0:
            return math.inf
        return self.upper_ms / self.lower_ms

    def to_dict(self) -> dict[str, Any]:
        return {
            "lower_ms": self.lower_ms,
            "upper_ms": self.upper_ms,
            "basis": self.basis,
            "lower_basis": self.lower_basis,
            "upper_basis": self.upper_basis,
            "multiplicative_rate_ms": self.multiplicative_rate_ms,
            "amdahl_partial_ms": self.amdahl_partial_ms,
            "additive_overhead_ms": self.additive_overhead_ms,
            "amdahl_eta": self.amdahl_eta,
            "amdahl_mu_ref": self.amdahl_mu_ref,
            "alternative_form": self.alternative_form,
            "fused_single_startup": self.fused_single_startup,
            "interval_width_ratio": self.width_ratio,
            "straddles_forms": self.straddles,
            "pinned_form": self.pinned_form,
            "rate_min": self.rate_min,
            "rate_max": self.rate_max,
            "rate_heterogeneity": (
                self.rate_max / self.rate_min if self.rate_min > 0.0 else 0.0
            ),
            "overhead_scale_ms": self.overhead_scale_ms,
            "per_task_host_spread_ms": self.per_task_host_spread_ms,
            "rate_scale_hosts": list(self.rate_scale_hosts),
            "rate_scale_definition": (
                "rate_min/rate_max are taken over the hosts at least one task "
                "may legally use; a security-rejected or mask-forbidden actor "
                "cannot appear in any feasible placement and therefore cannot "
                "set the scale of the additive form"
            ),
            "forms": {
                FORM_MULTIPLICATIVE: (
                    "T_comp = d_0_task + (q_j + w_v + gamma*sum_sib w_u) / mu_j; "
                    "the host factor multiplies the task's execution cost, so "
                    "the range scales with per-task compute (single startup "
                    "d_0 + q_j/mu_j charged once under fused execution)"
                ),
                FORM_AMDAHL: (
                    "T_amd(v, h; eta) = d_0_task + (w_v + q_h + gamma*sum_sib w_u) "
                    "* ((1 - eta) / mu_ref + eta / mu_h); partial CPU scaling "
                    "whose inter-host compute differences scale proportionally "
                    "with w_v and recover model_multiplicative_rate at eta = 1"
                ),
                FORM_ADDITIVE: (
                    "T_comp = delta_disp*r_j + (q_j + w_v + gamma*sum_sib w_u) "
                    "with r_j = max_k mu_k / mu_j; legacy host-additive overhead "
                    "form (single startup charged once under fused execution)"
                ),
            },
            "identified_quantity": (
                "placement-only data identifies only the product "
                "delta_disp*(r_max - r_min), reported as "
                "per_task_host_spread_ms; a compute sweep is what separates the "
                "two forms"
            ),
            "interval_scope": (
                "exact 1D piecewise-linear elasticity range envelope "
                "[min_eta Delta(eta), max_eta Delta(eta)] over "
                "eta in [min(amdahl_eta, 1.0), max(amdahl_eta, 1.0)]"
                if self.alternative_form == "amdahl"
                else (
                    "the bounds are the placement ranges of the two named "
                    "forms; a convex mixture of the two host-factor "
                    "attributions need not lie inside the interval, because "
                    "the range is a convex function of the per-task host "
                    "coefficient and a convex function can dip between its "
                    "endpoints"
                )
            ),
            "measured_reference_per_task_ms": 0.0733,
            "measured_reference_source": (
                "four-actor micro-chain calibration: per-task "
                "execution-time host spread 0.0733 ms, which gives 4*0.0733 = "
                "0.29 ms on the 4-task chain"
            ),
        }


def _additive_form_state(
    state: ContinuumState,
    params: ModelParams,
    *,
    overhead_scale_ms: float,
    hosts: Sequence[str] | None = None,
) -> tuple[ContinuumState, dict[str, float], float, float]:
    """Build the form-B state, its per-host override, and the rate extremes.

    Returns ``(state_b, queue_override, rate_min, rate_max)``. ``state_b`` has
    every service rate replaced by 1.0 (so the rest of the service time is
    host-invariant *by construction*), and ``queue_override[j]`` carries the
    host's queue backlog plus ``overhead_scale_ms * (r_j - 1)``, which is the
    additive per-task host term. The twin's documented "per-host wall-clock
    wait" override is exactly that per-task additive cost, so form B is
    evaluated by the same ``evaluate_makespan`` recurrence as form A -- no
    second physics implementation exists in this package.

    ``overhead_scale_ms`` is the per-task cost the host factor multiplies:
    ``params.dispatch_ms`` by default, or the later session's 2.26 ms. It must
    reach this override -- :func:`_delta_interval` reports the same number as
    ``per_task_host_spread_ms``, and an artefact whose interval and its
    "identified quantity" disagree about the per-task scale would be internally
    contradictory.

    ``hosts`` restricts ``r_j = rate_max / mu_j`` to the hosts that can actually
    appear in a feasible placement (the union of ``Feasibility.hosts_by_task``).
    A security-rejected or mask-forbidden actor has no admissible placement, so
    it must not set ``rate_max``/``rate_min`` for the form the feasible
    placements are evaluated under. Nodes outside ``hosts`` keep
    ``r_j = 1`` (their override is the bare queue backlog); no feasible
    placement can reference them, so the value is never priced.

    Raises:
        CertificationError: ``hosts`` is empty or names a host absent from
            ``state``; ``overhead_scale_ms`` is not finite and non-negative.
    """
    scale = float(overhead_scale_ms)
    if not math.isfinite(scale) or scale < 0.0:
        raise CertificationError(
            f"overhead_scale_ms must be finite and non-negative, got {scale!r}"
        )
    if hosts is None:
        scale_hosts = tuple(state.host_ids)
    else:
        scale_hosts = tuple(dict.fromkeys(str(host) for host in hosts))
    if not scale_hosts:
        raise CertificationError(
            "the additive form needs at least one feasible host to define "
            "r_j = rate_max / mu_j"
        )
    unknown = sorted(set(scale_hosts) - set(state.host_ids))
    if unknown:
        raise CertificationError(
            f"additive-form hosts {unknown} are not hosts of the state "
            f"{tuple(state.host_ids)}"
        )
    rates = [float(state.node(host).service_rate) for host in scale_hosts]
    rate_min = min(rates)
    rate_max = max(rates)
    scale_set = set(scale_hosts)
    nodes: list[NodeState] = []
    override: dict[str, float] = {}
    for node in state.nodes:
        slow_down = (
            rate_max / float(node.service_rate)
            if node.host_id in scale_set
            else 1.0
        )
        nodes.append(
            NodeState(
                host_id=node.host_id,
                tier=node.tier,
                cpu_cores=node.cpu_cores,
                service_rate=1.0,
                cpu_utilization=node.cpu_utilization,
                memory_utilization=node.memory_utilization,
                queue_backlog_ms=node.queue_backlog_ms,
                signature_valid=node.signature_valid,
                quarantined=node.quarantined,
                risk_score=node.risk_score,
                capacity_ms=node.capacity_ms,
            )
        )
        override[node.host_id] = float(node.queue_backlog_ms) + scale * (
            slow_down - 1.0
        )
    state_b = ContinuumState(
        generation=state.generation,
        timestamp_ms=state.timestamp_ms,
        nodes=tuple(nodes),
        links=state.links,
        provenance=state.provenance,
    )
    return state_b, override, rate_min, rate_max


def _eligible_host_indices(
    feasibility: Feasibility, state: ContinuumState
) -> tuple[tuple[str, ...], np.ndarray]:
    """Hosts that can carry load for ``(graph, feasibility, state)``.

    ``H_elig = union_u N_sec(u) union {j in H : q_j > 0}``.
    """
    eligible_set = {
        host
        for opts in feasibility.hosts_by_task.values()
        for host in opts
    } | {
        node.host_id
        for node in state.nodes
        if float(node.queue_backlog_ms) > 0.0
    }
    eligible_hosts = tuple(sorted(eligible_set))
    host_to_idx = {h: idx for idx, h in enumerate(state._host_ids)}
    indices = np.asarray(
        [host_to_idx[h] for h in eligible_hosts], dtype=np.int64
    )
    return eligible_hosts, indices


def _stratified_placement_matrix(
    graph: TaskGraph,
    feasibility: Feasibility,
    state: ContinuumState,
    *,
    count: int,
    space: int,
    rng_seed: int,
    opt_indices: Sequence[np.ndarray],
    params: ModelParams = DEFAULT_PARAMS,
) -> tuple[np.ndarray, PlacementSet]:
    """Construct ``count`` distinct valid placements across 4 regimes.

    Strata:
      1. ``A_anchor`` -- Heuristic frontier anchors (masked HEFT, projected-load
         EFT, fastest-eligible greedy, least-projected-load greedy, top-25% and
         top-50% rate round-robin, and all ``|N_1|`` single-host fused plans).
      2. ``A_frontier`` (~35% of ``K``) -- 1-, 2-, and ``max(1, |V|//10)``-hop
         perturbations around anchors biased 75% toward top-half-rate eligible
         hosts and 25% across all eligible hosts.
      3. ``A_extreme`` (~15% of ``K``) -- Single-tier placements, slowest-host
         greedy, ping-pong transfer extremes, and 1-/2-host concentrated plans
         to bracket ``max C_phys`` and ``max C_shape`` for ``kappa``.
      4. ``A_unif`` (remaining ~50% of ``K``) -- Independent uniform draws from
         ``prod_u hosts_by_task[u]`` deduplicated against strata 1--3 so total
         distinct rows equal ``count`` and ``A_unif`` supports an unbiased
         ``rho_uniform_stratum`` check.

    For tiny budgets (``count < 32``), falls back cleanly to uniform sampling.
    """
    tasks = graph._task_names
    n_tasks = len(tasks)
    host_ids = state._host_ids
    n_hosts = len(host_ids)
    host_to_idx = {h: idx for idx, h in enumerate(host_ids)}
    rng = random.Random(int(rng_seed))

    if count < 32:
        raw_indices = _sample_space_indices(rng, space, count)
        matrix = np.empty((count, n_tasks), dtype=np.int32)
        if space < (1 << 63):
            rem = np.asarray(raw_indices, dtype=np.int64)
            for col in range(n_tasks - 1, -1, -1):
                opts = opt_indices[col]
                base = len(opts)
                matrix[:, col] = opts[rem % base]
                rem //= base
        else:
            opt_lists_tmp = [opts.tolist() for opts in opt_indices]
            bases = [len(opts) for opts in opt_lists_tmp]
            for row_idx, index in enumerate(raw_indices):
                remainder = index
                for col in range(n_tasks - 1, -1, -1):
                    remainder, digit = divmod(remainder, bases[col])
                    matrix[row_idx, col] = opt_lists_tmp[col][digit]
        return matrix, PlacementSet(
            placements=(),
            space_size=space,
            sampled=True,
            sample_size=count,
            rng_seed=int(rng_seed),
            sampling_strategy="stratified",
            stratum_counts={
                "anchor": 0,
                "frontier": 0,
                "extreme": 0,
                "uniform": count,
            },
            uniform_slice=(0, count),
            _evaluated_override=count,
        )

    task_to_col = {task: col for col, task in enumerate(tasks)}
    topo_order = graph._topological_order
    topo_cols = [task_to_col[t] for t in topo_order]
    compute_raw = graph._compute_ms_raw
    incoming_edges = graph._incoming_edges

    mu = [float(n.service_rate) for n in state.nodes]
    q = [float(n.queue_backlog_ms) for n in state.nodes]
    tiers = [str(n.tier) for n in state.nodes]
    dispatch = float(params.dispatch_ms)
    cno_factor = 1.0 + float(params.cno_overhead)
    link_by_pair = state._link_by_pair

    opt_lists: list[list[int]] = [opts.tolist() for opts in opt_indices]
    opt_sets: list[set[int]] = [set(opts) for opts in opt_lists]
    opt_by_rate_desc: list[list[int]] = [
        sorted(opts, key=lambda h: (-mu[h], h)) for opts in opt_lists
    ]
    opt_by_rate_asc: list[list[int]] = [
        list(reversed(desc)) for desc in opt_by_rate_desc
    ]
    opt_top25: list[list[int]] = [
        desc[: max(1, (len(desc) + 3) // 4)] for desc in opt_by_rate_desc
    ]
    opt_top50: list[list[int]] = [
        desc[: max(1, (len(desc) + 1) // 2)] for desc in opt_by_rate_desc
    ]
    opt_bottom50: list[list[int]] = [
        asc[: max(1, (len(asc) + 1) // 2)] for asc in opt_by_rate_asc
    ]
    multi_opt_cols = [col for col in range(n_tasks) if len(opt_lists[col]) > 1]

    eligible_pool = sorted(
        {h for opts in opt_lists for h in opts}, key=lambda h: (-mu[h], h)
    )
    all_tiers = ("edge", "fog", "cloud")
    opt_by_tier: dict[str, list[list[int]]] = {
        tier: [
            [h for h in opt_by_rate_desc[col] if tiers[h] == tier]
            for col in range(n_tasks)
        ]
        for tier in all_tiers
    }

    def _edge_xfer(h_src: int, h_dst: int, payload: float) -> float:
        if h_src == h_dst:
            return 0.0
        link = link_by_pair.get((host_ids[h_src], host_ids[h_dst]))
        if link is None:
            return math.inf
        bw = float(link.bandwidth_bytes_per_ms)
        if payload > 0.0 and bw <= 0.0:
            return math.inf
        ser = (
            0.0
            if payload == 0.0
            else payload / (bw * (1.0 - float(link.dos_degradation)))
        )
        return cno_factor * (float(link.latency_ms) + ser)

    seen: set[tuple[int, ...]] = set()
    anchor_rows: list[tuple[int, ...]] = []
    frontier_rows: list[tuple[int, ...]] = []
    extreme_rows: list[tuple[int, ...]] = []
    unif_rows: list[tuple[int, ...]] = []

    def _try_add(row: Sequence[int], bucket: list[tuple[int, ...]], cap: int) -> bool:
        if len(bucket) >= cap:
            return False
        key = tuple(int(h) for h in row)
        if key in seen:
            return False
        seen.add(key)
        bucket.append(key)
        return True

    # Budget partition: reserve ~50% for independent A_unif, ~35% for frontier
    # perturbations, ~15% for extremes, and anchors at the front.
    budget_unif = max(1, count // 2)
    non_unif_budget = count - budget_unif
    fused_hosts = _fused_family_hosts(feasibility)
    max_anchor = max(
        4, min(max(4, non_unif_budget // 2), len(fused_hosts) + 8)
    )

    # --- Stratum 1: Heuristic Frontier Anchors (A_anchor) ---
    # 1a. Masked HEFT-style EFT anchor (tracks per-host earliest ready time).
    heft_row = [0] * n_tasks
    heft_finish: dict[str, float] = {}
    host_ready = [q[h] / mu[h] for h in range(n_hosts)]
    for task in topo_order:
        col = task_to_col[task]
        w_v = compute_raw[task]
        edges = incoming_edges[task]
        best_h = opt_by_rate_desc[col][0]
        best_key = (math.inf, 0.0, best_h)
        for h in opt_by_rate_desc[col]:
            arrival = 0.0
            for parent, payload in edges:
                cand_arr = heft_finish[parent] + _edge_xfer(
                    heft_row[task_to_col[parent]], h, payload
                )
                if cand_arr > arrival:
                    arrival = cand_arr
            est = arrival if arrival >= host_ready[h] else host_ready[h]
            eft = est + dispatch + w_v / mu[h]
            key = (eft, -mu[h], h)
            if key < best_key:
                best_key = key
                best_h = h
        heft_row[col] = best_h
        heft_finish[task] = best_key[0]
        host_ready[best_h] = best_key[0]
    _try_add(heft_row, anchor_rows, max_anchor)

    # 1b. Masked projected-load EFT anchor:
    #     max_parent(finish[p] + edge_lat(h_p, h)) + dispatch + (q_h + placed_h + w_u) / mu_h
    eft_row = [0] * n_tasks
    eft_finish: dict[str, float] = {}
    placed_eft = [0.0] * n_hosts
    for task in topo_order:
        col = task_to_col[task]
        w_v = compute_raw[task]
        edges = incoming_edges[task]
        best_h = opt_by_rate_desc[col][0]
        best_key = (math.inf, 0.0, best_h)
        for h in opt_by_rate_desc[col]:
            arrival = 0.0
            for parent, payload in edges:
                cand_arr = eft_finish[parent] + _edge_xfer(
                    eft_row[task_to_col[parent]], h, payload
                )
                if cand_arr > arrival:
                    arrival = cand_arr
            eft = arrival + dispatch + (q[h] + placed_eft[h] + w_v) / mu[h]
            key = (eft, -mu[h], h)
            if key < best_key:
                best_key = key
                best_h = h
        eft_row[col] = best_h
        eft_finish[task] = best_key[0]
        placed_eft[best_h] += w_v
    _try_add(eft_row, anchor_rows, max_anchor)

    # 1c. Fastest-eligible greedy (argmax mu_h, ties broken by least placed demand).
    fast_row = [0] * n_tasks
    placed_fast = [0.0] * n_hosts
    for task in topo_order:
        col = task_to_col[task]
        w_v = compute_raw[task]
        best_h = min(
            opt_lists[col], key=lambda h: (-mu[h], placed_fast[h], h)
        )
        fast_row[col] = best_h
        placed_fast[best_h] += w_v
    _try_add(fast_row, anchor_rows, max_anchor)

    # 1d. Least-projected-load greedy (argmin (q_h + placed_h + w_u) / mu_h).
    load_row = [0] * n_tasks
    placed_load = [0.0] * n_hosts
    for task in topo_order:
        col = task_to_col[task]
        w_v = compute_raw[task]
        best_h = min(
            opt_lists[col],
            key=lambda h: ((q[h] + placed_load[h] + w_v) / mu[h], h),
        )
        load_row[col] = best_h
        placed_load[best_h] += w_v
    _try_add(load_row, anchor_rows, max_anchor)

    # 1e. Fast-tier round-robin anchors (top-25% and top-50% highest-mu hosts).
    top25_row = [0] * n_tasks
    top50_row = [0] * n_tasks
    for idx, col in enumerate(topo_cols):
        top25_row[col] = opt_top25[col][idx % len(opt_top25[col])]
        top50_row[col] = opt_top50[col][idx % len(opt_top50[col])]
    _try_add(top25_row, anchor_rows, max_anchor)
    _try_add(top50_row, anchor_rows, max_anchor)

    n_heur_anchors = len(anchor_rows)

    # 1f. All |N_1| single-host fused placements (fastest hosts first).
    fused_idx_sorted = sorted(
        (host_to_idx[h] for h in fused_hosts), key=lambda h: (-mu[h], h)
    )
    for h_idx in fused_idx_sorted:
        _try_add([h_idx] * n_tasks, anchor_rows, max_anchor)

    remaining_non_unif = max(0, non_unif_budget - len(anchor_rows))
    target_extreme = (
        min(remaining_non_unif // 2, max(2, int(round(0.15 * count))))
        if remaining_non_unif >= 4
        else remaining_non_unif // 2
    )
    target_frontier = max(0, remaining_non_unif - target_extreme)

    # --- Stratum 2: k-Hop Frontier Perturbations (A_frontier) ---
    if target_frontier > 0 and anchor_rows and multi_opt_cols:
        hop_choices = tuple(
            sorted(
                {
                    min(h, len(multi_opt_cols))
                    for h in (1, 2, max(1, n_tasks // 10))
                }
            )
        )
        heur_pool = anchor_rows[: max(1, n_heur_anchors)]
        max_attempts = target_frontier * 12 + 64
        attempts = 0
        while len(frontier_rows) < target_frontier and attempts < max_attempts:
            attempts += 1
            base = (
                rng.choice(heur_pool)
                if rng.random() < 0.65
                else rng.choice(anchor_rows)
            )
            k_hops = rng.choice(hop_choices)
            cols = rng.sample(multi_opt_cols, k_hops)
            cand = list(base)
            for col in cols:
                cur = cand[col]
                if rng.random() < 0.75 and len(opt_top50[col]) > 1:
                    pool = opt_top50[col]
                else:
                    pool = opt_lists[col]
                pick = rng.choice(pool)
                if pick == cur and len(pool) > 1:
                    pick = rng.choice(pool)
                    if pick == cur:
                        alt_idx = (pool.index(cur) + 1) % len(pool)
                        pick = pool[alt_idx]
                cand[col] = pick
            _try_add(cand, frontier_rows, target_frontier)

    # --- Stratum 3: Concentration & Tier Extremes (A_extreme) ---
    if target_extreme > 0:
        # 3a. Slowest-host concentrated & spread greedy.
        slow_conc = [0] * n_tasks
        placed_sc = [0.0] * n_hosts
        for task in topo_order:
            col = task_to_col[task]
            w_v = compute_raw[task]
            best_h = min(
                opt_lists[col], key=lambda h: (mu[h], -placed_sc[h], h)
            )
            slow_conc[col] = best_h
            placed_sc[best_h] += w_v
        _try_add(slow_conc, extreme_rows, target_extreme)

        slow_spread = [0] * n_tasks
        placed_ss = [0.0] * n_hosts
        for task in topo_order:
            col = task_to_col[task]
            w_v = compute_raw[task]
            best_h = min(
                opt_lists[col], key=lambda h: (mu[h], placed_ss[h], h)
            )
            slow_spread[col] = best_h
            placed_ss[best_h] += w_v
        _try_add(slow_spread, extreme_rows, target_extreme)

        # 3b. Single-tier placements (edge/fog/cloud) where admissible.
        present_tiers: list[str] = []
        for tier in all_tiers:
            if any(opt_by_tier[tier][col] for col in range(n_tasks)):
                present_tiers.append(tier)
                t_fast = [
                    (
                        opt_by_tier[tier][col][0]
                        if opt_by_tier[tier][col]
                        else opt_by_rate_desc[col][0]
                    )
                    for col in range(n_tasks)
                ]
                t_slow = [
                    (
                        opt_by_tier[tier][col][-1]
                        if opt_by_tier[tier][col]
                        else opt_by_rate_asc[col][0]
                    )
                    for col in range(n_tasks)
                ]
                t_rr = [0] * n_tasks
                for idx, col in enumerate(topo_cols):
                    t_opts = opt_by_tier[tier][col] or opt_lists[col]
                    t_rr[col] = t_opts[idx % len(t_opts)]
                _try_add(t_fast, extreme_rows, target_extreme)
                _try_add(t_slow, extreme_rows, target_extreme)
                _try_add(t_rr, extreme_rows, target_extreme)

        # 3c. Cross-host ping-pong between slowest and fastest eligible hosts.
        ping_pong = [0] * n_tasks
        for idx, col in enumerate(topo_cols):
            ping_pong[col] = (
                opt_by_rate_asc[col][0]
                if idx % 2 == 0
                else opt_by_rate_desc[col][0]
            )
        _try_add(ping_pong, extreme_rows, target_extreme)

        # 3d. Single-host concentrated plans for every eligible host.
        for h_idx in eligible_pool:
            conc = [
                h_idx if h_idx in opt_sets[col] else opt_by_rate_asc[col][0]
                for col in range(n_tasks)
            ]
            _try_add(conc, extreme_rows, target_extreme)

        # 3e. Randomized 1-/2-host concentration, single-tier, and slow-biased draws.
        max_attempts = target_extreme * 12 + 64
        attempts = 0
        while len(extreme_rows) < target_extreme and attempts < max_attempts:
            attempts += 1
            mode_draw = rng.random()
            if mode_draw < 0.50 and len(eligible_pool) >= 2:
                h1, h2 = rng.sample(eligible_pool, 2)
                p1 = rng.choice((0.5, 0.8, 0.9))
                cand = [0] * n_tasks
                for col in range(n_tasks):
                    s = opt_sets[col]
                    in1 = h1 in s
                    in2 = h2 in s
                    if in1 and in2:
                        cand[col] = h1 if rng.random() < p1 else h2
                    elif in1:
                        cand[col] = h1
                    elif in2:
                        cand[col] = h2
                    else:
                        cand[col] = rng.choice(opt_lists[col])
            elif mode_draw < 0.75 and present_tiers:
                tier = rng.choice(present_tiers)
                cand = [
                    rng.choice(opt_by_tier[tier][col] or opt_lists[col])
                    for col in range(n_tasks)
                ]
            else:
                cand = [
                    rng.choice(opt_bottom50[col])
                    if rng.random() < 0.75
                    else rng.choice(opt_lists[col])
                    for col in range(n_tasks)
                ]
            _try_add(cand, extreme_rows, target_extreme)

    # --- Stratum 4: Independent Uniform Random Stratum (A_unif) ---
    needed_unif = count - (
        len(anchor_rows) + len(frontier_rows) + len(extreme_rows)
    )
    if needed_unif > 0:
        max_attempts = needed_unif * 20 + 256
        attempts = 0
        while len(unif_rows) < needed_unif and attempts < max_attempts:
            attempts += 1
            cand_key = tuple(rng.choice(opts) for opts in opt_lists)
            if cand_key not in seen:
                seen.add(cand_key)
                unif_rows.append(cand_key)
        # Fallback if space is very close to count and random sampling collides.
        if len(unif_rows) < needed_unif:
            bases = [len(opts) for opts in opt_lists]
            start_idx = rng.randrange(space)
            step = 1
            for offset in range(space):
                if len(unif_rows) >= needed_unif:
                    break
                index = (start_idx + offset * step) % space
                rem = index
                decoded = [0] * n_tasks
                for col in range(n_tasks - 1, -1, -1):
                    rem, digit = divmod(rem, bases[col])
                    decoded[col] = opt_lists[col][digit]
                key = tuple(decoded)
                if key not in seen:
                    seen.add(key)
                    unif_rows.append(key)

    all_rows = anchor_rows + frontier_rows + extreme_rows + unif_rows
    unif_start = len(anchor_rows) + len(frontier_rows) + len(extreme_rows)
    unif_end = len(all_rows)
    matrix = np.asarray(all_rows, dtype=np.int32)
    return matrix, PlacementSet(
        placements=(),
        space_size=space,
        sampled=True,
        sample_size=len(all_rows),
        rng_seed=int(rng_seed),
        sampling_strategy="stratified",
        stratum_counts={
            "anchor": len(anchor_rows),
            "frontier": len(frontier_rows),
            "extreme": len(extreme_rows),
            "uniform": len(unif_rows),
        },
        uniform_slice=(unif_start, unif_end),
        _evaluated_override=len(all_rows),
    )


def _placement_matrix(
    graph: TaskGraph,
    feasibility: Feasibility,
    state: ContinuumState,
    *,
    placement_sample_limit: int | None,
    rng_seed: int,
    candidate_family: str = "all",
    sampling_strategy: str = "stratified",
    params: ModelParams = DEFAULT_PARAMS,
) -> tuple[np.ndarray, PlacementSet]:
    """Build the ``(K, T)`` host-index placement matrix without dict allocation."""
    if sampling_strategy not in SAMPLING_STRATEGIES:
        raise CertificationError(
            f"sampling_strategy must be one of {list(SAMPLING_STRATEGIES)}, "
            f"got {sampling_strategy!r}"
        )
    tasks = graph._task_names
    host_to_idx = {h: idx for idx, h in enumerate(state._host_ids)}
    n_tasks = len(tasks)
    if candidate_family == "fused":
        hosts = _fused_family_hosts(feasibility)
        if not hosts:
            raise CertificationError(
                "the fused candidate family is empty: no security-verified host "
                "is permitted for every task by the tier mask "
                f"(per-task candidates: "
                f"{ {task: list(feasibility.hosts_by_task[task]) for task in tasks} }"
                "), so no single-host placement is admissible and a fused "
                "certificate would grade a family the mask forbids. Certify the "
                "full family instead, or remove the mask that forbids every "
                "single-host placement."
            )
        host_indices = np.asarray([host_to_idx[h] for h in hosts], dtype=np.int32)
        matrix = np.repeat(host_indices[:, None], n_tasks, axis=1)
        return matrix, PlacementSet(
            placements=(),
            space_size=len(hosts),
            sampled=False,
            _evaluated_override=len(hosts),
        )

    space = placement_space_size(feasibility.hosts_by_task)
    if placement_sample_limit is not None:
        if (
            isinstance(placement_sample_limit, bool)
            or not isinstance(placement_sample_limit, int)
            or placement_sample_limit < 1
        ):
            raise CertificationError(
                "placement_sample_limit must be a positive int or None, got "
                f"{placement_sample_limit!r}"
            )
    enumerable = space <= (
        HARD_ENUMERATION_CEILING
        if placement_sample_limit is None
        else placement_sample_limit
    )
    opt_indices = [
        np.asarray(
            [host_to_idx[h] for h in feasibility.hosts_by_task[task]],
            dtype=np.int32,
        )
        for task in tasks
    ]
    if enumerable:
        k_count = space
        matrix = np.empty((k_count, n_tasks), dtype=np.int32)
        rem = np.arange(k_count, dtype=np.int64)
        for col in range(n_tasks - 1, -1, -1):
            opts = opt_indices[col]
            base = len(opts)
            matrix[:, col] = opts[rem % base]
            rem //= base
        return matrix, PlacementSet(
            placements=(),
            space_size=space,
            sampled=False,
            _evaluated_override=k_count,
        )

    if placement_sample_limit is None:
        raise PlacementSpaceError(
            f"the feasible placement space is {space} placements (limit "
            f"{HARD_ENUMERATION_CEILING}); pass placement_sample_limit to "
            "sample it, which the certificate will record"
        )
    count = min(placement_sample_limit, space)
    if sampling_strategy == "stratified":
        return _stratified_placement_matrix(
            graph,
            feasibility,
            state,
            count=count,
            space=space,
            rng_seed=rng_seed,
            opt_indices=opt_indices,
            params=params,
        )

    rng = random.Random(int(rng_seed))
    raw_indices = _sample_space_indices(rng, space, count)
    matrix = np.empty((count, n_tasks), dtype=np.int32)
    if space < (1 << 63):
        rem = np.asarray(raw_indices, dtype=np.int64)
        for col in range(n_tasks - 1, -1, -1):
            opts = opt_indices[col]
            base = len(opts)
            matrix[:, col] = opts[rem % base]
            rem //= base
    else:
        opt_lists = [opts.tolist() for opts in opt_indices]
        bases = [len(opts) for opts in opt_lists]
        for row_idx, index in enumerate(raw_indices):
            remainder = index
            for col in range(n_tasks - 1, -1, -1):
                remainder, digit = divmod(remainder, bases[col])
                matrix[row_idx, col] = opt_lists[col][digit]
    return matrix, PlacementSet(
        placements=(),
        space_size=space,
        sampled=True,
        sample_size=count,
        rng_seed=int(rng_seed),
        sampling_strategy="uniform",
        stratum_counts={
            "anchor": 0,
            "frontier": 0,
            "extreme": 0,
            "uniform": count,
        },
        uniform_slice=(0, count),
        _evaluated_override=count,
    )


def _upper_envelope_lines(
    lines: Sequence[tuple[float, float]],
    x_lo: float,
    x_hi: float,
) -> list[tuple[float, float, float, float]]:
    """Exact 1D upper convex hull of affine lines ``a + b * x`` on ``[x_lo, x_hi]``.

    Returns sorted contiguous segments ``[(x0, x1, a, b), ...]`` covering
    ``[x_lo, x_hi]`` with strictly increasing slopes ``b``.
    """
    if not lines:
        raise CertificationError("upper envelope requires at least one line")
    if len(lines) == 1:
        a0, b0 = lines[0]
        return [(x_lo, x_hi, a0, b0)]
    ordered = sorted(lines, key=lambda item: (item[1], item[0]))
    hull: list[tuple[float, float, float]] = []
    for a, b in ordered:
        if not hull:
            hull.append((x_lo, a, b))
            continue
        _, top_a, top_b = hull[-1]
        if a + b * x_hi <= top_a + top_b * x_hi:
            continue
        while hull:
            xs, pa, pb = hull[-1]
            if a + b * xs >= pa + pb * xs:
                hull.pop()
                continue
            denom = b - pb
            if denom <= 0.0:
                hull.pop()
                continue
            xc = (pa - a) / denom
            if xc <= xs:
                hull.pop()
                continue
            if xc >= x_hi:
                break
            hull.append((xc, a, b))
            break
        else:
            hull.append((x_lo, a, b))
    n_hull = len(hull)
    segs: list[tuple[float, float, float, float]] = []
    for idx in range(n_hull):
        x0, a, b = hull[idx]
        x1 = hull[idx + 1][0] if idx + 1 < n_hull else x_hi
        if x1 > x0:
            segs.append((x0, x1, a, b))
    if not segs:
        _, a, b = hull[-1]
        segs.append((x_lo, x_hi, a, b))
    return segs


def _lower_envelope_lines(
    lines: Sequence[tuple[float, float]],
    x_lo: float,
    x_hi: float,
) -> list[tuple[float, float, float, float]]:
    """Exact 1D lower convex hull of affine lines ``a + b * x`` on ``[x_lo, x_hi]``."""
    neg_segs = _upper_envelope_lines(
        [(-a, -b) for (a, b) in lines], x_lo, x_hi
    )
    return [(x0, x1, -a, -b) for (x0, x1, a, b) in neg_segs]


def _pwl_min(
    pwl_a: Sequence[tuple[float, float, float, float]],
    pwl_b: Sequence[tuple[float, float, float, float]],
) -> list[tuple[float, float, float, float]]:
    """Exact pointwise minimum of two contiguous PWL functions on the same domain."""
    na = len(pwl_a)
    nb = len(pwl_b)
    if na == 0:
        return list(pwl_b)
    if nb == 0:
        return list(pwl_a)
    out: list[tuple[float, float, float, float]] = []

    def _emit(x0: float, x1: float, a: float, b: float) -> None:
        if x1 <= x0:
            return
        if out and out[-1][2] == a and out[-1][3] == b:
            prev_x0, _, pa, pb = out[-1]
            out[-1] = (prev_x0, x1, pa, pb)
        else:
            out.append((x0, x1, a, b))

    ia = 0
    ib = 0
    x = pwl_a[0][0]
    while ia < na and ib < nb:
        _, xa1, aa, ba = pwl_a[ia]
        _, xb1, ab, bb = pwl_b[ib]
        x_end = xa1 if xa1 <= xb1 else xb1
        if x_end > x:
            va0 = aa + ba * x
            vb0 = ab + bb * x
            va1 = aa + ba * x_end
            vb1 = ab + bb * x_end
            if va0 <= vb0 and va1 <= vb1:
                _emit(x, x_end, aa, ba)
            elif vb0 <= va0 and vb1 <= va1:
                _emit(x, x_end, ab, bb)
            else:
                denom = ba - bb
                if denom == 0.0:
                    if va0 + va1 <= vb0 + vb1:
                        _emit(x, x_end, aa, ba)
                    else:
                        _emit(x, x_end, ab, bb)
                else:
                    xc = (ab - aa) / denom
                    if xc <= x:
                        if va1 <= vb1:
                            _emit(x, x_end, aa, ba)
                        else:
                            _emit(x, x_end, ab, bb)
                    elif xc >= x_end:
                        if va0 <= vb0:
                            _emit(x, x_end, aa, ba)
                        else:
                            _emit(x, x_end, ab, bb)
                    elif va0 < vb0:
                        _emit(x, xc, aa, ba)
                        _emit(xc, x_end, ab, bb)
                    else:
                        _emit(x, xc, ab, bb)
                        _emit(xc, x_end, aa, ba)
            x = x_end
        if xa1 <= x_end:
            ia += 1
        if xb1 <= x_end:
            ib += 1
    return out


def _upper_bound_dominated_by_pwl(
    c_u: float,
    d_u: float,
    m_hi_pwl: Sequence[tuple[float, float, float, float]],
    tol: float,
) -> bool:
    """Return True iff affine ``c_u + d_u * x < m_hi_pwl(x) - tol`` everywhere."""
    for x0, x1, a_m, b_m in m_hi_pwl:
        if c_u + d_u * x0 >= a_m + b_m * x0 - tol:
            return False
        if c_u + d_u * x1 >= a_m + b_m * x1 - tol:
            return False
    return True


def _lower_bound_dominated_by_pwl(
    a0: float,
    b0: float,
    a1: float,
    b1: float,
    eta_star: float,
    has_kink: bool,
    m_lo_pwl: Sequence[tuple[float, float, float, float]],
    tol: float,
) -> bool:
    """Return True iff ``max(L0(x), L1(x)) > m_lo_pwl(x) + tol`` everywhere."""
    for x0, x1, c_m, d_m in m_lo_pwl:
        l0 = a0 + b0 * x0
        r0 = a1 + b1 * x0
        if (l0 if l0 >= r0 else r0) <= c_m + d_m * x0 + tol:
            return False
        l1 = a0 + b0 * x1
        r1 = a1 + b1 * x1
        if (l1 if l1 >= r1 else r1) <= c_m + d_m * x1 + tol:
            return False
        if has_kink and x0 < eta_star < x1:
            lk = a0 + b0 * eta_star
            rk = a1 + b1 * eta_star
            if (lk if lk >= rk else rk) <= c_m + d_m * eta_star + tol:
                return False
    return True


def _exact_placement_amdahl_pwl(
    row: np.ndarray,
    *,
    topo_order: Sequence[str],
    task_to_col: Mapping[str, int],
    compute_raw: Mapping[str, float],
    incoming_edges: Mapping[str, Sequence[tuple[str, float]]],
    sib_weighted: Mapping[str, Sequence[tuple[str, float]]],
    s0: np.ndarray,
    s1: np.ndarray,
    q: np.ndarray,
    p_eff: np.ndarray,
    dispatch: float,
    contention_enabled: bool,
    fused_dispatch: bool,
    fused_single_worker: bool = False,
    fused_off_cp_ms: float = 0.0,
    transfer_cache: Mapping[float, np.ndarray],
    eta_min: float,
    eta_max: float,
) -> list[tuple[float, float, float, float]]:
    """Exact convex PWL makespan ``J_i(eta)`` on ``[eta_min, eta_max]`` for one row."""
    if fused_dispatch and fused_single_worker:
        h0 = int(row[0])
        total_w = float(sum(compute_raw.values()))
        w_tot = total_w + float(q[h0])
        return [
            (
                eta_min,
                eta_max,
                dispatch + fused_off_cp_ms + w_tot * float(s0[h0]),
                w_tot * float(s1[h0]),
            )
        ]
    finish_pwl: dict[str, list[tuple[float, float, float, float]]] = {}
    for task in topo_order:
        col_v = task_to_col[task]
        h_v = int(row[col_v])
        w_v = compute_raw[task]
        w_eff_compute = w_v
        if contention_enabled:
            weighted = sib_weighted[task]
            if weighted:
                sib = 0.0
                for other, w_u in weighted:
                    if int(row[task_to_col[other]]) == h_v:
                        sib += w_u
                if sib != 0.0:
                    w_eff_compute = max(
                        w_v, (w_v + sib) / float(p_eff[h_v])
                    )
        s0_h = float(s0[h_v])
        s1_h = float(s1[h_v])
        q_h = float(q[h_v])
        if fused_dispatch:
            a_v = w_eff_compute * s0_h
            b_v = w_eff_compute * s1_h
        else:
            a_v = dispatch + w_eff_compute * s0_h
            b_v = w_eff_compute * s1_h
        edges = incoming_edges[task]
        if not edges:
            if fused_dispatch:
                finish_pwl[task] = [(eta_min, eta_max, a_v, b_v)]
            else:
                finish_pwl[task] = [
                    (eta_min, eta_max, q_h * s0_h + a_v, q_h * s1_h + b_v)
                ]
        else:
            incoming_lines: list[tuple[float, float]] = []
            if not fused_dispatch and q_h > 0.0:
                incoming_lines.append((q_h * s0_h, q_h * s1_h))
            for parent, payload in edges:
                h_u = int(row[task_to_col[parent]])
                t_edge = float(transfer_cache[payload][h_u, h_v])
                for _, _, pa, pb in finish_pwl[parent]:
                    incoming_lines.append((pa + t_edge, pb))
            if len(incoming_lines) == 1:
                sa, sb = incoming_lines[0]
                finish_pwl[task] = [(eta_min, eta_max, sa + a_v, sb + b_v)]
            else:
                start_pwl = _upper_envelope_lines(
                    incoming_lines, eta_min, eta_max
                )
                finish_pwl[task] = [
                    (x0, x1, sa + a_v, sb + b_v)
                    for (x0, x1, sa, sb) in start_pwl
                ]
    all_lines: list[tuple[float, float]] = []
    for segs in finish_pwl.values():
        for _, _, fa, fb in segs:
            all_lines.append((fa, fb))
    j_pwl = _upper_envelope_lines(all_lines, eta_min, eta_max)
    if fused_dispatch:
        h0 = int(row[0])
        ea = dispatch + fused_off_cp_ms + float(q[h0]) * float(s0[h0])
        eb = float(q[h0]) * float(s1[h0])
        j_pwl = [(x0, x1, ja + ea, jb + eb) for (x0, x1, ja, jb) in j_pwl]
    return j_pwl


def _amdahl_range_envelope(
    graph: TaskGraph,
    matrix: np.ndarray,
    *,
    eta_min: float,
    eta_max: float,
    s0: np.ndarray,
    s1: np.ndarray,
    q: np.ndarray,
    p_eff: np.ndarray,
    dispatch: float,
    contention_enabled: bool,
    fused_dispatch: bool,
    fused_single_worker: bool = False,
    fused_off_cp_ms: float = 0.0,
    transfer_cache: Mapping[float, np.ndarray],
    j_lo: np.ndarray,
    a_lo: np.ndarray,
    b_lo: np.ndarray,
    j_hi: np.ndarray,
    a_hi: np.ndarray,
    b_hi: np.ndarray,
    delta_a: float,
    delta_amd: float,
) -> tuple[float, float]:
    """Exact ``(min_eta Delta(eta), max_eta Delta(eta))`` over ``[eta_min, eta_max]``.

    Uses exact convexity bounds from the vectorized endpoint supporting lines
    ``L_i(eta) = max(a_lo[i] + b_lo[i]*eta, a_hi[i] + b_hi[i]*eta) <= J_i(eta)``
    and secant chords ``U_i(eta) >= J_i(eta)`` to prune non-extremal placements
    without approximation, runs exact 1D upper-convex-hull topological
    propagation only on surviving non-affine placements, constructs the exact
    upper envelope ``M(eta)`` and lower envelope ``m(eta)``, and evaluates
    ``M(eta) - m(eta)`` at both endpoints and every interior breakpoint.
    """
    n_rows = int(matrix.shape[0])
    if n_rows <= 1:
        return (0.0, 0.0)
    span = eta_max - eta_min
    if span <= 0.0:
        return (delta_a, delta_a)

    tasks = graph._task_names
    task_to_col = {task: col for col, task in enumerate(tasks)}
    topo_order = graph._topological_order
    compute_raw = graph._compute_ms_raw
    incoming_edges = graph._incoming_edges
    sib_weighted = graph._concurrent_siblings_weighted

    # Exact secant chord U_i(eta) = c_u[i] + d_u[i] * eta >= J_i(eta).
    d_u = (j_hi - j_lo) / span
    c_u = j_lo - d_u * eta_min

    # Scale-relative tolerance (conservative for pruning).
    scale_ms = max(
        1.0,
        float(np.max(np.abs(j_lo))),
        float(np.max(np.abs(j_hi))),
    )
    prune_tol = 1e-11 * scale_ms

    pwl_cache: dict[int, list[tuple[float, float, float, float]]] = {}

    def _get_pwl(idx: int) -> list[tuple[float, float, float, float]]:
        cached = pwl_cache.get(idx)
        if cached is not None:
            return cached
        a0_i = float(a_lo[idx])
        b0_i = float(b_lo[idx])
        a1_i = float(a_hi[idx])
        b1_i = float(b_hi[idx])
        j0_i = float(j_lo[idx])
        j1_i = float(j_hi[idx])
        aff_tol_i = 1e-13 * max(1.0, abs(j0_i), abs(j1_i))
        # Exact affine certificate: if L_i0 matches J_i at eta_max (or L_i1 at eta_min),
        # then J_i is identically that single affine line on [eta_min, eta_max].
        if abs((a0_i + b0_i * eta_max) - j1_i) <= aff_tol_i:
            segs = [(eta_min, eta_max, a0_i, b0_i)]
        elif abs((a1_i + b1_i * eta_min) - j0_i) <= aff_tol_i:
            segs = [(eta_min, eta_max, a1_i, b1_i)]
        else:
            segs = _exact_placement_amdahl_pwl(
                matrix[idx],
                topo_order=topo_order,
                task_to_col=task_to_col,
                compute_raw=compute_raw,
                incoming_edges=incoming_edges,
                sib_weighted=sib_weighted,
                s0=s0,
                s1=s1,
                q=q,
                p_eff=p_eff,
                dispatch=dispatch,
                contention_enabled=contention_enabled,
                fused_dispatch=fused_dispatch,
                fused_single_worker=fused_single_worker,
                fused_off_cp_ms=fused_off_cp_ms,
                transfer_cache=transfer_cache,
                eta_min=eta_min,
                eta_max=eta_max,
            )
        pwl_cache[idx] = segs
        return segs

    # --- 1. Exact Upper Envelope M(eta) = max_i J_i(eta) ---
    i_hi0 = int(np.argmax(j_lo))
    i_hi1 = int(np.argmax(j_hi))
    eta_mid = 0.5 * (eta_min + eta_max)
    l_mid = np.maximum(a_lo + b_lo * eta_mid, a_hi + b_hi * eta_mid)
    i_him = int(np.argmax(l_mid))
    seed_hi_lines: list[tuple[float, float]] = [
        (float(a_lo[i_hi0]), float(b_lo[i_hi0])),
        (float(a_hi[i_hi0]), float(b_hi[i_hi0])),
        (float(a_lo[i_hi1]), float(b_lo[i_hi1])),
        (float(a_hi[i_hi1]), float(b_hi[i_hi1])),
        (float(a_lo[i_him]), float(b_lo[i_him])),
        (float(a_hi[i_him]), float(b_hi[i_him])),
    ]
    m_hi_lb = _upper_envelope_lines(seed_hi_lines, eta_min, eta_max)

    def _filter_hi_candidates(
        cand_idx: np.ndarray | None,
        lb_pwl: Sequence[tuple[float, float, float, float]],
    ) -> np.ndarray:
        verts = [(seg[0], seg[2] + seg[3] * seg[0]) for seg in lb_pwl]
        last = lb_pwl[-1]
        verts.append((last[1], last[2] + last[3] * last[1]))
        if cand_idx is None:
            keep = (j_lo >= verts[0][1] - prune_tol) | (
                j_hi >= verts[-1][1] - prune_tol
            )
            for xv, lb_v in verts[1:-1]:
                keep |= (c_u + d_u * xv) >= (lb_v - prune_tol)
            return np.flatnonzero(keep)
        c_sub = c_u[cand_idx]
        d_sub = d_u[cand_idx]
        keep = (j_lo[cand_idx] >= verts[0][1] - prune_tol) | (
            j_hi[cand_idx] >= verts[-1][1] - prune_tol
        )
        for xv, lb_v in verts[1:-1]:
            keep |= (c_sub + d_sub * xv) >= (lb_v - prune_tol)
        return cand_idx[keep]

    surv_hi = _filter_hi_candidates(None, m_hi_lb)
    if surv_hi.size > 32:
        tight_lines = [
            (float(a_lo[i]), float(b_lo[i])) for i in surv_hi.tolist()
        ] + [(float(a_hi[i]), float(b_hi[i])) for i in surv_hi.tolist()]
        m_hi_lb = _upper_envelope_lines(tight_lines, eta_min, eta_max)
        surv_hi = _filter_hi_candidates(surv_hi, m_hi_lb)

    # Order survivors descending by best endpoint so running M_pwl tightens immediately.
    hi_scores = np.maximum(j_lo[surv_hi], j_hi[surv_hi])
    hi_order = surv_hi[np.argsort(-hi_scores, kind="mergesort")]
    m_hi_pwl: list[tuple[float, float, float, float]] = []
    m_hi_lines: list[tuple[float, float]] = []
    for idx_val in hi_order.tolist():
        if m_hi_pwl and _upper_bound_dominated_by_pwl(
            float(c_u[idx_val]), float(d_u[idx_val]), m_hi_pwl, prune_tol
        ):
            continue
        segs = _get_pwl(idx_val)
        for _, _, sa, sb in segs:
            m_hi_lines.append((sa, sb))
        m_hi_pwl = _upper_envelope_lines(m_hi_lines, eta_min, eta_max)
        m_hi_lines = [(sa, sb) for (_, _, sa, sb) in m_hi_pwl]

    # --- 2. Exact Lower Envelope m(eta) = min_i J_i(eta) ---
    i_lo0 = int(np.argmin(j_lo))
    i_lo1 = int(np.argmin(j_hi))
    i_lom = int(np.argmin(c_u + d_u * eta_mid))
    seed_lo_lines: list[tuple[float, float]] = [
        (float(c_u[i_lo0]), float(d_u[i_lo0])),
        (float(c_u[i_lo1]), float(d_u[i_lo1])),
        (float(c_u[i_lom]), float(d_u[i_lom])),
    ]
    m_lo_ub = _lower_envelope_lines(seed_lo_lines, eta_min, eta_max)

    def _filter_lo_candidates(
        cand_idx: np.ndarray | None,
        ub_pwl: Sequence[tuple[float, float, float, float]],
    ) -> np.ndarray:
        verts = [(seg[0], seg[2] + seg[3] * seg[0]) for seg in ub_pwl]
        last = ub_pwl[-1]
        verts.append((last[1], last[2] + last[3] * last[1]))
        if cand_idx is None:
            keep = (j_lo <= verts[0][1] + prune_tol) | (
                j_hi <= verts[-1][1] + prune_tol
            )
            for yv, ub_v in verts[1:-1]:
                lv = np.maximum(a_lo + b_lo * yv, a_hi + b_hi * yv)
                keep |= lv <= (ub_v + prune_tol)
            # Only check the interior kink for rejected rows whose slopes differ.
            db = b_hi - b_lo
            rem_mask = (~keep) & (
                np.abs(db)
                > (1e-15 * np.maximum(1.0, np.maximum(np.abs(b_lo), np.abs(b_hi))))
            )
            if np.any(rem_mask):
                rem_idx = np.flatnonzero(rem_mask)
                ek = (a_lo[rem_idx] - a_hi[rem_idx]) / db[rem_idx]
                in_dom = (ek > eta_min) & (ek < eta_max)
                if np.any(in_dom):
                    sub = rem_idx[in_dom]
                    ek_sub = ek[in_dom]
                    lk = np.maximum(
                        a_lo[sub] + b_lo[sub] * ek_sub,
                        a_hi[sub] + b_hi[sub] * ek_sub,
                    )
                    ub_at_k = ub_pwl[0][2] + ub_pwl[0][3] * ek_sub
                    for _, _, cm, dm in ub_pwl[1:]:
                        np.minimum(ub_at_k, cm + dm * ek_sub, out=ub_at_k)
                    keep[sub] = lk <= (ub_at_k + prune_tol)
            return np.flatnonzero(keep)
        a0_c = a_lo[cand_idx]
        b0_c = b_lo[cand_idx]
        a1_c = a_hi[cand_idx]
        b1_c = b_hi[cand_idx]
        keep = (j_lo[cand_idx] <= verts[0][1] + prune_tol) | (
            j_hi[cand_idx] <= verts[-1][1] + prune_tol
        )
        for yv, ub_v in verts[1:-1]:
            lv = np.maximum(a0_c + b0_c * yv, a1_c + b1_c * yv)
            keep |= lv <= (ub_v + prune_tol)
        db_c = b1_c - b0_c
        rem_mask = (~keep) & (
            np.abs(db_c)
            > (1e-15 * np.maximum(1.0, np.maximum(np.abs(b0_c), np.abs(b1_c))))
        )
        if np.any(rem_mask):
            rem_pos = np.flatnonzero(rem_mask)
            ek = (a0_c[rem_pos] - a1_c[rem_pos]) / db_c[rem_pos]
            in_dom = (ek > eta_min) & (ek < eta_max)
            if np.any(in_dom):
                pos_sub = rem_pos[in_dom]
                ek_sub = ek[in_dom]
                lk = np.maximum(
                    a0_c[pos_sub] + b0_c[pos_sub] * ek_sub,
                    a1_c[pos_sub] + b1_c[pos_sub] * ek_sub,
                )
                ub_at_k = ub_pwl[0][2] + ub_pwl[0][3] * ek_sub
                for _, _, cm, dm in ub_pwl[1:]:
                    np.minimum(ub_at_k, cm + dm * ek_sub, out=ub_at_k)
                keep[pos_sub] = lk <= (ub_at_k + prune_tol)
        return cand_idx[keep]

    surv_lo = _filter_lo_candidates(None, m_lo_ub)
    if surv_lo.size > 32:
        tight_u = [(float(c_u[i]), float(d_u[i])) for i in surv_lo.tolist()]
        m_lo_ub = _lower_envelope_lines(tight_u, eta_min, eta_max)
        surv_lo = _filter_lo_candidates(surv_lo, m_lo_ub)

    # Order survivors ascending by best endpoint so running m_pwl tightens immediately.
    lo_scores = np.minimum(j_lo[surv_lo], j_hi[surv_lo])
    lo_order = surv_lo[np.argsort(lo_scores, kind="mergesort")]
    m_lo_pwl: list[tuple[float, float, float, float]] = []
    for idx_val in lo_order.tolist():
        if m_lo_pwl:
            a0_i = float(a_lo[idx_val])
            b0_i = float(b_lo[idx_val])
            a1_i = float(a_hi[idx_val])
            b1_i = float(b_hi[idx_val])
            db_i = b1_i - b0_i
            if abs(db_i) > 1e-15 * max(1.0, abs(b0_i), abs(b1_i)):
                ek_i = (a0_i - a1_i) / db_i
                hk_i = eta_min < ek_i < eta_max
            else:
                ek_i = eta_min
                hk_i = False
            if _lower_bound_dominated_by_pwl(
                a0_i, b0_i, a1_i, b1_i, ek_i, hk_i, m_lo_pwl, prune_tol
            ):
                continue
        segs = _get_pwl(idx_val)
        m_lo_pwl = segs if not m_lo_pwl else _pwl_min(m_lo_pwl, segs)

    # --- 3. Exact extrema of Delta(eta) = M(eta) - m(eta) over all vertices ---
    env_min = min(delta_a, delta_amd)
    env_max = max(delta_a, delta_amd)
    eps64 = 64.0 * sys.float_info.epsilon
    ia = 0
    ib = 0
    na = len(m_hi_pwl)
    nb = len(m_lo_pwl)
    x = eta_min
    while ia < na and ib < nb:
        _, xa1, a_m, b_m = m_hi_pwl[ia]
        _, xb1, c_m, d_m = m_lo_pwl[ib]
        x_end = xa1 if xa1 <= xb1 else xb1
        if x_end > x:
            for xv in (x, x_end):
                if eta_min < xv < eta_max:
                    v_hi = a_m + b_m * xv
                    v_lo = c_m + d_m * xv
                    diff = v_hi - v_lo
                    if diff <= eps64 * max(abs(v_hi), abs(v_lo)):
                        diff = 0.0
                    if diff < env_min:
                        env_min = diff
                    if diff > env_max:
                        env_max = diff
            x = x_end
        if xa1 <= x_end:
            ia += 1
        if xb1 <= x_end:
            ib += 1
    return (float(env_min), float(env_max))


def _evaluate_certify_batch(
    graph: TaskGraph,
    matrix: np.ndarray,
    state: ContinuumState,
    override_b: Mapping[str, float],
    params: ModelParams,
    *,
    fused_dispatch: bool = False,
    amdahl_eta: float = DEFAULT_AMDAHL_ETA,
    amdahl_mu_ref: float = DEFAULT_AMDAHL_MU_REF,
    eligible_indices: np.ndarray | None = None,
    normalize_imbalance_over_eligible: bool = True,
    imbalance_scale: str = "normalized",
    compute_amdahl_envelope: bool = False,
) -> tuple[Any, ...]:
    """Vectorized twin evaluation of Form A, Amdahl partial-scaling, Form B, and loads.

    When ``fused_dispatch`` is ``True`` (single-container fused family), container
    startup ``dispatch`` and host queue wait are charged **once** per fused
    container rather than per vertex along the critical path.

    Returns ``(makespan_a, makespan_amd, makespan_b, processing_total,
    network_total, imbalance_arr, overload_arr)``, or an 8-tuple appending
    ``(envelope_min_ms, envelope_max_ms)`` when ``compute_amdahl_envelope`` is
    ``True``.
    """
    scale_mode = _validate_imbalance_scale(imbalance_scale)
    n_rows = int(matrix.shape[0])
    host_ids = state._host_ids
    n_hosts = len(host_ids)
    tasks = graph._task_names
    task_to_col = {task: col for col, task in enumerate(tasks)}
    compute_raw = graph._compute_ms_raw
    incoming_edges = graph._incoming_edges
    sib_weighted = graph._concurrent_siblings_weighted
    link_by_pair = state._link_by_pair

    mu = np.fromiter(
        (float(n.service_rate) for n in state.nodes),
        dtype=np.float64,
        count=n_hosts,
    )
    q = np.fromiter(
        (float(n.queue_backlog_ms) for n in state.nodes),
        dtype=np.float64,
        count=n_hosts,
    )
    single_worker = bool(fused_dispatch and params.fused_single_worker)
    p_eff = np.fromiter(
        (
            effective_parallelism(n, fused_single_worker=single_worker)
            for n in state.nodes
        ),
        dtype=np.float64,
        count=n_hosts,
    )
    cap = np.fromiter(
        (float(n.capacity_ms) for n in state.nodes),
        dtype=np.float64,
        count=n_hosts,
    )
    q_b = np.fromiter(
        (float(override_b[h]) for h in host_ids),
        dtype=np.float64,
        count=n_hosts,
    )
    eta = float(amdahl_eta)
    mu_ref = float(amdahl_mu_ref)
    scale_amd = (1.0 - eta) / mu_ref + eta / mu
    exact_mult_amd = eta == 1.0
    eta_min = min(eta, 1.0)
    eta_max = max(eta, 1.0)
    track_envelope = bool(compute_amdahl_envelope) and (eta_min < eta_max) and (n_rows > 1)
    if track_envelope:
        s0 = np.full(n_hosts, 1.0 / mu_ref, dtype=np.float64)
        s1 = (1.0 / mu) - (1.0 / mu_ref)
    else:
        s0 = np.empty(0, dtype=np.float64)
        s1 = np.empty(0, dtype=np.float64)

    dispatch = float(params.dispatch_ms)
    cno_factor = 1.0 + float(params.cno_overhead)
    contention_enabled = params.contention_enabled
    fused_off_cp_ms = (
        max(0, len(tasks) - graph._topological_depth)
        * float(params.fused_off_cp_stage_ms)
        if fused_dispatch and params.fused_off_cp_stage_ms > 0.0
        else 0.0
    )
    # In legacy FORM_ADDITIVE, override_b[h] = q[h] + overhead_scale * (r_h - 1).
    # Extract the per-task host dispatch increment while draining real host queue
    # q[h] once at t = 0 in dist mode.
    disp_b_extra = q_b - q

    # Precompute transfer matrix per unique payload bytes value (typically 1-4).
    transfer_cache: dict[float, np.ndarray] = {}

    def _edge_table(payload: float) -> np.ndarray:
        tbl = transfer_cache.get(payload)
        if tbl is not None:
            return tbl
        tbl = np.zeros((n_hosts, n_hosts), dtype=np.float64)
        for i in range(n_hosts):
            src_h = host_ids[i]
            for j in range(n_hosts):
                if i == j:
                    continue
                link = link_by_pair.get((src_h, host_ids[j]))
                if link is None:
                    tbl[i, j] = -1.0
                else:
                    bw = float(link.bandwidth_bytes_per_ms)
                    if payload > 0.0 and bw <= 0.0:
                        tbl[i, j] = -2.0
                    else:
                        ser = (
                            0.0
                            if payload == 0.0
                            else payload / (bw * (1.0 - float(link.dos_degradation)))
                        )
                        tbl[i, j] = cno_factor * (float(link.latency_ms) + ser)
        transfer_cache[payload] = tbl
        return tbl

    finish_a: dict[str, np.ndarray] = {}
    finish_amd: dict[str, np.ndarray] = {}
    finish_b: dict[str, np.ndarray] = {}
    fa_a: dict[str, np.ndarray] = {}
    fb_a: dict[str, np.ndarray] = {}
    fa_amd: dict[str, np.ndarray] = {}
    fb_amd: dict[str, np.ndarray] = {}
    network_total = np.zeros(n_rows, dtype=np.float64)

    if fused_dispatch and single_worker:
        h0 = matrix[:, 0]
        total_w = float(sum(compute_raw.values()))
        entry_a = dispatch + fused_off_cp_ms + q[h0] / mu[h0]
        entry_amd = (
            entry_a
            if exact_mult_amd
            else (dispatch + fused_off_cp_ms + q[h0] * scale_amd[h0])
        )
        entry_b = dispatch + fused_off_cp_ms + q_b[h0]
        makespan_a = entry_a + total_w / mu[h0]
        makespan_amd = (
            makespan_a
            if exact_mult_amd
            else (entry_amd + total_w * scale_amd[h0])
        )
        makespan_b = entry_b + total_w
        if track_envelope:
            w_tot = q[h0] + total_w
            ms_a_alpha = dispatch + fused_off_cp_ms + w_tot * s0[h0]
            ms_a_beta = w_tot * s1[h0]
            ms_amd_alpha = ms_a_alpha
            ms_amd_beta = ms_a_beta
    else:
        for task in graph._topological_order:
            col_v = task_to_col[task]
            h_v = matrix[:, col_v]
            w_v = compute_raw[task]
            mu_v = mu[h_v]
            scale_v = scale_amd[h_v]
            w_eff_compute: np.ndarray | None = None
            if contention_enabled:
                weighted = sib_weighted[task]
                if weighted:
                    sib = np.zeros(n_rows, dtype=np.float64)
                    for other, w_u in weighted:
                        sib += np.where(
                            matrix[:, task_to_col[other]] == h_v, w_u, 0.0
                        )
                    w_eff_compute = np.maximum(w_v, (w_v + sib) / p_eff[h_v])
            w_work = w_eff_compute if w_eff_compute is not None else w_v
            if fused_dispatch:
                t_comp_a = w_work / mu_v
                t_comp_amd = t_comp_a if exact_mult_amd else (w_work * scale_v)
                t_comp_b = (
                    w_eff_compute.copy()
                    if w_eff_compute is not None
                    else np.full(n_rows, w_v, dtype=np.float64)
                )
            else:
                t_comp_a = dispatch + w_work / mu_v
                t_comp_amd = (
                    t_comp_a
                    if exact_mult_amd
                    else (dispatch + w_work * scale_v)
                )
                t_comp_b = dispatch + disp_b_extra[h_v] + w_work

            if track_envelope:
                alpha_v = (
                    w_work * s0[h_v]
                    if fused_dispatch
                    else (dispatch + w_work * s0[h_v])
                )
                beta_v = w_work * s1[h_v]

            edges = incoming_edges[task]
            if not edges:
                if fused_dispatch:
                    finish_a[task] = t_comp_a
                    finish_amd[task] = t_comp_amd
                    finish_b[task] = t_comp_b
                    if track_envelope:
                        fa_a[task] = alpha_v
                        fb_a[task] = beta_v
                        fa_amd[task] = alpha_v
                        fb_amd[task] = beta_v
                else:
                    q_wait_a = q[h_v] / mu_v
                    q_wait_amd = q_wait_a if exact_mult_amd else (q[h_v] * scale_v)
                    finish_a[task] = q_wait_a + t_comp_a
                    finish_amd[task] = q_wait_amd + t_comp_amd
                    finish_b[task] = q[h_v] + t_comp_b
                    if track_envelope:
                        qa = q[h_v] * s0[h_v]
                        qb = q[h_v] * s1[h_v]
                        fa_a[task] = qa + alpha_v
                        fb_a[task] = qb + beta_v
                        fa_amd[task] = qa + alpha_v
                        fb_amd[task] = qb + beta_v
            else:
                if fused_dispatch:
                    start_a = np.zeros(n_rows, dtype=np.float64)
                    start_amd = np.zeros(n_rows, dtype=np.float64)
                    start_b = np.zeros(n_rows, dtype=np.float64)
                    sa_a: np.ndarray | None = None
                    sb_a: np.ndarray | None = None
                    sa_amd: np.ndarray | None = None
                    sb_amd: np.ndarray | None = None
                else:
                    start_a = (q[h_v] / mu_v).copy()
                    start_amd = (
                        start_a.copy()
                        if exact_mult_amd
                        else (q[h_v] * scale_v).copy()
                    )
                    start_b = q[h_v].copy()
                    if track_envelope:
                        sa_a = (q[h_v] * s0[h_v]).copy()
                        sb_a = (q[h_v] * s1[h_v]).copy()
                        sa_amd = sa_a.copy()
                        sb_amd = sb_a.copy()
                    else:
                        sa_a = sb_a = sa_amd = sb_amd = None
                for edge_idx, (parent, payload) in enumerate(edges):
                    h_u = matrix[:, task_to_col[parent]]
                    tbl = _edge_table(payload)
                    t_edge = tbl[h_u, h_v]
                    if np.any(t_edge < 0.0):
                        bad_idx = int(np.flatnonzero(t_edge < 0.0)[0])
                        src_h = host_ids[int(h_u[bad_idx])]
                        dst_h = host_ids[int(h_v[bad_idx])]
                        if t_edge[bad_idx] == -1.0:
                            raise MissingLinkError(
                                f"no directed link {src_h!r}->{dst_h!r} in the "
                                "continuum state; add the LinkState instead of "
                                "assuming zero transfer time"
                            )
                        raise DegenerateBandwidthError(
                            f"link {src_h!r}->{dst_h!r} has "
                            f"bandwidth_bytes_per_ms = 0.0 but carries {payload} "
                            "bytes; model a dead link by removing it from the state"
                        )
                    network_total += t_edge
                    cand_a = finish_a[parent] + t_edge
                    cand_amd = finish_amd[parent] + t_edge
                    if track_envelope:
                        if fused_dispatch and edge_idx == 0:
                            start_a = cand_a
                            start_amd = cand_amd
                            sa_a = fa_a[parent] + t_edge
                            sb_a = fb_a[parent]
                            sa_amd = fa_amd[parent] + t_edge
                            sb_amd = fb_amd[parent]
                        else:
                            better_a = cand_a > start_a
                            start_a = np.where(better_a, cand_a, start_a)
                            sa_a = np.where(
                                better_a, fa_a[parent] + t_edge, sa_a
                            )
                            sb_a = np.where(better_a, fb_a[parent], sb_a)
                            better_amd = cand_amd > start_amd
                            start_amd = np.where(
                                better_amd, cand_amd, start_amd
                            )
                            sa_amd = np.where(
                                better_amd, fa_amd[parent] + t_edge, sa_amd
                            )
                            sb_amd = np.where(
                                better_amd, fb_amd[parent], sb_amd
                            )
                    else:
                        np.maximum(start_a, cand_a, out=start_a)
                        np.maximum(start_amd, cand_amd, out=start_amd)
                    np.maximum(start_b, finish_b[parent] + t_edge, out=start_b)
                finish_a[task] = start_a + t_comp_a
                finish_amd[task] = start_amd + t_comp_amd
                finish_b[task] = start_b + t_comp_b
                if track_envelope:
                    assert sa_a is not None and sb_a is not None
                    assert sa_amd is not None and sb_amd is not None
                    fa_a[task] = sa_a + alpha_v
                    fb_a[task] = sb_a + beta_v
                    fa_amd[task] = sa_amd + alpha_v
                    fb_amd[task] = sb_amd + beta_v

        ordered_tasks = list(finish_a.keys())
        sink_tasks = [t for t in ordered_tasks if not graph._children[t]] or ordered_tasks
        first_task = sink_tasks[0]
        makespan_a = finish_a[first_task].copy()
        makespan_amd = finish_amd[first_task].copy()
        makespan_b = finish_b[first_task].copy()
        if track_envelope:
            ms_a_alpha = fa_a[first_task]
            ms_a_beta = fb_a[first_task]
            ms_amd_alpha = fa_amd[first_task]
            ms_amd_beta = fb_amd[first_task]
        for task_key in sink_tasks[1:]:
            arr_a = finish_a[task_key]
            arr_amd = finish_amd[task_key]
            arr_b = finish_b[task_key]
            if track_envelope:
                better_a = arr_a > makespan_a
                np.maximum(makespan_a, arr_a, out=makespan_a)
                ms_a_alpha = np.where(better_a, fa_a[task_key], ms_a_alpha)
                ms_a_beta = np.where(better_a, fb_a[task_key], ms_a_beta)
                better_amd = arr_amd > makespan_amd
                np.maximum(makespan_amd, arr_amd, out=makespan_amd)
                ms_amd_alpha = np.where(better_amd, fa_amd[task_key], ms_amd_alpha)
                ms_amd_beta = np.where(better_amd, fb_amd[task_key], ms_amd_beta)
            else:
                np.maximum(makespan_a, arr_a, out=makespan_a)
                np.maximum(makespan_amd, arr_amd, out=makespan_amd)
            np.maximum(makespan_b, arr_b, out=makespan_b)

        if fused_dispatch:
            h0 = matrix[:, 0]
            entry_a = dispatch + fused_off_cp_ms + q[h0] / mu[h0]
            entry_amd = (
                entry_a
                if exact_mult_amd
                else (dispatch + fused_off_cp_ms + q[h0] * scale_amd[h0])
            )
            entry_b = dispatch + fused_off_cp_ms + q_b[h0]
            makespan_a = makespan_a + entry_a
            makespan_amd = makespan_amd + entry_amd
            makespan_b = makespan_b + entry_b
            if track_envelope:
                entry_alpha = dispatch + fused_off_cp_ms + q[h0] * s0[h0]
                entry_beta = q[h0] * s1[h0]
                ms_a_alpha = ms_a_alpha + entry_alpha
                ms_a_beta = ms_a_beta + entry_beta
                ms_amd_alpha = ms_amd_alpha + entry_alpha
                ms_amd_beta = ms_amd_beta + entry_beta

    amdahl_envelope_bounds: tuple[float, float] | None = None
    if compute_amdahl_envelope:
        delta_a_val = (
            float(np.max(makespan_a) - np.min(makespan_a)) if n_rows > 0 else 0.0
        )
        delta_amd_val = (
            float(np.max(makespan_amd) - np.min(makespan_amd))
            if n_rows > 0
            else 0.0
        )
        if not track_envelope:
            amdahl_envelope_bounds = (
                min(delta_a_val, delta_amd_val),
                max(delta_a_val, delta_amd_val),
            )
        else:
            if eta <= 1.0:
                j_lo, a_lo, b_lo = makespan_amd, ms_amd_alpha, ms_amd_beta
                j_hi, a_hi, b_hi = makespan_a, ms_a_alpha, ms_a_beta
            else:
                j_lo, a_lo, b_lo = makespan_a, ms_a_alpha, ms_a_beta
                j_hi, a_hi, b_hi = makespan_amd, ms_amd_alpha, ms_amd_beta
            amdahl_envelope_bounds = _amdahl_range_envelope(
                graph,
                matrix,
                eta_min=eta_min,
                eta_max=eta_max,
                s0=s0,
                s1=s1,
                q=q,
                p_eff=p_eff,
                dispatch=dispatch,
                contention_enabled=contention_enabled,
                fused_dispatch=fused_dispatch,
                fused_single_worker=single_worker,
                fused_off_cp_ms=fused_off_cp_ms,
                transfer_cache=transfer_cache,
                j_lo=j_lo,
                a_lo=a_lo,
                b_lo=b_lo,
                j_hi=j_hi,
                a_hi=a_hi,
                b_hi=b_hi,
                delta_a=delta_a_val,
                delta_amd=delta_amd_val,
            )

    demand = np.zeros((n_rows, n_hosts), dtype=np.float64)
    used_mask = np.zeros((n_rows, n_hosts), dtype=bool)
    row_arange = np.arange(n_rows)
    for col_v, task in enumerate(tasks):
        cols_h = matrix[:, col_v]
        demand[row_arange, cols_h] += compute_raw[task]
        used_mask[row_arange, cols_h] = True
    # Conserved physical service time p (Eq. 4): individual task work w_u plus
    # single-drain initial host backlog on distinct used hosts.
    if fused_dispatch:
        h0 = matrix[:, 0]
        total_w = float(sum(compute_raw.values()))
        processing_total = dispatch + (q[h0] + total_w) / mu[h0]
    else:
        queue_used_total = (used_mask * (q / mu)[None, :]).sum(axis=1)
        work_total = (demand / mu[None, :]).sum(axis=1)
        processing_total = (len(tasks) * dispatch) + queue_used_total + work_total
    loads = (q[None, :] + demand) / mu[None, :]
    if normalize_imbalance_over_eligible and eligible_indices is not None:
        loads_for_imb = loads[:, eligible_indices]
    else:
        loads_for_imb = loads
    n_imb = loads_for_imb.shape[1]
    if n_imb == 0:
        raise CertificationError("cannot normalise an empty load vector")
    mean_l = loads_for_imb.mean(axis=1)
    if np.any(mean_l < 0.0):
        bad_mean = float(mean_l[int(np.flatnonzero(mean_l < 0.0)[0])])
        raise CertificationError(
            "load imbalance is undefined: mean projected load is "
            f"{bad_mean!r} and delta_0 is {LOAD_IMBALANCE_OFFSET!r}"
        )
    denom = mean_l + LOAD_IMBALANCE_OFFSET
    if np.any(denom < 0.0):
        bad_mean = float(mean_l[int(np.flatnonzero(denom < 0.0)[0])])
        raise CertificationError(
            "load imbalance is undefined: mean projected load is "
            f"{bad_mean!r} and delta_0 is {LOAD_IMBALANCE_OFFSET!r}"
        )
    if n_imb <= 1:
        imbalance_arr = np.zeros(n_rows, dtype=np.float64)
    else:
        diff = loads_for_imb - mean_l[:, None]
        std_l = np.sqrt((diff * diff).mean(axis=1))
        zero_denom = denom == 0.0
        safe_denom = np.where(zero_denom, 1.0, denom)
        imbalance_arr = np.where(zero_denom, 0.0, std_l / safe_denom)
        if scale_mode == "normalized":
            imbalance_arr = np.clip(
                imbalance_arr / math.sqrt(n_imb - 1),
                0.0,
                1.0,
            )
    finite_cap = np.isfinite(cap) & (cap > 0.0)
    safe_cap = np.where(finite_cap, cap, 1.0)
    norm_loads = np.where(finite_cap[None, :], loads / safe_cap[None, :], loads)
    if eligible_indices is not None and eligible_indices.size > 0:
        norm_loads_ov = norm_loads[:, eligible_indices]
    else:
        norm_loads_ov = norm_loads
    overload_arr = (norm_loads_ov > 1.0).mean(axis=1)
    if compute_amdahl_envelope:
        return (
            makespan_a,
            makespan_amd,
            makespan_b,
            processing_total,
            network_total,
            imbalance_arr,
            overload_arr,
            amdahl_envelope_bounds,
        )
    return (
        makespan_a,
        makespan_amd,
        makespan_b,
        processing_total,
        network_total,
        imbalance_arr,
        overload_arr,
    )


def _delta_interval(
    *,
    form_a_values: Sequence[float],
    form_b_values: Sequence[float],
    form_amd_values: Sequence[float] | None = None,
    rate_min: float,
    rate_max: float,
    overhead_scale_ms: float,
    delta_override_ms: float | Sequence[float] | None,
    delta_basis: str | None,
    rate_scale_hosts: Sequence[str] = (),
    alternative_form: str = "amdahl",
    amdahl_eta: float = DEFAULT_AMDAHL_ETA,
    amdahl_mu_ref: float = DEFAULT_AMDAHL_MU_REF,
    fused_single_startup: bool = False,
    amdahl_envelope_bounds_ms: tuple[float, float] | None = None,
) -> DeltaInterval:
    """Assemble the interval from the bracketed forms, an override, or one pinned form.

    Raises:
        CertificationError: no placements, or a malformed override/basis.
    """
    if not len(form_a_values) or not len(form_b_values):
        raise CertificationError(
            "the placement range needs at least one placement"
        )
    if len(form_a_values) != len(form_b_values):
        raise CertificationError(
            "the two model forms were evaluated over different placement "
            "counts: "
            f"{len(form_a_values)} vs {len(form_b_values)}"
        )
    if form_amd_values is not None and len(form_amd_values) != len(form_a_values):
        raise CertificationError(
            "the Amdahl model form was evaluated over a different placement "
            f"count: {len(form_amd_values)} vs {len(form_a_values)}"
        )
    if isinstance(form_a_values, np.ndarray):
        delta_a = float(np.max(form_a_values) - np.min(form_a_values))
    else:
        delta_a = float(max(form_a_values) - min(form_a_values))
    if isinstance(form_b_values, np.ndarray):
        delta_b = float(np.max(form_b_values) - np.min(form_b_values))
    else:
        delta_b = float(max(form_b_values) - min(form_b_values))
    if form_amd_values is None:
        delta_amd = delta_a
    elif isinstance(form_amd_values, np.ndarray):
        delta_amd = float(np.max(form_amd_values) - np.min(form_amd_values))
    else:
        delta_amd = float(max(form_amd_values) - min(form_amd_values))
    # The only quantity placement-only data identifies: the absolute per-task
    # host spread under form B, ``delta_disp * (r_max - r_min)`` with
    # ``r_j = max_k mu_k / mu_j``. It is the form-B range divided by the number
    # of tasks on the path, which is why it can be checked against the trace's
    # measured 0.0733 ms/task directly.
    per_task_spread = float(overhead_scale_ms) * (rate_max / rate_min - 1.0)
    if delta_basis is not None and delta_basis not in _DELTA_BASES:
        raise CertificationError(
            f"delta_basis must be one of {_DELTA_BASES} or None, got "
            f"{delta_basis!r}"
        )
    if alternative_form not in ALTERNATIVE_FORMS:
        raise CertificationError(
            f"alternative_form must be one of {list(ALTERNATIVE_FORMS)}, got "
            f"{alternative_form!r}"
        )
    common_kwargs = dict(
        multiplicative_rate_ms=delta_a,
        additive_overhead_ms=delta_b,
        amdahl_partial_ms=delta_amd,
        amdahl_eta=float(amdahl_eta),
        amdahl_mu_ref=float(amdahl_mu_ref),
        alternative_form=alternative_form,
        fused_single_startup=bool(fused_single_startup),
        rate_min=rate_min,
        rate_max=rate_max,
        overhead_scale_ms=float(overhead_scale_ms),
        per_task_host_spread_ms=per_task_spread,
        rate_scale_hosts=tuple(rate_scale_hosts),
    )
    pinned: str | None = None
    if delta_override_ms is not None:
        if delta_basis not in (None, "measured"):
            raise CertificationError(
                "delta_override_ms supplies a measured range, so delta_basis "
                f"must be 'measured' or None; got {delta_basis!r}"
            )
        lower, upper = _observed_bounds(delta_override_ms)
        return DeltaInterval(
            lower_ms=lower,
            upper_ms=upper,
            basis="measured",
            lower_basis="measured",
            upper_basis="measured",
            pinned_form=None,
            **common_kwargs,
        )
    if delta_basis == FORM_MULTIPLICATIVE:
        pinned = FORM_MULTIPLICATIVE
        point = delta_a
    elif delta_basis == FORM_AMDAHL:
        pinned = FORM_AMDAHL
        point = delta_amd
    elif delta_basis == FORM_ADDITIVE:
        pinned = FORM_ADDITIVE
        point = delta_b
    elif delta_basis in ("bounded", "measured"):
        raise CertificationError(
            f"delta_basis={delta_basis!r} needs delta_override_ms; to pin one "
            f"model form pass {FORM_MULTIPLICATIVE!r}, {FORM_AMDAHL!r}, or "
            f"{FORM_ADDITIVE!r}"
        )
    if pinned is not None:
        return DeltaInterval(
            lower_ms=point,
            upper_ms=point,
            basis=pinned,
            lower_basis=pinned,
            upper_basis=pinned,
            pinned_form=pinned,
            **common_kwargs,
        )
    if alternative_form == "amdahl":
        alt_delta, alt_basis = delta_amd, FORM_AMDAHL
    else:
        alt_delta, alt_basis = delta_b, FORM_ADDITIVE
    if delta_a <= alt_delta:
        lower, upper = delta_a, alt_delta
        lower_basis, upper_basis = FORM_MULTIPLICATIVE, alt_basis
    else:
        lower, upper = alt_delta, delta_a
        lower_basis, upper_basis = alt_basis, FORM_MULTIPLICATIVE
    if alternative_form == "amdahl" and amdahl_envelope_bounds_ms is not None:
        env_lo, env_hi = _observed_bounds(amdahl_envelope_bounds_ms)
        eps_cmp = 1e-12 * max(1.0, upper, env_hi)
        if env_lo < lower - eps_cmp or (env_lo == 0.0 and lower > 0.0):
            lower = env_lo
            lower_basis = "model_amdahl_envelope"
        if env_hi > upper + eps_cmp:
            upper = env_hi
            upper_basis = "model_amdahl_envelope"
    return DeltaInterval(
        lower_ms=lower,
        upper_ms=upper,
        basis="bounded",
        lower_basis=lower_basis,
        upper_basis=upper_basis,
        **common_kwargs,
    )


def _observed_bounds(value: float | Sequence[float]) -> tuple[float, float]:
    """Validate a measured ``Delta``: one number, or an interval ``[lo, hi]``."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        bounds = (float(value), float(value))
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if len(value) != 2:
            raise CertificationError(
                "delta_override_ms as a sequence must be (lower, upper), got "
                f"{len(value)} entries"
            )
        bounds = (float(value[0]), float(value[1]))
    else:
        raise CertificationError(
            "delta_override_ms must be a number or a (lower, upper) pair, got "
            f"{type(value).__name__}"
        )
    lower, upper = bounds
    for label, bound in (("lower", lower), ("upper", upper)):
        if not math.isfinite(bound) or bound < 0.0:
            raise CertificationError(
                f"delta_override_ms {label} bound must be finite and "
                f"non-negative, got {bound!r}"
            )
    if lower > upper:
        raise CertificationError(
            f"delta_override_ms lower bound {lower!r} exceeds upper bound "
            f"{upper!r}"
        )
    return lower, upper


# ---------------------------------------------------------------------------
# shield feasibility: the strict rules the certificate scores
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ShieldReport:
    """``Y_shield`` and the load evidence behind it.

    Three readings of the blueprint's Step 2 are computed, because the blueprint
    conflates them. Exactly one decides ``CertificateReport.shield_yield``: the
    one named by ``certify(..., shield_yield_rule=...)``, default
    ``"normalised"``. None of the three is "the" yield by right:

    ``yield_fraction`` uses the **capacity rule**:

        N_strict(k) = {j in N_sec : L_j(k) <= epsilon_load}

        L_j(k) = (q_j + sum of demand already placed on j + demand of task k) / mu_j

    which is the shield's contract -- "projected actor load normalised by
    calibrated service rate and queue backlog" bounded by ``epsilon_load`` -- and
    is a rule that can be *met*: with ``epsilon_load = 0.35`` a host may carry
    up to 35% of its capacity, so an idle continuum has a non-empty strict set at
    every step.

    The load ``L_j`` is a utilisation fraction when every verified host declares
    a finite ``NodeState.capacity_ms`` (``L_j = (q_j + placed demand) /
    (mu_j * capacity_ms_j)``, so a ratio threshold of 0.35 means "at most 35% of
    this actor's service budget"), and the blueprint's bare
    ``(q_j + placed demand) / mu_j`` when none does -- a service time, so the same
    ratio threshold is then a capacity fraction only if the demands themselves
    are capacity fractions. ``load_normalisation`` records which one was used in
    every certificate, because the two do not mean the same thing.

    ``imbalance_yield_fraction`` (secondary) uses the blueprint's other formula,
    the normalised imbalance ``C_load = std(L) / (mean(L) + delta_0)`` of the
    projected load vector. It is reported, never decided on, because it is
    *structurally* unsatisfiable at the first placement: with one task placed on
    one of ``N`` idle actors, ``C_load = sqrt(N-1)`` (1.41 for three actors, 1.73
    for four, 2.24 for six), and ``ControlSpec.epsilon_load`` is a ratio in
    ``[0, 1]``. So the
    strict set is necessarily empty for every ``k`` with ``C_load_min(k) >
    epsilon_load``, which reproduces the naive "bound on 1.5%-9.4% of
    steps" failure. That is a property of the criterion, not of the policy or the
    workload, and reporting both makes the difference checkable.

    Neither reading applies the 50th-percentile quantile fallback: the fallback
    belongs to TwinShield, and folding it in would make ``Y_shield`` equal
    1.0 by construction.

    ``load_min_per_step[k]`` is the smallest ``L_j`` any verified actor offered at
    step ``k`` *given the trajectory*, in the units ``load_normalisation`` names;
    it is the number a repairer needs in order to see how far the bound was from
    being met.

    ``c_load_min_per_step[k]`` is the imbalance rule's statistic at step ``k``:
    the **minimum over the candidate set**, which is what
    ``N_strict(k) = {j in N_sec : C_load(k, j) <= epsilon_load}`` non-empty means
    (taking the value at the capacity-argmin actor alone could report 0 yield
    while another candidate satisfies the bound). The capacity-argmin
    actor -- the walk's own placement choice -- is kept separately in
    ``c_load_argmin_per_step`` so the report still carries the trajectory's host.
    """

    yield_fraction: float
    steps: int
    strict_misses: tuple[int, ...]
    imbalance_yield_fraction: float
    imbalance_strict_misses: tuple[int, ...]
    c_load_min_per_step: tuple[float, ...]
    load_min_per_step: tuple[float, ...]
    c_load_percentiles: Mapping[str, float]
    load_percentiles: Mapping[str, float]
    security_percentiles: Mapping[str, float]
    epsilon_load: float
    epsilon_sec: float
    verified_hosts: tuple[str, ...]
    trajectory: tuple[tuple[str, str], ...]
    load_normalisation: str
    #: The capacity-argmin host at each step, i.e. the walk's own placement
    #: choice, so the imbalance minimum and the chosen host are both recoverable.
    c_load_argmin_per_step: tuple[str, ...] = ()

    @property
    def strict_steps(self) -> int:
        return self.steps - len(self.strict_misses)

    def to_dict(self) -> dict[str, Any]:
        return {
            "yield_fraction": self.yield_fraction,
            "steps": self.steps,
            "strict_steps": self.strict_steps,
            "strict_misses": list(self.strict_misses),
            "imbalance_yield_fraction": self.imbalance_yield_fraction,
            "imbalance_strict_misses": list(self.imbalance_strict_misses),
            "c_load_min_per_step": list(self.c_load_min_per_step),
            "c_load_argmin_per_step": list(self.c_load_argmin_per_step),
            "load_min_per_step": list(self.load_min_per_step),
            "c_load_percentiles": dict(self.c_load_percentiles),
            "load_percentiles": dict(self.load_percentiles),
            "security_percentiles": dict(self.security_percentiles),
            "epsilon_load": self.epsilon_load,
            "epsilon_sec": self.epsilon_sec,
            "verified_hosts": list(self.verified_hosts),
            "trajectory": [f"{task}->{host}" for task, host in self.trajectory],
            "load_normalisation": self.load_normalisation,
            "fallback_applied": False,
            "rule": (
                "capacity rule (decides only when shield_yield_rule='capacity'): "
                "N_strict(k) = {j in N_sec : L_j(k) <= epsilon_load}, L_j(k) = "
                "(q_j + placed demand on j + demand of task k) / mu_j, evaluated "
                "for every candidate actor; Y_shield = |{k : N_strict(k) "
                "non-empty}| / T"
            ),
            "imbalance_rule": (
                "imbalance rule (decides only when shield_yield_rule="
                "'imbalance'): N_strict(k) = {j in N_sec : min_j C_load(k, j) "
                "<= epsilon_load}, C_load(k, j) = std(L) / (mean(L) + delta_0) "
                "over the load vector that results from placing task k on j; "
                "unsatisfiable at k = 1 for every N >= 3 because "
                "C_load = sqrt(N-1) > 1 >= epsilon_load"
            ),
            "c_load_definition": (
                "the blueprint writes C_load = std(L)/(mean(L)+delta_0) as a "
                "scalar and then indexes it by actor; this module evaluates it "
                "per candidate actor, on the load vector that would result from "
                "that candidate, which is the only reading under which the "
                "strict-set definition type-checks. c_load_min_per_step is the "
                "minimum over the candidate set at each step (the strict set is "
                "non-empty exactly when that minimum is within epsilon_load); "
                "c_load_argmin_per_step records the capacity-argmin host the walk "
                "chose, for the trajectory"
            ),
            "delta_0": LOAD_IMBALANCE_OFFSET,
        }


def _percentiles(values: Sequence[float]) -> dict[str, float]:
    """``p50``/``p90`` of ``values`` by linear interpolation (numpy default)."""
    if not values:
        return {"p50": 0.0, "p90": 0.0}
    array = np.asarray(values, dtype=float)
    p50, p90 = np.percentile(array, [50.0, 90.0])
    return {"p50": float(p50), "p90": float(p90)}


#: Which quantity the strict capacity bound ``L_j <= epsilon_load`` is tested on.
#:
#: ``capacity_fraction`` is used when **every** verified host declares a finite
#: ``NodeState.capacity_ms``: the load is
#: ``(q_j + placed demand on j) / (mu_j * capacity_ms_j)``, a wall-clock
#: utilisation in ``[0, 1]``, so ``epsilon_load`` (a ratio by contract) means
#: "this actor may be projected above *epsilon_load* of its service budget".
#:
#: ``service_ms_per_unit_rate`` is the blueprint's own definition,
#: ``(q_j + placed demand on j) / mu_j``, used when no capacity is declared. It
#: is a *service time*, not a fraction, so a ratio threshold is only a capacity
#: fraction when the demands themselves are capacity fractions -- a unit mismatch
#: in the blueprint that this field makes visible in every artefact.
LOAD_NORMALISATION_CAPACITY = "capacity_fraction"
LOAD_NORMALISATION_RATE = "service_ms_per_unit_rate"


def _capacity_loads(
    snapshot: TwinSnapshot, feasibility: Feasibility
) -> str:
    """Per-host projected load for the strict capacity rule, plus its normaliser.

    Returns the normaliser to use. Raising rather than mixing normalisers keeps
    the threshold's meaning identical on every host in one certificate.

    Raises:
        CertificationError: some but not all verified hosts declare a capacity.
    """
    with_capacity = [
        host
        for host in feasibility.verified_hosts
        if math.isfinite(float(snapshot.state.node(host).capacity_ms))
    ]
    if with_capacity and len(with_capacity) != len(feasibility.verified_hosts):
        missing = sorted(set(feasibility.verified_hosts) - set(with_capacity))
        raise CertificationError(
            "capacity_ms must be finite on every verified host or on none: "
            f"declared on {sorted(with_capacity)}, missing on {missing}; mixing "
            "the two normalisations would make one threshold mean two things"
        )
    return (
        LOAD_NORMALISATION_CAPACITY if with_capacity else LOAD_NORMALISATION_RATE
    )


def _host_load(
    node: NodeState, demand_ms: float, normalisation: str
) -> float:
    """``L_j`` in the units named by ``normalisation``.

    ``demand_ms`` is the *reference-core* demand placed on the host (its queue
    backlog plus every task assigned to it), so dividing by ``mu_j`` gives
    wall-clock service milliseconds; dividing again by ``capacity_ms`` gives the
    utilisation fraction.
    """
    wall_ms = (float(node.queue_backlog_ms) + float(demand_ms)) / float(
        node.service_rate
    )
    if normalisation == LOAD_NORMALISATION_CAPACITY:
        return wall_ms / float(node.capacity_ms)
    return wall_ms


#: Which statistic ``CertificateReport.shield_yield`` reports.
#:
#: ``"normalised"`` (default) delegates to the scheduler's ``TwinShield`` and
#: reports the fraction of placement steps at which the *strict* normalised
#: imbalance bound is met. It is the only one of the three that can bind on a
#: multi-actor continuum, for a reason worth stating in the paper:
#:
#: * ``"imbalance"`` bounds the raw coefficient of variation by ``epsilon_load``,
#:   and ``ControlSpec`` restricts ``epsilon_load`` to ``[0, 1]``. The CoV of a
#:   non-negative load vector peaks at ``sqrt(N - 1)`` when a single actor carries
#:   everything -- 2.236 on six actors -- so no permitted bound is ever met at the
#:   first placement step. Measured on W1: yield 0.00 at every epsilon.
#: * ``"capacity"`` bounds capacity-normalised utilisation, but the accounting
#:   window dwarfs a micro-task's demand, so utilisation never approaches the
#:   bound. Measured on W1: yield 1.00 at every epsilon, i.e. vacuous.
#:
#: Both remain available and are reported as diagnostics, because "the rule the
#: blueprint specifies cannot fire" is a result, not an implementation detail.
SHIELD_YIELD_RULES = ("normalised", "imbalance", "capacity")


def shield_feasibility_normalised(
    graph: TaskGraph,
    snapshot: TwinSnapshot,
    spec: ControlSpec,
    *,
    shield: object | None = None,
    task_classes: Mapping[str, str] | None = None,
) -> tuple[float, dict[str, object]]:
    """Strict-binding rate under the shield's own normalised rule.

    Delegates to :class:`fogbus6_core.scheduler.TwinShield` so the certificate and
    the runtime cannot drift apart on what "feasible" means. The walk is the
    shield's own greedy: each task goes to the admissible actor with the lowest
    resulting normalised imbalance, ties broken by host id, so the trajectory is
    deterministic.

    The returned ``detail`` mapping carries the walk's **own** per-step evidence
    -- ``strict_misses`` and ``statistic_min_per_step`` (the smallest normalised
    imbalance among the actors the shield admitted at that step) -- because a
    failed shield condition must be explained by the rule that decided it, not by
    the capacity rule's arrays.
    """
    from fogbus6_core.scheduler.twin_shield import TwinShield

    active = (
        shield
        if shield is not None
        else TwinShield(
            snapshot.state,
            spec,
            security=snapshot.security,
            # Without the class map a class-keyed tier mask is silently skipped by
            # the shield, so the yield would be computed against a constraint the
            # certificate believes it is enforcing. The certificate's own
            # ``feasible_hosts`` call fails closed for exactly this reason; the
            # yield walk has to read the mask the same way.
            task_classes=task_classes,
        )
    )
    demands = graph.compute_ms
    partial: dict[str, str] = {}
    steps = 0
    strict_hits = 0
    strict_misses: list[int] = []
    statistic_min: list[float] = []
    trajectory: list[tuple[str, str]] = []
    for task in graph.topological_order():
        decision = active.decide(task, partial, demands)
        steps += 1
        admitted = tuple(decision.admissible)
        if admitted:
            if decision.strict:
                strict_hits += 1
            else:
                strict_misses.append(steps)
            chosen = min(
                admitted,
                key=lambda host: (decision.imbalance_by_host.get(host, 0.0), host),
            )
            statistic_min.append(
                float(decision.imbalance_by_host.get(chosen, 0.0))
            )
            partial[task] = chosen
            trajectory.append((task, chosen))
        else:
            # No admissible actor at all: the strict set is empty by definition,
            # and there is no candidate minimum to record. Kept as a miss so the
            # rate and the evidence stay the same length.
            strict_misses.append(steps)
            statistic_min.append(math.inf)
    rate = (strict_hits / steps) if steps else 0.0
    return rate, {
        "rule": "normalised",
        "strict_binding_rate": rate,
        "steps": steps,
        "strict_hits": strict_hits,
        "strict_misses": tuple(strict_misses),
        "statistic_name": "shield normalised imbalance (its own admission rule)",
        "statistic_min_per_step": tuple(statistic_min),
        "trajectory": tuple(trajectory),
        "epsilon_load": float(spec.epsilon_load),
        "pruning_rate_by_construction": 1.0,
        "note": (
            "the shield prunes on every multi-candidate step by construction "
            "(quantile fallback), so the pruning rate is not evidence; the "
            "strict binding rate is what shows whether epsilon_load is achievable"
        ),
    }


def _yield_for_rule(
    rule: str,
    report: ShieldReport,
    graph: TaskGraph,
    snapshot: TwinSnapshot,
    spec: ControlSpec,
    task_classes: Mapping[str, str] | None = None,
) -> tuple[float, dict[str, object]]:
    """Select the deciding shield-yield statistic and return its own evidence.

    Returns ``(yield, evidence)``. The evidence is drawn from the **same** rule
    that produced the deciding yield: its miss list, its per-step minimum
    statistic and its name. A failure string assembled from the capacity rule's
    arrays while ``shield_yield`` came from the normalised rule would be
    self-contradictory.
    """
    if rule == "normalised":
        rate, detail = shield_feasibility_normalised(
            graph, snapshot, spec, task_classes=task_classes
        )
        return float(rate), dict(detail)
    if rule == "imbalance":
        return float(report.imbalance_yield_fraction), {
            "rule": "imbalance",
            "steps": report.steps,
            "strict_misses": tuple(report.imbalance_strict_misses),
            "statistic_name": (
                "normalised imbalance C_load = std(L)/(mean(L)+delta_0) of the "
                "projected load vector"
            ),
            "statistic_min_per_step": tuple(report.c_load_min_per_step),
            "epsilon_load": report.epsilon_load,
            "note": (
                "the imbalance rule's statistic is defined per candidate actor; "
                "statistic_min_per_step records the minimum over the candidate "
                "set, not the value at the capacity-argmin actor"
            ),
        }
    return float(report.yield_fraction), {
        "rule": "capacity",
        "steps": report.steps,
        "strict_misses": tuple(report.strict_misses),
        "statistic_name": (
            "capacity-normalised projected load L_j "
            f"({report.load_normalisation})"
        ),
        "statistic_min_per_step": tuple(report.load_min_per_step),
        "epsilon_load": report.epsilon_load,
        "load_normalisation": report.load_normalisation,
    }


def shield_feasibility(
    graph: TaskGraph,
    snapshot: TwinSnapshot,
    spec: ControlSpec,
    *,
    feasibility: Feasibility | None = None,
    task_classes: Mapping[str, str] | None = None,
) -> ShieldReport:
    """Walk the sequential placement and score the strict capacity/imbalance rules.

    At every task step the shield's Step 1 (security) is applied by working over
    ``N_sec`` only, and Step 2 is replayed for every candidate actor through the
    twin's ``CapacityModel``: the projected load vector includes the candidate
    task's demand, its normalised imbalance is ``C_load``, and the candidate's own
    capacity-normalised load is ``L_j``. The step is strict-feasible under the
    capacity rule when at least one candidate has ``L_j <= epsilon_load``, and
    under the imbalance rule when the **minimum** ``C_load`` over the candidate
    set is ``<= epsilon_load`` (reading the statistic at the capacity-argmin
    actor alone could report yield 0 while the strict set is non-empty).

    The walk is the shield's own greedy: each task goes to the candidate with the
    smallest ``L_j`` (ties broken by host id, so the trajectory is
    deterministic). When no candidate satisfies the rule the walk still continues
    on the least-loaded actor so the remaining steps can be scored; that
    continuation is a bookkeeping device, not a shield decision, and it is never
    applied to a real placement.

    ``yield_fraction`` is the capacity rule's yield and
    ``imbalance_yield_fraction`` is the imbalance rule's. **Neither is
    automatically the reported ``CertificateReport.shield_yield``**: the caller
    selects the deciding rule (``certify(..., shield_yield_rule=...)``), and
    ``_yield_for_rule`` returns that rule's own evidence.

    Raises:
        CertificationError: ``feasibility`` is the wrong type, or a projected
            load vector is degenerate.
    """
    if feasibility is None:
        feasibility = feasible_hosts(graph, snapshot, spec, task_classes=task_classes)
    if not isinstance(feasibility, Feasibility):
        raise CertificationError(
            "feasibility must be a Feasibility, got "
            f"{type(feasibility).__name__}"
        )
    state = snapshot.state
    demands = graph._compute_ms_raw
    verified = feasibility.verified_hosts
    normalisation = _capacity_loads(snapshot, feasibility)
    host_ids = state._host_ids
    n_hosts = len(host_ids)
    host_index = {h: idx for idx, h in enumerate(host_ids)}
    node_by_id = state._node_by_id
    queues = [float(node.queue_backlog_ms) for node in state.nodes]
    rates = [float(node.service_rate) for node in state.nodes]
    placed_vec = [0.0] * n_hosts
    base_loads = [queues[i] / rates[i] for i in range(n_hosts)]
    trajectory: list[tuple[str, str]] = []
    misses: list[int] = []
    imbalance_misses: list[int] = []
    minima: list[float] = []
    load_minima: list[float] = []
    all_imbalance: list[float] = []
    all_loads: list[float] = []
    chosen_hosts: list[str] = []
    for step, task in enumerate(graph._topological_order, start=1):
        options = feasibility.hosts_by_task[task]
        task_demand = demands[task]
        capacity_load: dict[str, float] = {}
        imbalance: dict[str, float] = {}
        for host in options:
            idx = host_index[host]
            old_val = base_loads[idx]
            new_demand = placed_vec[idx] + task_demand
            base_loads[idx] = (queues[idx] + new_demand) / rates[idx]
            mean_val = sum(base_loads) / n_hosts
            if mean_val < 0.0:
                base_loads[idx] = old_val
                raise CertificationError(
                    "load imbalance is undefined: mean projected load is "
                    f"{mean_val!r} and delta_0 is {LOAD_IMBALANCE_OFFSET!r}"
                )
            denom = mean_val + LOAD_IMBALANCE_OFFSET
            if denom < 0.0:
                base_loads[idx] = old_val
                raise CertificationError(
                    "load imbalance is undefined: mean projected load is "
                    f"{mean_val!r} and delta_0 is {LOAD_IMBALANCE_OFFSET!r}"
                )
            if denom == 0.0:
                imbalance[host] = 0.0
            else:
                var = 0.0
                for v in base_loads:
                    diff = v - mean_val
                    var += diff * diff
                imbalance[host] = math.sqrt(var / n_hosts) / denom
            base_loads[idx] = old_val
            capacity_load[host] = _host_load(
                node_by_id[host],
                new_demand,
                normalisation,
            )
        all_imbalance.extend(imbalance.values())
        all_loads.extend(capacity_load.values())
        chosen = min(options, key=lambda host: (capacity_load[host], host))
        minima.append(min(imbalance.values()))
        chosen_hosts.append(chosen)
        load_minima.append(capacity_load[chosen])
        if load_minima[-1] > spec.epsilon_load:
            misses.append(step)
        if minima[-1] > spec.epsilon_load:
            imbalance_misses.append(step)
        chosen_idx = host_index[chosen]
        placed_vec[chosen_idx] += task_demand
        base_loads[chosen_idx] = (
            queues[chosen_idx] + placed_vec[chosen_idx]
        ) / rates[chosen_idx]
        trajectory.append((task, chosen))
    steps = len(trajectory)
    if steps == 0:  # pragma: no cover - TaskGraph forbids an empty graph
        raise CertificationError(
            "cannot score shield feasibility on an empty graph"
        )
    risks = [snapshot.security.risk_of(host) for host in verified]
    return ShieldReport(
        yield_fraction=(steps - len(misses)) / steps,
        steps=steps,
        strict_misses=tuple(misses),
        imbalance_yield_fraction=(steps - len(imbalance_misses)) / steps,
        imbalance_strict_misses=tuple(imbalance_misses),
        c_load_min_per_step=tuple(minima),
        load_min_per_step=tuple(load_minima),
        c_load_percentiles=_percentiles(all_imbalance),
        load_percentiles=_percentiles(all_loads),
        security_percentiles=_percentiles(risks),
        epsilon_load=float(spec.epsilon_load),
        epsilon_sec=float(spec.epsilon_sec),
        verified_hosts=tuple(verified),
        trajectory=tuple(trajectory),
        load_normalisation=normalisation,
        c_load_argmin_per_step=tuple(chosen_hosts),
    )


# ---------------------------------------------------------------------------
# the certificate
# ---------------------------------------------------------------------------


def certify(
    graph: TaskGraph,
    snapshot: TwinSnapshot,
    spec: ControlSpec,
    *,
    sigma_ep_ms: float,
    n_samples: int,
    alpha: float = DEFAULT_ALPHA,
    power: float = DEFAULT_POWER,
    placement_sample_limit: int | None = None,
    reward_weights: Mapping[str, float] | None = None,
    delta_override_ms: float | Sequence[float] | None = None,
    rng_seed: int = 0,
    delta_basis: str | None = None,
    policies: int = 2,
    sigma_seed_ms: float | None = None,
    overhead_scale_ms: float | None = None,
    kappa_max: float = KAPPA_MAX,
    rho_min: float = RHO_MIN,
    shield_yield_min: float = SHIELD_YIELD_MIN,
    max_top1_regret_ms: float | None = None,
    require_separable: bool = True,
    shield_yield_rule: str = "normalised",
    candidate_family: str = "all",
    task_classes: Mapping[str, str] | None = None,
    max_pairs: int = MAX_PAIRS,
    params: ModelParams = DEFAULT_PARAMS,
    alternative_form: str = "amdahl",
    amdahl_eta: float = DEFAULT_AMDAHL_ETA,
    amdahl_mu_ref: float = DEFAULT_AMDAHL_MU_REF,
    sampling_strategy: str = "stratified",
    normalize_imbalance_over_eligible: bool = True,
    imbalance_scale: str = "normalized",
) -> CertificateReport:
    """Certify a workload/specification pair without running a policy.

    Evaluates every feasible placement (or a recorded sample of them) against
    the snapshot, then computes:

    * ``Delta`` under **both** model forms, reported as
      ``[delta_lower_ms, delta_upper_ms]`` with ``delta_basis="bounded"``;
    * ``kappa`` and ``rho`` over the same placement set;
    * both MDD statistics (Bonferroni-z decides D1, studentized-range reported);
    * ``Y_shield`` under the shield-yield rule named by ``shield_yield_rule``
      (default ``"normalised"``, the shield's own admission rule); the capacity
      and imbalance rules are computed and reported alongside it, and the
      failure evidence comes from whichever rule decides.

    Args:
        graph: the request's task graph (``fogbus6_core.twin.TaskGraph``).
        snapshot: the frozen branch point to evaluate against.
        spec: the candidate controller specification.
        sigma_ep_ms: within-placement standard deviation of the response, in
            milliseconds. A declared ``0.0`` means "noiseless", which is a
            claim, not a measurement.
        n_samples: samples per placement (``n_s`` in the MDD formula); must be
            at least 2 because the MDD is expressed against a within-cell
            variance.
        alpha: family-wise significance level of D1.
        power: power of D1 (``beta = 1 - power``).
        placement_sample_limit: maximum number of placements to evaluate. ``None``
            enumerates the space, refusing above
            :data:`HARD_ENUMERATION_CEILING`; a positive integer samples
            uniformly without replacement when the space is larger, and the
            certificate records that it did.
        reward_weights: optional reward-term weights that replace the
            specification's (see :func:`reward_cost_terms`). Use this to audit
            the deployed reward directly, e.g. ``SHIPPED_REWARD_WEIGHTS``.
        delta_override_ms: a measured placement range (a number, or a
            ``(lower, upper)`` pair). Forces ``delta_basis="measured"``.
        rng_seed: seed for placement and pair sampling; the certificate is
            otherwise deterministic. It is recorded in ``detail["replay"]``
            together with the candidate family and the deciding shield rule, so
            a sampled certificate can be regenerated exactly.
        delta_basis: pin a single model form (``"model_multiplicative_rate"``
            or ``"model_additive_overhead"``) or acknowledge a measured range.
            A pinned certificate is a claim about one form and says so in
            ``detail["delta"]["pinned_form"]``.
        policies: number of policies the design compares (``K`` in ``m =
            K(K-1)/2``).
        sigma_seed_ms: measured between-run component of the cell mean, or
            ``None`` when no pilot exists (recorded as ``"absent"``). When
            supplied it enters the cell-mean standard error once --
            ``sqrt(sigma_seed**2 + sigma_ep**2 / n_samples)`` -- and is not
            divided by ``n_samples`` again; see
            :func:`minimum_detectable_difference`.
        overhead_scale_ms: per-task cost that the additive form's host factor
            multiplies, in milliseconds. Defaults to
            ``params.dispatch_ms`` (0.885 ms, the session that fitted
            ``DISPATCH_MS``); the calibrated continuum session fits
            2.26 ms of dispatch/IPC per task. It reaches BOTH the form-B
            evaluation (the ``queue_wait_override_ms`` per-host term) and
            ``detail["delta"]["per_task_host_spread_ms"]``, so the interval and
            the "identified quantity" always use the same per-task scale.
            Only the product with the rate spread is identified, so the two
            choices differ by the rate spread they are paired with -- both are
            recorded.
        kappa_max, rho_min, shield_yield_min: acceptance thresholds; defaults
            agree with ``intelligence.verifier_loop.CertificatePolicy``.
        require_separable: whether D1 enters ``passed``. Set ``False`` for a
            D2-only certificate.
        max_pairs: cap on the ordered-pair set for ``rho``.
        params: model constants forwarded to every twin evaluation.

    Returns:
        A fully populated ``CertificateReport``. ``passed`` is true only when
        every condition holds, and ``failures`` names each violated condition in
        words an advisor can act on.

    Raises:
        CertificationError: a malformed argument, an empty security-verified
            actor set, or a reward term outside the audited vocabulary.
        PlacementSpaceError: the placement space is too large to enumerate and
            no ``placement_sample_limit`` was supplied.
    """
    started = perf_counter()
    if shield_yield_rule not in SHIELD_YIELD_RULES:
        raise CertificationError(
            f"shield_yield_rule must be one of {list(SHIELD_YIELD_RULES)}, "
            f"got {shield_yield_rule!r}"
        )
    if candidate_family not in ("all", "fused"):
        raise CertificationError(
            "candidate_family must be 'all' or 'fused', got "
            f"{candidate_family!r}. 'fused' evaluates D1 over single-actor "
            "placements, which is the action set a fused fast path chooses "
            "within; 'all' is the full feasible set."
        )
    if not isinstance(params, ModelParams):
        raise CertificationError(
            f"params must be a ModelParams, got {type(params).__name__}"
        )
    if alternative_form not in ALTERNATIVE_FORMS:
        raise CertificationError(
            f"alternative_form must be one of {list(ALTERNATIVE_FORMS)}, got "
            f"{alternative_form!r}"
        )
    if isinstance(amdahl_eta, bool) or not isinstance(amdahl_eta, (int, float)):
        raise CertificationError(
            f"amdahl_eta must be numeric, got {type(amdahl_eta).__name__}"
        )
    eta_val = float(amdahl_eta)
    if not math.isfinite(eta_val) or not (0.0 < eta_val <= 1.0):
        raise CertificationError(
            f"amdahl_eta must lie in (0, 1], got {amdahl_eta!r}"
        )
    if isinstance(amdahl_mu_ref, bool) or not isinstance(
        amdahl_mu_ref, (int, float)
    ):
        raise CertificationError(
            f"amdahl_mu_ref must be numeric, got {type(amdahl_mu_ref).__name__}"
        )
    mu_ref_val = float(amdahl_mu_ref)
    if not math.isfinite(mu_ref_val) or mu_ref_val <= 0.0:
        raise CertificationError(
            f"amdahl_mu_ref must be finite and positive, got {amdahl_mu_ref!r}"
        )
    if sampling_strategy not in SAMPLING_STRATEGIES:
        raise CertificationError(
            f"sampling_strategy must be one of {list(SAMPLING_STRATEGIES)}, "
            f"got {sampling_strategy!r}"
        )
    if not isinstance(normalize_imbalance_over_eligible, bool):
        raise CertificationError(
            "normalize_imbalance_over_eligible must be a bool, got "
            f"{type(normalize_imbalance_over_eligible).__name__}"
        )
    scale_mode = _validate_imbalance_scale(imbalance_scale)
    overhead_scale = (
        float(params.dispatch_ms)
        if overhead_scale_ms is None
        else float(overhead_scale_ms)
    )
    if not math.isfinite(overhead_scale) or overhead_scale < 0.0:
        raise CertificationError(
            "overhead_scale_ms must be finite and non-negative, got "
            f"{overhead_scale!r}"
        )
    if (
        isinstance(rng_seed, bool)
        or not isinstance(rng_seed, int)
        or rng_seed < 0
    ):
        raise CertificationError(
            f"rng_seed must be a non-negative int, got {rng_seed!r}"
        )
    mdd = minimum_detectable_difference(
        sigma_ep_ms=sigma_ep_ms,
        n_samples=n_samples,
        alpha=alpha,
        power=power,
        policies=policies,
        sigma_seed_ms=sigma_seed_ms,
    )

    enumerate_started = perf_counter()
    feasibility = feasible_hosts(graph, snapshot, spec, task_classes=task_classes)
    state = snapshot.state
    placement_matrix, placement_set = _placement_matrix(
        graph,
        feasibility,
        state,
        placement_sample_limit=placement_sample_limit,
        rng_seed=rng_seed,
        candidate_family=candidate_family,
        sampling_strategy=sampling_strategy,
        params=params,
    )
    enumerate_ms = (perf_counter() - enumerate_started) * 1000.0

    # Form B's host scale is taken over the hosts a feasible placement can
    # actually use -- the union of the per-task candidate lists -- not over every
    # node in the state. A security-rejected or mask-forbidden actor has no
    # admissible placement, so it must not set r_max/r_min.
    rate_scale_hosts = tuple(
        host
        for host in feasibility.verified_hosts
        if any(host in feasibility.hosts_by_task[task] for task in graph.task_names)
    )
    if not rate_scale_hosts:  # pragma: no cover - feasible_hosts guarantees one
        raise CertificationError(
            "no verified host is permitted for any task, so the additive form "
            "has no host scale"
        )
    _state_b, override_b, rate_min, rate_max = _additive_form_state(
        state,
        params,
        overhead_scale_ms=overhead_scale,
        hosts=rate_scale_hosts,
    )
    eligible_hosts, eligible_idx = _eligible_host_indices(feasibility, state)
    fused_dispatch = candidate_family == "fused"
    want_amdahl_envelope = (
        alternative_form == "amdahl"
        and delta_basis is None
        and delta_override_ms is None
        and min(eta_val, 1.0) < max(eta_val, 1.0)
    )
    evaluate_started = perf_counter()
    batch_result = _evaluate_certify_batch(
        graph,
        placement_matrix,
        state,
        override_b,
        params,
        fused_dispatch=fused_dispatch,
        amdahl_eta=eta_val,
        amdahl_mu_ref=mu_ref_val,
        eligible_indices=eligible_idx,
        normalize_imbalance_over_eligible=normalize_imbalance_over_eligible,
        imbalance_scale=scale_mode,
        compute_amdahl_envelope=want_amdahl_envelope,
    )
    if want_amdahl_envelope:
        (
            form_a,
            form_amd,
            form_b,
            processing_arr,
            network_arr,
            imbalance_arr,
            overload_arr,
            amdahl_envelope_bounds,
        ) = batch_result
    else:
        (
            form_a,
            form_amd,
            form_b,
            processing_arr,
            network_arr,
            imbalance_arr,
            overload_arr,
        ) = batch_result
        amdahl_envelope_bounds = None
    evaluate_ms = (perf_counter() - evaluate_started) * 1000.0

    objective_started = perf_counter()
    condition = _certify_objective_arrays(
        spec,
        form_a,
        processing_arr,
        network_arr,
        imbalance_arr,
        overload_arr,
        reward_weights=reward_weights,
        max_pairs=max_pairs,
        rng_seed=rng_seed,
        include_costs=False,
        eligible_hosts=eligible_hosts,
        normalize_imbalance_over_eligible=normalize_imbalance_over_eligible,
        imbalance_scale=scale_mode,
    )
    rho_uniform_stratum: float | None
    if placement_set.sampled and placement_set.uniform_slice is not None:
        u0, u1 = placement_set.uniform_slice
        if u0 == 0 and u1 == int(form_a.size):
            rho_uniform_stratum = (
                float(condition.rho) if condition.rho_defined else None
            )
        elif u1 - u0 >= 2:
            unif_condition = _certify_objective_arrays(
                spec,
                form_a[u0:u1],
                processing_arr[u0:u1],
                network_arr[u0:u1],
                imbalance_arr[u0:u1],
                overload_arr[u0:u1],
                reward_weights=reward_weights,
                max_pairs=max_pairs,
                rng_seed=int(rng_seed) + 31,
                include_costs=False,
                eligible_hosts=eligible_hosts,
                normalize_imbalance_over_eligible=normalize_imbalance_over_eligible,
                imbalance_scale=scale_mode,
            )
            rho_uniform_stratum = (
                float(unif_condition.rho) if unif_condition.rho_defined else None
            )
        else:
            rho_uniform_stratum = None
    else:
        rho_uniform_stratum = (
            float(condition.rho) if condition.rho_defined else None
        )
    condition = replace(condition, rho_uniform_stratum=rho_uniform_stratum)
    placement_set = replace(
        placement_set, rho_uniform_stratum=rho_uniform_stratum
    )
    objective_ms = (perf_counter() - objective_started) * 1000.0

    delta = _delta_interval(
        form_a_values=form_a,
        form_b_values=form_b,
        form_amd_values=form_amd,
        rate_min=rate_min,
        rate_max=rate_max,
        overhead_scale_ms=overhead_scale,
        delta_override_ms=delta_override_ms,
        delta_basis=delta_basis,
        rate_scale_hosts=rate_scale_hosts,
        alternative_form=alternative_form,
        amdahl_eta=eta_val,
        amdahl_mu_ref=mu_ref_val,
        fused_single_startup=fused_dispatch,
        amdahl_envelope_bounds_ms=amdahl_envelope_bounds,
    )

    shield_started = perf_counter()
    shield = shield_feasibility(graph, snapshot, spec, feasibility=feasibility)
    shield_ms = (perf_counter() - shield_started) * 1000.0

    separation = _separation_state(delta, mdd.mdd_ms)
    # One statistic, computed once: the verdict, reported yield, and failure
    # evidence all come from the same deciding shield-yield rule.
    shield_yield, shield_evidence = _yield_for_rule(
        shield_yield_rule, shield, graph, snapshot, spec, task_classes
    )
    shield_yield = float(shield_yield)
    failures = _failures(
        condition=condition,
        shield=shield,
        shield_yield=shield_yield,
        shield_yield_rule=shield_yield_rule,
        shield_evidence=shield_evidence,
        delta=delta,
        mdd=mdd,
        separation=separation,
        kappa_max=kappa_max,
        rho_min=rho_min,
        shield_yield_min=shield_yield_min,
        max_top1_regret_ms=max_top1_regret_ms,
        require_separable=require_separable,
    )
    passed = not failures
    total_ms = (perf_counter() - started) * 1000.0
    return CertificateReport(
        spec_id=spec.spec_id,
        snapshot_id=snapshot.snapshot_id,
        passed=passed,
        kappa=float(condition.kappa),
        rho=float(condition.rho),
        shield_yield=shield_yield,
        delta_lower_ms=float(delta.lower_ms),
        delta_upper_ms=float(delta.upper_ms),
        mdd_ms=float(mdd.mdd_ms),
        delta_basis=delta.basis,
        mdd_statistic=mdd.statistic,
        failures=tuple(failures),
        load_percentiles=dict(shield.c_load_percentiles),
        security_percentiles=dict(shield.security_percentiles),
        samples=placement_set.evaluated,
        detail={
            "thresholds": {
                "kappa_max": kappa_max,
                "rho_min": rho_min,
                "shield_yield_min": shield_yield_min,
                "max_top1_regret_ms": max_top1_regret_ms,
                "require_separable": require_separable,
            },
            "delta": delta.to_dict(),
            "separation": separation,
            "mdd": mdd.to_dict(),
            "objective": condition.to_dict(),
            "shield": shield.to_dict(),
            "shield_yield_deciding_rule": {
                **dict(shield_evidence),
                "rule": shield_yield_rule,
                "yield": shield_yield,
                "note": (
                    "the evidence behind the deciding shield condition comes "
                    "from the rule that decided it; the capacity and imbalance "
                    "rules' own arrays live in detail['shield']"
                ),
            },
            "placement_set": placement_set.to_dict(),
            "feasibility": feasibility.to_dict(),
            "graph": {
                "tasks": len(graph.tasks),
                "edges": len(graph.edges),
                "total_compute_ms": float(
                    sum(graph.compute_ms[task] for task in graph.task_names)
                ),
            },
            "snapshot": {
                "model_version": snapshot.model_version,
                "generation": state.generation,
                "n_hosts": len(state.nodes),
            },
            "params": {
                "dispatch_ms": float(params.dispatch_ms),
                "cno_overhead": float(params.cno_overhead),
                "contention_enabled": bool(params.contention_enabled),
            },
            "replay": {
                "rng_seed": int(rng_seed),
                "candidate_family": candidate_family,
                "sampling_strategy": sampling_strategy,
                "alternative_form": alternative_form,
                "amdahl_eta": eta_val,
                "amdahl_mu_ref": mu_ref_val,
                "normalize_imbalance_over_eligible": (
                    normalize_imbalance_over_eligible
                ),
                "imbalance_scale": scale_mode,
                "shield_yield_rule": shield_yield_rule,
                "placement_sample_limit": placement_sample_limit,
                "max_pairs": int(max_pairs),
                "policies": int(policies),
                "sigma_ep_ms": float(sigma_ep_ms),
                "sigma_seed_ms": sigma_seed_ms,
                "alpha": float(alpha),
                "power": float(power),
                "overhead_scale_ms": overhead_scale,
                "rate_scale_hosts": list(rate_scale_hosts),
                "task_classes": dict(task_classes or {}),
                "note": (
                    "everything needed to rebuild the placement set (and the "
                    "pair sample for rho) exactly: uniform draws use "
                    "sorted(random.Random(rng_seed).sample(range(space_size), "
                    "samples)) while stratified draws deterministically build "
                    "A_anchor, A_frontier, A_extreme, and A_unif from rng_seed "
                    "over feasibility['hosts_by_task']"
                ),
            },
            "cost": {
                "enumerate_ms": enumerate_ms,
                "evaluate_ms": evaluate_ms,
                "objective_ms": objective_ms,
                "shield_ms": shield_ms,
                "total_ms": total_ms,
            },
            "verdict": (
                "certified" if passed else "rejected: " + "; ".join(failures)
            ),
        },
    )


def _separation_state(delta: DeltaInterval, mdd_ms: float) -> str:
    """Three-state D1 reading: ``separable``, ``none``, ``undetermined``.

    ``undetermined`` is the case the interval exists for: the lower bound is
    below the detection floor and the upper bound is above it, so the two model
    forms disagree about whether placement can be resolved at all.
    """
    if delta.lower_ms >= mdd_ms:
        return "separable"
    if delta.upper_ms >= mdd_ms:
        return "undetermined"
    return "none"


def _failures(
    *,
    condition: ObjectiveCondition,
    shield: ShieldReport,
    delta: DeltaInterval,
    mdd: MddReport,
    separation: str,
    kappa_max: float,
    rho_min: float,
    shield_yield_min: float,
    shield_yield: float | None = None,
    shield_yield_rule: str = "capacity",
    shield_evidence: Mapping[str, Any] | None = None,
    max_top1_regret_ms: float | None = None,
    require_separable: bool,
) -> list[str]:
    """Name every violated condition in words a repairer can act on.

    The shield feasibility message is built from ``shield_evidence`` -- the
    evidence of the rule named by ``shield_yield_rule`` and computed by
    ``_yield_for_rule`` -- so the number, the miss list and the offending
    statistic all come from the rule that decided the condition. Without
    evidence the capacity arrays are used, which is only correct for the
    capacity rule; that fallback exists for direct callers of this helper and is
    not used by :func:`certify`.
    """
    failures: list[str] = []
    if condition.kappa_unbounded:
        failures.append(
            "shaping dominance: kappa is unbounded because the "
            "objective-derived cost is identical on all "
            f"{condition.placements} feasible placements "
            f"(spread(C_phys) = 0 ms while spread(C_shape) = "
            f"{condition.spread_shaping:.4g}); reported as the sentinel "
            f"KAPPA_UNBOUNDED = {KAPPA_UNBOUNDED:.3g}"
        )
    elif condition.kappa > kappa_max:
        failures.append(
            f"shaping dominance: kappa = {condition.kappa:.4g} exceeds "
            f"kappa_max = {kappa_max:.4g}, i.e. the shaping terms move "
            f"{condition.kappa:.4g}x more across placements "
            f"(spread {condition.spread_shaping:.4g}) than the objective terms "
            f"(spread {condition.spread_physical:.4g}); remove or down-weight "
            f"{sorted(condition.shaping_weights)}"
        )
    if not condition.rho_defined:
        failures.append(
            "ordinal alignment: rho is undefined because none of the "
            f"{condition.considered} ordered pairs of distinct placements "
            "differs in J, so the reward carries no ranking evidence; "
            "reported as 0.0 and treated as a failure"
        )
    elif condition.rho < rho_min:
        failures.append(
            f"ordinal alignment: rho = {condition.rho:.4g} is below rho_min = "
            f"{rho_min:.4g} over {condition.comparable} comparable pairs "
            f"({condition.concordant} concordant, {condition.discordant} "
            f"discordant; {condition.tied_objective} tied in J, "
            f"{condition.tied_reward} tied in the reward): the reward ranks "
            "placements differently from the objective"
        )
    if max_top1_regret_ms is not None and condition.top1_regret_ms >= float(max_top1_regret_ms):
        failures.append(
            f"top-1 makespan regret: Regret_1 = {condition.top1_regret_ms:.4g} ms "
            f"meets or exceeds {float(max_top1_regret_ms):.4g} ms: minimizing "
            "the shaped cost selects a placement slower than the physical optimum"
        )
    decided_yield = shield.yield_fraction if shield_yield is None else float(shield_yield)
    if decided_yield < shield_yield_min:
        if shield_evidence is not None:
            evidence = dict(shield_evidence)
        else:
            # Compatibility fallback for a direct caller: the capacity arrays.
            evidence = {
                "rule": "capacity",
                "steps": shield.steps,
                "strict_misses": shield.strict_misses,
                "statistic_name": (
                    "capacity-normalised projected load L_j "
                    f"({shield.load_normalisation})"
                ),
                "statistic_min_per_step": shield.load_min_per_step,
                "epsilon_load": shield.epsilon_load,
            }
        misses = tuple(int(step) for step in evidence.get("strict_misses", ()))
        minima = tuple(
            float(value) for value in evidence.get("statistic_min_per_step", ())
        )
        offending = [
            round(minima[step - 1], 4)
            for step in misses
            if 0 < step <= len(minima)
        ]
        statistic = str(evidence.get("statistic_name", "the strict statistic"))
        normaliser = f"; normaliser {shield.load_normalisation}" if (
            evidence.get("rule", shield_yield_rule) == "capacity"
        ) else ""
        failures.append(
            f"shield feasibility: Y_shield = {decided_yield:.4g} is "
            f"below {shield_yield_min:.4g}; the strict {shield_yield_rule} bound "
            f"on {statistic} <= epsilon_load = "
            f"{float(evidence.get('epsilon_load', shield.epsilon_load)):.4g} is "
            f"unreachable at {len(misses)} of "
            f"{int(evidence.get('steps', shield.steps))} task steps"
            f"{normaliser}; steps {list(misses)}, least-loaded candidate there "
            f"{offending}: no placement policy can satisfy the bound at those "
            "steps, so either epsilon_load must be relaxed or the saturated "
            "hosts need capacity"
        )
    if require_separable and separation == "undetermined":
        failures.append(
            "placement separability is undetermined: the lower bound on the "
            f"placement range ({delta.lower_ms:.4g} ms, {delta.lower_basis}) is "
            f"below the detection floor MDD = {mdd.mdd_ms:.4g} ms while the "
            f"upper bound ({delta.upper_ms:.4g} ms, {delta.upper_basis}) is "
            "above it; the two model forms that fit placement-only data "
            "disagree about whether any pair of placements is distinguishable, "
            "and only a compute sweep (varying task size) separates them"
        )
    elif require_separable and separation == "none":
        failures.append(
            f"placement range [{delta.lower_ms:.4g}, {delta.upper_ms:.4g}] ms "
            f"lies entirely below the detection floor MDD = {mdd.mdd_ms:.4g} ms "
            f"(sigma_ep = {mdd.sigma_ep_ms:.4g} ms, n_samples = "
            f"{mdd.n_samples}): no pair of feasible placements is "
            "distinguishable at this design"
        )
    return failures
