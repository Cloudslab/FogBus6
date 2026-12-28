"""``Pramana``: the identifiability certificate, the router, and the synthesiser.

Three modules, one argument each:

``certificate``
    Decides *before* an experiment whether the experiment can support its own
    conclusion. Computes the placement range ``Delta`` under **both** model forms
    of host heterogeneity and reports it as an interval, shaping dominance
    ``kappa``, ordinal alignment ``rho``, both MDD statistics, and the strict
    shield feasibility yield ``Y_shield``. Runs no policy, so nothing it reports
    can have been tuned to a policy outcome.

``online_gate``
    The runtime half: ``PramanaGate.decide`` routes one DAG request to the fused
    fast path or to the twin-shielded DRL loop in well under a millisecond, from
    twin counterfactuals rather than an enumeration, and refuses to place at all
    when no actor is security-verified.

``synthesizer``
    The parameterised workload grid E3 sweeps: four DAG shapes, three task
    counts, one or two actors per tier, four heterogeneity levels, three payloads
    and five per-task compute sizes, each point a real
    ``fogbus6_core.twin.TaskGraph`` plus a tier-correct ``ContinuumState``.

The one number to remember: ``Delta`` is an interval
----------------------------------------------------
``CertificateReport.delta_lower_ms`` / ``delta_upper_ms`` are the placement range
under multiplicative-rate and additive-overhead host effects -- the two model
forms that fit placement-only data equally well and differ by two orders of
magnitude on the deployed 8 us workload. ``separable`` tests the lower bound, so
a workload whose forms straddle the detection floor is reported as
``undetermined`` rather than certified. A single ``Delta`` is a claim about one
form; ``certify`` will produce one only when the caller pins a form or supplies a
measurement, and it records that.

Nothing in this package imports torch, the framework's container tree, or the
digital twin's calibrator: it is standard library plus numpy, so an experiment
record can be reproduced from a bare interpreter.
"""

from __future__ import annotations

from fogbus6_core.pramana.certificate import (
    ALTERNATIVE_FORMS,
    DEFAULT_ALPHA,
    DEFAULT_AMDAHL_ETA,
    DEFAULT_AMDAHL_MU_REF,
    DEFAULT_PLACEMENT_LIMIT,
    DEFAULT_POWER,
    FORM_ADDITIVE,
    FORM_AMDAHL,
    FORM_MULTIPLICATIVE,
    IMBALANCE_SCALES,
    KAPPA_MAX,
    KAPPA_UNBOUNDED,
    LOAD_NORMALISATION_CAPACITY,
    LOAD_NORMALISATION_RATE,
    MAX_PAIRS,
    MDD_DECIDES,
    PHYSICAL_TERMS,
    RHO_MIN,
    SAMPLING_STRATEGIES,
    SHAPING_TERMS,
    SHIELD_YIELD_MIN,
    SHIPPED_REWARD_WEIGHTS,
    CertificationError,
    DeltaInterval,
    Feasibility,
    MddReport,
    ObjectiveCondition,
    PlacementMetrics,
    PlacementSet,
    PlacementSpaceError,
    ShieldReport,
    bonferroni_z_mdd,
    certify,
    certify_objective,
    feasible_hosts,
    minimum_detectable_difference,
    net_policy_gain,
    normal_quantile,
    placement_metrics,
    placement_space_size,
    reward_cost_terms,
    shield_feasibility,
    studentized_range_cdf,
    studentized_range_mdd,
    studentized_range_quantile,
)
from fogbus6_core.pramana.online_gate import (
    GATE_DECISION_KEYS,
    DistributedPlan,
    GateError,
    NoTrustedActorError,
    PramanaGate,
    best_distributed_plan,
    evaluate_placement_ms,
    online_gate_mdd_ms,
    realized_mode_gain_ms,
    workload_scaled_gate_mdd_ms,
)
from fogbus6_core.pramana.synthesizer import (
    ACTORS_PER_TIER,
    COMPUTE_MS,
    DISPATCH_SCALE_MS,
    HETEROGENEITIES,
    SERVICE_HORIZON_MS,
    SHAPES,
    TASK_COUNTS,
    TIER_BANDWIDTH_BYTES_PER_MS,
    TIER_LATENCY_MS,
    TRANSFER_BYTES,
    WorkloadPoint,
    build_workload,
    grid,
    grid_size,
)

__all__ = [
    # certificate: definitions and constants
    "ALTERNATIVE_FORMS",
    "DEFAULT_ALPHA",
    "DEFAULT_AMDAHL_ETA",
    "DEFAULT_AMDAHL_MU_REF",
    "DEFAULT_PLACEMENT_LIMIT",
    "DEFAULT_POWER",
    "FORM_ADDITIVE",
    "FORM_AMDAHL",
    "FORM_MULTIPLICATIVE",
    "IMBALANCE_SCALES",
    "KAPPA_MAX",
    "KAPPA_UNBOUNDED",
    "LOAD_NORMALISATION_CAPACITY",
    "LOAD_NORMALISATION_RATE",
    "MAX_PAIRS",
    "MDD_DECIDES",
    "PHYSICAL_TERMS",
    "RHO_MIN",
    "SAMPLING_STRATEGIES",
    "SHAPING_TERMS",
    "SHIELD_YIELD_MIN",
    "SHIPPED_REWARD_WEIGHTS",
    # certificate: records
    "CertificationError",
    "DeltaInterval",
    "Feasibility",
    "MddReport",
    "ObjectiveCondition",
    "PlacementMetrics",
    "PlacementSet",
    "PlacementSpaceError",
    "ShieldReport",
    # certificate: functions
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
    "studentized_range_mdd",
    "studentized_range_quantile",
    # gate
    "GATE_DECISION_KEYS",
    "DistributedPlan",
    "GateError",
    "NoTrustedActorError",
    "PramanaGate",
    "best_distributed_plan",
    "evaluate_placement_ms",
    "online_gate_mdd_ms",
    "realized_mode_gain_ms",
    "workload_scaled_gate_mdd_ms",
    # synthesizer
    "ACTORS_PER_TIER",
    "COMPUTE_MS",
    "DISPATCH_SCALE_MS",
    "HETEROGENEITIES",
    "SERVICE_HORIZON_MS",
    "SHAPES",
    "TASK_COUNTS",
    "TIER_BANDWIDTH_BYTES_PER_MS",
    "TIER_LATENCY_MS",
    "TRANSFER_BYTES",
    "WorkloadPoint",
    "build_workload",
    "grid",
    "grid_size",
]
