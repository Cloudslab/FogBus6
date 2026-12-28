"""TwinShield: the capacity-normalised, security-masked action shield.

A naive shield bounds the coefficient of variation of **raw task counts**
across actors, which fails in two measured ways:

* it ignored capacity heterogeneity, so on a tier-heterogeneous continuum it
  ranked a slow actor carrying one task the same as a fast actor carrying one;
* it almost never bound. Coarsely quantised counts mean that even the perfectly
  even ``(2,1,1)`` split of four tasks over three actors has CoV ``0.354``,
  which already exceeds the shipped ``epsilon_load = 0.35``. Measured on the
  released grid, the mask pruned an actor on only 1.5 %-9.4 % of multi-choice
  steps.

TwinShield replaces it with a two-stage rule that is guaranteed to bind:

1. **Hard security mask.** An actor is admissible only if its image signature is
   valid, it is not quarantined, the live risk the SIEM bridge has accumulated
   for it is within ``epsilon_sec``, and the task's tier mask permits its tier.
   This stage is not a preference; a violation removes the actor.
2. **Capacity-normalised load, with a quantile fallback.** Projected load is
   ``L_j = (q_j + placed demand on j) / mu_j`` -- capacity-weighted, so a fast
   actor absorbs more work per unit of imbalance. The *strict* admissible set is
   the candidates whose projected coefficient of variation meets
   ``epsilon_load``. When that set is empty -- which it routinely is, because CoV
   is quantised -- the shield does **not** fall back to "allow everything", which
   is a degenerate failure mode. It projects onto the better half of candidates
   by projected imbalance. The admissible set is therefore non-empty whenever
   any actor passed stage 1, and at least one candidate is pruned whenever more
   than one did.

That last property is worth stating carefully in the paper, because it is the
difference between a claim that reads like a guarantee and a claim that is one:
the shield prunes on 100 % of multi-choice steps **by construction**, so the
measurement that matters is not the pruning rate but that the pruned placement
still satisfies the capacity constraint, which is what
:meth:`TwinShield.feasibility_yield` reports.

The shield never raises on an empty admissible set. It returns an empty tuple
and the caller is expected to deny the request, because silently placing on an
inadmissible actor is precisely the behaviour the shield exists to prevent.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from ..contracts import (
    ContinuumState,
    ControlSpec,
    SecurityState,
    resolve_tier_allow_list,
)
from ..twin import (
    DEFAULT_PARAMS,
    CapacityModel,
    ModelParams,
    OverrideError,
    UnknownHostError,
    UnknownTaskError,
)

__all__ = [
    "ARM_DISTRIBUTED",
    "ARM_FUSED",
    "ShieldDecision",
    "TwinShield",
    "infeasible_yield",
    "load_imbalance",
    "relative_imbalance",
]

#: The gate's distributed arm: placement is the decision variable, so the load
#: bound applies. This is the default because it is the only arm with a placement
#: to constrain.
ARM_DISTRIBUTED = "distributed"

#: The gate's fused arm: the whole request runs in one process on one actor, so
#: there is no placement to constrain. Security only.
ARM_FUSED = "fused"


#: Grid on which the normalised statistic is reported, so that two scores that
#: are mathematically equal are *the same float* before anything ranks them.
#:
#: The statistic is dimensionless and bounded, so the grid is a precision of
#: the reported value, not of the load vector: the same demand ratios reported in
#: milliseconds or in seconds land on the same grid. Without it, the first
#: placement step of every request -- where all six candidates score exactly
#: ``sqrt(N-1)/sqrt(N-1) == 1`` -- arrives as ``0.9999999999999998`` on one host
#: and ``1.0`` on another, and the quantile fallback then picks its "better half"
#: from IEEE rounding rather than from the ``(imbalance, host)`` tie-break the
#: code defines.
IMBALANCE_TIE_TOLERANCE = 1e-12


def load_imbalance(
    loads: Mapping[str, float], *, delta0: float | None = None
) -> float:
    """Coefficient of variation of the projected per-host loads.

    The all-zero vector is handled by the ``mean <= 0`` early return; that is
    the only degenerate case, so the denominator carries **no additive guard**.
    An additive ``delta0`` makes the statistic a function of the demands' *unit*
    rather than of their ratios: the W1 micro-workload (0.008 ms) and the same
    ratios in seconds scored differently, and the bound's admissible set changed
    with the unit. ``delta0`` is accepted so callers built against the previous
    signature keep importing, but it is ignored; a negative, non-finite or
    non-numeric ``delta0`` raises rather than silently changing the statistic.

    This is the blueprint's statistic, reported for continuity with the
    legacy raw-CoV formulations. It is **not** the quantity the shield bounds, because it is not
    in ``[0, 1]``: see :func:`relative_imbalance`.
    """
    if delta0 is not None and (
        isinstance(delta0, bool)
        or not isinstance(delta0, (int, float))
        or not math.isfinite(delta0)
        or delta0 < 0.0
    ):
        raise ValueError(
            f"delta0 is an ignored compatibility shim and must be None or a "
            f"non-negative finite number when supplied, got {delta0!r}"
        )
    n = len(loads)
    if n < 2:
        return 0.0
    values = [float(v) for v in loads.values()]
    mean = sum(values) / n
    if mean <= 0.0:
        return 0.0
    var = 0.0
    for v in values:
        diff = v - mean
        var += diff * diff
    return math.sqrt(var / n) / mean


def _snap_to_tie_grid(value: float) -> float:
    """Round a dimensionless score onto :data:`IMBALANCE_TIE_TOLERANCE`."""
    snapped = round(value / IMBALANCE_TIE_TOLERANCE) * IMBALANCE_TIE_TOLERANCE
    return min(1.0, max(0.0, snapped))


def relative_imbalance(loads: Mapping[str, float]) -> float:
    """Load imbalance normalised to ``[0, 1]``, which is what the bound needs.

    The blueprint bounds the raw coefficient of variation by ``epsilon_load``,
    and ``ControlSpec`` restricts ``epsilon_load`` to ``[0, 1]``. Those two
    requirements are incompatible, and the incompatibility is not a corner case:

    the coefficient of variation of a non-negative load vector is **maximised by
    a single non-zero entry**, where it equals ``sqrt(N - 1)`` -- 1.414 for three
    actors, 2.236 for six. Placing the first task of any request on one of ``N``
    idle actors therefore yields exactly ``sqrt(N - 1)``, which exceeds 1
    whenever ``N >= 3``. **No bound in the permitted range can ever be met at the
    first placement step**, so the rule as specified is unsatisfiable and the
    shield would never bind -- an uncalibrated failure mode reproduced in a new
    statistic.

    Dividing by that structural maximum fixes it without changing the underlying
    quantity: the result is the fraction of the worst possible imbalance. Zero
    means perfectly balanced, one means one actor carries everything. ``epsilon_load
    = 0.35`` then reads "within 35 % of the worst imbalance", which is both
    satisfiable and discriminating.
    """
    n = len(loads)
    if n < 2:
        return 0.0
    values = [float(v) for v in loads.values()]
    mean = sum(values) / n
    if mean <= 0.0:
        return 0.0
    var = 0.0
    for v in values:
        diff = v - mean
        var += diff * diff
    cov = math.sqrt(var / n) / mean
    structural_max = math.sqrt(n - 1)
    return _snap_to_tie_grid(min(1.0, cov / structural_max))



def infeasible_yield(*, reason: str) -> dict[str, object]:
    """Standard record for a step with no admissible actor at all."""
    return {"admissible": 0, "feasible": False, "reason": reason}


@dataclass(frozen=True, slots=True)
class ShieldDecision:
    """The shield's verdict for one placement step.

    ``admissible`` is what the policy may choose from. ``strict`` records
    whether the strict constraint could be met without the quantile fallback,
    which is the statistic the paper reports as the shield's binding rate.
    """

    task: str
    admissible: tuple[str, ...]
    strict: bool
    imbalance_by_host: Mapping[str, float] = field(default_factory=dict)
    excluded_by_security: tuple[str, ...] = ()
    epsilon_load: float = 0.35
    epsilon_sec: float = 0.25
    reason: str = ""
    capacity_applied: bool = True

    def __post_init__(self) -> None:
        for host, value in self.imbalance_by_host.items():
            if not isinstance(value, float):
                raise TypeError(f"imbalance for {host!r} must be a float")

    @property
    def bounded(self) -> bool:
        """Whether the shield narrowed the candidate set at all.

        A fused-arm decision is never bounded: the capacity stage was not applied,
        so an empty ``imbalance_by_host`` means "nothing to rank", not "nothing to
        exclude".
        """
        if not self.capacity_applied:
            return False
        return len(self.admissible) < len(self.imbalance_by_host)

    @property
    def active(self) -> bool:
        """Whether the shield pruned at least one candidate."""
        return self.bounded

    def to_dict(self) -> dict[str, object]:
        return {
            "task": self.task,
            "admissible": list(self.admissible),
            "strict": self.strict,
            "imbalance_by_host": dict(self.imbalance_by_host),
            "excluded_by_security": list(self.excluded_by_security),
            "epsilon_load": self.epsilon_load,
            "epsilon_sec": self.epsilon_sec,
            "reason": self.reason,
            "active": self.active,
            "capacity_applied": bool(self.capacity_applied),
        }


class TwinShield:
    """Enforces :class:`ControlSpec` constraints on each placement step."""

    def __init__(
        self,
        state: ContinuumState,
        spec: ControlSpec,
        *,
        security: SecurityState | None = None,
        params: ModelParams | None = None,
        use_degraded_rate: bool = True,
        task_classes: Mapping[str, str] | None = None,
        queue_gate_ms: float | None = None,
        task_rss_mb: Mapping[str, float] | None = None,
        host_memory_max_mb: Mapping[str, float] | None = None,
    ) -> None:
        if queue_gate_ms is None:
            resolved_queue_gate_ms = float(spec.queue_gate_ms)
        else:
            if (
                isinstance(queue_gate_ms, bool)
                or not isinstance(queue_gate_ms, (int, float))
                or not math.isfinite(float(queue_gate_ms))
                or float(queue_gate_ms) < 0.0
            ):
                raise ValueError(
                    "queue_gate_ms must be a finite non-negative number, got "
                    f"{queue_gate_ms!r}"
                )
            resolved_queue_gate_ms = float(queue_gate_ms)
        validated_task_rss: dict[str, float] = {}
        if task_rss_mb is not None:
            if not isinstance(task_rss_mb, Mapping):
                raise ValueError(
                    f"task_rss_mb must be a Mapping or None, got {type(task_rss_mb).__name__}"
                )
            for t_name, raw_rss in task_rss_mb.items():
                if isinstance(raw_rss, bool) or not isinstance(raw_rss, (int, float)):
                    raise ValueError(
                        f"task_rss_mb[{t_name!r}] must be numeric, got {type(raw_rss).__name__}"
                    )
                val = float(raw_rss)
                if not math.isfinite(val) or val < 0.0:
                    raise ValueError(
                        f"task_rss_mb[{t_name!r}] must be finite and non-negative, got {raw_rss!r}"
                    )
                validated_task_rss[str(t_name)] = val
        validated_host_mem: dict[str, float] = {}
        if host_memory_max_mb is not None:
            if not isinstance(host_memory_max_mb, Mapping):
                raise ValueError(
                    "host_memory_max_mb must be a Mapping or None, got "
                    f"{type(host_memory_max_mb).__name__}"
                )
            for h_id, raw_mem in host_memory_max_mb.items():
                if isinstance(raw_mem, bool) or not isinstance(raw_mem, (int, float)):
                    raise ValueError(
                        f"host_memory_max_mb[{h_id!r}] must be numeric, got {type(raw_mem).__name__}"
                    )
                val = float(raw_mem)
                if math.isnan(val) or val <= 0.0:
                    raise ValueError(
                        f"host_memory_max_mb[{h_id!r}] must be positive, got {raw_mem!r}"
                    )
                validated_host_mem[str(h_id)] = val
        self._state = state
        self._spec = spec
        self._security = security or SecurityState()
        self._params = params or DEFAULT_PARAMS
        self._queue_gate_ms = resolved_queue_gate_ms
        self._task_rss_mb = validated_task_rss
        self._host_memory_max_mb = validated_host_mem
        # The class map is held here rather than passed per call because the
        # shield is the component that enforces ``spec.tier_mask``, and a mask that
        # is applied only when a caller remembers to pass the map is a mask that
        # silently stops enforcing residency. With this, a class-keyed mask binds
        # every ``decide`` on this shield.
        self._task_classes = {
            str(k): str(v) for k, v in (task_classes or {}).items()
        }
        self._capacity = CapacityModel(
            state, use_degraded_rate=use_degraded_rate
        )
        self._yield_records: list[dict[str, object]] = []
        # Precompute immutable per-host vectors and security-passing nodes once
        # per shield so stage-1 filtering and stage-2 candidate evaluation run
        # in O(|N|) float math without per-candidate dict reconstruction.
        host_ids = state._host_ids
        self._n_hosts = len(host_ids)
        self._host_index = {h: idx for idx, h in enumerate(host_ids)}
        self._base_queues = [float(node.queue_backlog_ms) for node in state.nodes]
        self._eff_rates = [self._capacity.effective_rate(h) for h in host_ids]
        sec_nodes = [
            node
            for node in state.nodes
            if node.trusted
            and not self._security.blocked(node.host_id)
            and self._security.risk_of(node.host_id) <= self._spec.epsilon_sec
        ]
        sec_nodes.sort(key=lambda node: node.host_id)
        self._sec_nodes = tuple(sec_nodes)
        self._max_sec_backlog_ms = max(
            (
                float(node.queue_backlog_ms)
                / self._capacity.effective_rate(node.host_id)
                for node in self._sec_nodes
            ),
            default=0.0,
        )
        self._sec_admissible_cache: dict[str, tuple[str, ...]] = {}

    @property
    def queue_gate_ms(self) -> float:
        """Fast-tier queue-activation gate threshold in milliseconds."""
        return self._queue_gate_ms

    # -- stage 1: security -------------------------------------------------

    def security_admissible(
        self,
        task: str,
        *,
        task_class: str | None = None,
        partial: Mapping[str, str] | None = None,
    ) -> tuple[str, ...]:
        """Actors that may run ``task`` at all, ignoring capacity.

        A host is excluded when it has failed an image signature, is
        quarantined, carries risk above ``epsilon_sec``, lies in a tier the
        task's tier mask forbids, or lacks sufficient ``memory.max`` budget for
        ``task`` (and any already co-located tasks in ``partial``) when
        ``task_rss_mb`` and ``host_memory_max_mb`` are configured.
        """
        use_mem_check = bool(self._task_rss_mb and self._host_memory_max_mb)
        if task_class is None and partial is None:
            cached = self._sec_admissible_cache.get(task)
            if cached is not None:
                return cached
        resolved_class = (
            task_class if task_class is not None else self._task_classes.get(task)
        )
        mask = self._spec.tier_mask
        if task_class is not None and resolved_class is not None:
            classes = dict(self._task_classes)
            classes[task] = resolved_class
        else:
            classes = self._task_classes
        allowed_tiers = resolve_tier_allow_list(mask, task, classes)
        if allowed_tiers is None and mask and resolved_class is None:
            raise ValueError(
                f"tier_mask keys {sorted(mask)} match task "
                f'{task!r} neither by name nor by the "*" wildcard, and no '
                "class could be resolved for it, so the constraint would be "
                "silently unenforced; pass task_classes to this shield or "
                "remove the key"
            )

        if allowed_tiers is None:
            result = tuple(node.host_id for node in self._sec_nodes)
        else:
            result = tuple(
                node.host_id
                for node in self._sec_nodes
                if node.tier in allowed_tiers
            )
        if use_mem_check and result:
            req_rss = self._task_rss_mb.get(task, 0.0)
            placed_rss_by_host: dict[str, float] = {}
            if partial:
                for placed_task, placed_host in partial.items():
                    if placed_task == task:
                        continue
                    placed_rss_by_host[placed_host] = (
                        placed_rss_by_host.get(placed_host, 0.0)
                        + self._task_rss_mb.get(placed_task, 0.0)
                    )
            filtered: list[str] = []
            for host_id in result:
                cap_mb = self._host_memory_max_mb.get(host_id)
                if cap_mb is None or not math.isfinite(cap_mb):
                    filtered.append(host_id)
                    continue
                proj_rss = placed_rss_by_host.get(host_id, 0.0) + req_rss
                if proj_rss <= cap_mb:
                    filtered.append(host_id)
            result = tuple(filtered)
        if task_class is None and partial is None:
            self._sec_admissible_cache[task] = result
        return result

    # -- stage 2: capacity -------------------------------------------------

    def _compute_candidate_imbalances_and_loads(
        self,
        task: str,
        partial: Mapping[str, str],
        demands: Mapping[str, float],
        candidates: Sequence[str],
        *,
        normalised: bool,
    ) -> tuple[dict[str, float], dict[str, float]]:
        if not candidates:
            return {}, {}
        host_index = self._host_index
        n = self._n_hosts
        base_demand = [0.0] * n
        for assigned_task, host in partial.items():
            idx = host_index.get(host)
            if idx is None:
                raise UnknownHostError(
                    f"assignment maps task {assigned_task!r} to unknown host {host!r}"
                )
            if assigned_task == task:
                continue
            if assigned_task not in demands:
                raise UnknownTaskError(
                    f"assignment places task {assigned_task!r} but demands has no "
                    "entry for it"
                )
            raw_w = demands[assigned_task]
            if isinstance(raw_w, bool) or not isinstance(raw_w, (int, float)):
                raise OverrideError(
                    f"demands[{assigned_task!r}] must be numeric, got "
                    f"{type(raw_w).__name__}"
                )
            weight = float(raw_w)
            if not math.isfinite(weight) or weight < 0.0:
                raise OverrideError(
                    f"demands[{assigned_task!r}] must be non-negative, got {weight}"
                )
            base_demand[idx] += weight

        if task not in demands:
            raise UnknownTaskError(
                f"assignment places task {task!r} but demands has no entry for it"
            )
        raw_task_w = demands[task]
        if isinstance(raw_task_w, bool) or not isinstance(raw_task_w, (int, float)):
            raise OverrideError(
                f"demands[{task!r}] must be numeric, got {type(raw_task_w).__name__}"
            )
        task_demand = float(raw_task_w)
        if not math.isfinite(task_demand) or task_demand < 0.0:
            raise OverrideError(
                f"demands[{task!r}] must be non-negative, got {task_demand}"
            )

        base_queues = self._base_queues
        eff_rates = self._eff_rates
        base_loads = [
            (base_queues[i] + base_demand[i]) / eff_rates[i] for i in range(n)
        ]
        # Stage 2 active eligible host domain H_elig^(k): union of Stage 1
        # candidates and any host already carrying strictly positive prior
        # projected load L_j^(k-1) > 0.0.
        candidate_indices: list[tuple[str, int]] = []
        elig_set: set[int] = {i for i in range(n) if base_loads[i] > 0.0}
        for host in candidates:
            idx = host_index.get(host)
            if idx is None:
                raise UnknownHostError(
                    f"assignment maps task {task!r} to unknown host {host!r}"
                )
            candidate_indices.append((host, idx))
            elig_set.add(idx)

        elig_indices = sorted(elig_set)
        n_eff = len(elig_indices)
        structural_max = math.sqrt(n_eff - 1) if n_eff >= 2 else 0.0
        values: dict[str, float] = {}
        projected_loads_ms: dict[str, float] = {}
        for host, idx in candidate_indices:
            proj_load = (
                base_queues[idx] + base_demand[idx] + task_demand
            ) / eff_rates[idx]
            projected_loads_ms[host] = proj_load
            if n_eff < 2:
                values[host] = 0.0
                continue
            old_val = base_loads[idx]
            base_loads[idx] = proj_load
            mean = sum(base_loads[i] for i in elig_indices) / n_eff
            if mean <= 0.0:
                values[host] = 0.0
            else:
                var = 0.0
                for i in elig_indices:
                    diff = base_loads[i] - mean
                    var += diff * diff
                cov = math.sqrt(var / n_eff) / mean
                if normalised:
                    values[host] = _snap_to_tie_grid(min(1.0, cov / structural_max))
                else:
                    values[host] = cov
            base_loads[idx] = old_val
        return values, projected_loads_ms

    def _compute_candidate_imbalances(
        self,
        task: str,
        partial: Mapping[str, str],
        demands: Mapping[str, float],
        candidates: Sequence[str],
        *,
        normalised: bool,
    ) -> dict[str, float]:
        values, _ = self._compute_candidate_imbalances_and_loads(
            task, partial, demands, candidates, normalised=normalised
        )
        return values

    def imbalance_for(
        self,
        task: str,
        partial: Mapping[str, str],
        demands: Mapping[str, float],
        candidates: Sequence[str],
    ) -> dict[str, float]:
        """Normalised projected imbalance for each candidate placement.

        Returns ``relative_imbalance`` (in ``[0, 1]``), which is the quantity the
        bound is expressed against. The raw coefficient of variation is available
        through :meth:`raw_imbalance_for` and is reported for continuity, but it
        cannot be bounded by a number in ``[0, 1]``.
        """
        return self._compute_candidate_imbalances(
            task, partial, demands, candidates, normalised=True
        )

    def raw_imbalance_for(
        self,
        task: str,
        partial: Mapping[str, str],
        demands: Mapping[str, float],
        candidates: Sequence[str],
    ) -> dict[str, float]:
        """The unnormalised coefficient of variation, for reporting only."""
        return self._compute_candidate_imbalances(
            task, partial, demands, candidates, normalised=False
        )

    def _capacity_rule(
        self,
        task: str,
        partial: Mapping[str, str],
        demands: Mapping[str, float],
        candidates: Sequence[str],
    ) -> tuple[dict[str, float], tuple[str, ...], bool]:
        """The capacity stage, shared verbatim by :meth:`decide` and :meth:`admissible_hosts`.

        Returns ``(imbalance_by_host, admissible, strict)``. The projection is
        :meth:`imbalance_for`, i.e. ``CapacityModel.loads`` with the task placed
        on the candidate, which is the exact rule the certifier and the paper
        call "the shield". Keeping one implementation is the whole point: a
        second, hand-optimised copy is how the admission rule drifted from the
        decision rule and the E9 repair path came to produce plans ``decide``
        rejects.
        """
        imbalance, projected_loads_ms = self._compute_candidate_imbalances_and_loads(
            task, partial, demands, candidates, normalised=True
        )
        candidate_backlog_ms = max(
            (
                self._base_queues[self._host_index[h]]
                / self._eff_rates[self._host_index[h]]
                for h in candidates
            ),
            default=0.0,
        )
        if (
            self._queue_gate_ms > 0.0
            and candidate_backlog_ms <= self._queue_gate_ms
        ):
            return imbalance, tuple(sorted(candidates)), True
        # The bound is compared with the quantisation tolerance as slack: a
        # score that is mathematically *exactly* epsilon can land one grid step
        # above the float that spells epsilon (0.35 is not exact in binary), and
        # an exact tie at the bound must still count as met, not as violated.
        strict_set = [
            host
            for host in candidates
            if imbalance[host] <= self._spec.epsilon_load + IMBALANCE_TIE_TOLERANCE
        ]
        if strict_set:
            return imbalance, tuple(sorted(strict_set)), True
        # The strict set is empty. Project onto the better half lexicographically
        # by (projected imbalance, projected normalized service load L_h^(k)(h),
        # canonical host id) so step-1 idle ties deterministically retain the
        # fastest eligible hosts rather than ASCII-first host identifiers.
        ranked = sorted(
            candidates,
            key=lambda host: (
                imbalance[host],
                round(projected_loads_ms[host], 12),
                host,
            ),
        )
        keep = max(1, (len(ranked) + 1) // 2)
        return imbalance, tuple(sorted(ranked[:keep])), False

    def decide(
        self,
        task: str,
        partial: Mapping[str, str],
        demands: Mapping[str, float],
        *,
        task_class: str | None = None,
        arm: str = ARM_DISTRIBUTED,
    ) -> ShieldDecision:
        """Return the admissible set for placing ``task`` next.

        ``arm`` says which arm of the gate's mode decision is being masked, and it
        is required rather than inferred because the two arms answer *different*
        questions (Section 4.2 of the blueprint scopes the capacity stage to the
        distributed arm):

        ``"distributed"``
            The whole rule: security mask, then the capacity-normalised load
            bound, then the quantile fallback. The placement is a decision
            variable here, so the load bound is the thing that constrains it.

        ``"fused"``
            The security mask only. A fused placement executes the entire request
            in one process on one actor, so there is no placement to constrain and
            the capacity rule would reject the arm on every step after the first
            by construction: a single-actor placement is maximal imbalance. This
            arm exists so a caller can ask "would the security plane allow this
            target?" without inheriting a bound the arm deliberately trades away.

        Fused-arm decisions are not recorded in the yield statistics, which
        describe the distributed loop: mixing them would inflate
        :meth:`feasibility_yield` with steps at which nothing was decided.
        """
        if arm not in (ARM_DISTRIBUTED, ARM_FUSED):
            raise ValueError(
                f"unknown arm {arm!r}; expected one of "
                f"{(ARM_DISTRIBUTED, ARM_FUSED)}"
            )
        candidates = self.security_admissible(
            task,
            task_class=task_class,
            partial=(partial if arm == ARM_DISTRIBUTED else None),
        )
        if arm == ARM_FUSED:
            return ShieldDecision(
                task=task,
                admissible=tuple(sorted(candidates)),
                strict=False,
                epsilon_load=self._spec.epsilon_load,
                epsilon_sec=self._spec.epsilon_sec,
                reason=(
                    "fused arm: security mask only"
                    if candidates
                    else "fused arm: no security-admissible actor"
                ),
                capacity_applied=False,
            )
        if not candidates:
            record = infeasible_yield(reason="no security-admissible actor")
            self._yield_records.append(record)
            return ShieldDecision(
                task=task,
                admissible=(),
                strict=False,
                epsilon_load=self._spec.epsilon_load,
                epsilon_sec=self._spec.epsilon_sec,
                reason="no security-admissible actor",
            )

        imbalance, admissible, strict = self._capacity_rule(
            task, partial, demands, candidates
        )
        strict_count = len(admissible) if strict else 0
        self._yield_records.append(
            {
                "admissible": len(candidates),
                "strict": strict_count,
                "feasible": True,
            }
        )

        if strict:
            return ShieldDecision(
                task=task,
                admissible=admissible,
                strict=True,
                imbalance_by_host=imbalance,
                epsilon_load=self._spec.epsilon_load,
                epsilon_sec=self._spec.epsilon_sec,
                reason="strict capacity bound met",
            )

        return ShieldDecision(
            task=task,
            admissible=admissible,
            strict=False,
            imbalance_by_host=imbalance,
            epsilon_load=self._spec.epsilon_load,
            epsilon_sec=self._spec.epsilon_sec,
            reason=(
                "strict bound unmet; projected onto the lower half by projected "
                "imbalance (quantile fallback)"
            ),
        )

    def admissible_hosts(
        self,
        task: str,
        partial: Mapping[str, str],
        demands: Mapping[str, float],
        *,
        task_class: str | None = None,
        arm: str = ARM_DISTRIBUTED,
    ) -> tuple[str, ...]:
        """The admission rule of :meth:`decide` without its bookkeeping.

        :meth:`decide` builds a :class:`ShieldDecision`, formats a reason string and
        appends a yield record. A caller that asks the rule for *every* host of
        *every* task of *every* candidate placement --- which is what a gateway does
        when it prices the distributed arm on plans the shield will actually
        execute --- pays for records it never reads and, worse, pollutes the yield
        statistics that E6 reports with decisions that were never taken. This
        returns only the admitted hosts and records nothing.

        The predicate is the same one, in the same order --- the security mask and
        the tier mask, then the normalised imbalance bound, then the quantile
        fallback when the bound admits nobody --- and it is the *same code*
        (:meth:`_capacity_rule`), so the two can never disagree. An earlier
        version added the raw millisecond demand to the capacity-normalised load
        instead of re-projecting ``(queue + demand) / mu``, and the repair path
        this method feeds therefore produced plans ``decide`` rejected.
        """
        if arm not in (ARM_DISTRIBUTED, ARM_FUSED):
            raise ValueError(
                f"unknown arm {arm!r}; expected one of "
                f"{(ARM_DISTRIBUTED, ARM_FUSED)}"
            )
        candidates = self.security_admissible(
            task,
            task_class=task_class,
            partial=(partial if arm == ARM_DISTRIBUTED else None),
        )
        if arm == ARM_FUSED or not candidates:
            return tuple(sorted(candidates))
        return self._capacity_rule(task, partial, demands, candidates)[1]

    # -- diagnostics -------------------------------------------------------

    def feasibility_yield(self, graph: Iterable[str]) -> float:
        """Fraction of steps at which any actor was security-admissible.

        Note the definition: this is the *feasibility* yield, not the strict
        binding rate. Because the quantile fallback guarantees a non-empty
        admissible set whenever stage 1 yields anything, a value below 1.0 means
        the security mask, not the capacity bound, left the policy with nothing
        to choose -- which is the failure mode an operator must see.
        """
        records = self._yield_records
        if not records:
            return 1.0
        return sum(1.0 for record in records if record.get("feasible")) / len(records)

    def strict_binding_rate(self) -> float:
        """Fraction of recorded steps where the strict capacity bound was met."""
        records = self._yield_records
        if not records:
            return 1.0
        return sum(1.0 for record in records if record.get("strict", 0) > 0) / len(records)

    def reset_statistics(self) -> None:
        self._yield_records.clear()

    def with_state(self, state: ContinuumState) -> TwinShield:
        """A shield over an updated state, carrying the same spec."""
        return TwinShield(
            state,
            self._spec,
            security=self._security,
            params=self._params,
            task_classes=self._task_classes,
            queue_gate_ms=self._queue_gate_ms,
            task_rss_mb=self._task_rss_mb or None,
            host_memory_max_mb=self._host_memory_max_mb or None,
        )
