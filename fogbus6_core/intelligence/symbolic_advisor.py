"""Deterministic specification advisors.

Two symbolic advisors live here:

:class:`SymbolicAutoTunerPlugin`
    The original intent-agnostic baseline: proposes one pure-physical
    specification (``kappa = 0`` by construction) and repairs ``kappa`` /
    ``rho`` / ``shield_yield`` in fixed coordinate steps, declining pure
    separability failures. Kept unchanged for backward compatibility and as a
    static control.

:class:`MaskAwareSymbolicAutoTunerPlugin`
    Deterministic mask-aware baseline: extracts tier-residency masks,
    security budgets, and workload objective preferences from the operator
    intent and diagnostic history, then executes a deterministic two-stage
    multi-objective grid + Nelder-Mead / coordinate search over
    ``(w_response, w_processing, w_network, w_imbalance, w_overload,
    time_scale_ms, epsilon_load, queue_gate_ms)`` and repairs ``kappa``,
    ``rho``, ``Regret_1``, ``shield_yield``, and unapplied ``tier_mask`` keys
    across rounds while still declining unrepairable separability failures.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from ..contracts import TIERS, CertificateReport, ControlSpec, TwinSnapshot
from .plugin import PluginKind, PluginMetadata

__all__ = [
    "MaskAwareSymbolicAutoTunerPlugin",
    "SymbolicAutoTunerPlugin",
    "TunerSettings",
]


#: Conditions a change of specification can actually influence. Separability is
#: absent on purpose: it depends on the workload and the hardware, so pretending
#: to repair it would be a false negative in the safety argument.
_REPAIRABLE = ("kappa", "rho", "shield_yield", "regret", "tier_mask")


@dataclass(frozen=True, slots=True)
class TunerSettings:
    """Deterministic search schedule.

    Each repair step moves one parameter by one notch. Small steps in a fixed
    order make the trajectory reproducible and auditable, and keep the number of
    rounds needed to reach a feasible point small.
    """

    initial_epsilon_load: float = 0.35
    initial_epsilon_sec: float = 0.25
    epsilon_load_step: float = 0.15
    epsilon_sec_step: float = 0.10
    epsilon_ceiling: float = 0.95
    epsilon_floor: float = 0.05
    #: Fraction by which shaping weights are multiplied on a kappa failure. Zero
    #: means "drop shaping entirely", which is the only setting that guarantees
    #: the objective is not shaping-dominated.
    shaping_decay: float = 0.0
    default_queue_gate_ms: float = 5.0
    nelder_mead_iters: int = 20


class SymbolicAutoTunerPlugin:
    """Deterministic propose/repair over reward weights and constraints."""

    metadata = PluginMetadata(
        name="symbolic-auto-tuner",
        kind=PluginKind.SYMBOLIC,
        deterministic=True,
        requires_network=False,
        reference="fogbus6_core.intelligence.symbolic_advisor",
        notes="Fixed-order coordinate search; declines unrepairable failures.",
    )

    def __init__(self, settings: TunerSettings | None = None) -> None:
        self.settings = settings or TunerSettings()
        self._proposals = 0

    # -- proposing -------------------------------------------------------

    def default_spec(self, spec_id: str = "symbolic-default") -> ControlSpec:
        """The starting point: pure physical objective, no shaping at all.

        Starting from ``kappa = 0`` by construction is not cheating; it is the
        point. A controller whose objective is the physical cost has no shaping
        dominance to repair, and the burden of proof sits with an advisor that
        wants to add shaping terms.
        """
        return ControlSpec(
            spec_id=spec_id,
            weights_physical={
                "response": 1.0,
                "processing": 0.15,
                "network": 0.20,
            },
            weights_shaping={},
            epsilon_sec=self.settings.initial_epsilon_sec,
            epsilon_load=self.settings.initial_epsilon_load,
            provenance=PluginKind.SYMBOLIC,
        )

    def propose_spec(
        self, context: str, snapshot: TwinSnapshot
    ) -> ControlSpec | None:
        self._proposals += 1
        return self.default_spec(spec_id=f"symbolic-{self._proposals}")

    # -- repairing -------------------------------------------------------

    def repair_spec(
        self,
        failed_spec: ControlSpec,
        certificate: CertificateReport,
        iteration: int,
    ) -> ControlSpec | None:
        """Move one parameter by one notch, or decline.

        Repairability is decided from the certificate's *quantities*, not from
        the wording of its failure strings: a renamed message must not silently
        change which failures the tuner believes it can fix.

        The order matters. Shaping is removed first because it is the failure
        that changes what the learner optimises; thresholds are relaxed only
        afterwards, and only when the shield cannot find a feasible action.
        """
        if not self.can_repair(certificate):
            # Only separability (or an unrecognised condition) failed. Nothing
            # in a ControlSpec can change it.
            return None

        updated = replace(
            failed_spec,
            spec_id=f"{failed_spec.spec_id}-r{iteration + 1}",
            iteration=failed_spec.iteration + 1,
        )
        changed = False

        if certificate.kappa > 1.0:
            decayed = {
                key: value * self.settings.shaping_decay
                for key, value in failed_spec.weights_shaping.items()
            }
            decayed = {key: value for key, value in decayed.items() if value > 0.0}
            if decayed != dict(failed_spec.weights_shaping):
                updated = replace(updated, weights_shaping=decayed)
                changed = True

        if certificate.shield_yield < 0.95:
            relaxed = min(
                self.settings.epsilon_ceiling,
                failed_spec.epsilon_load + self.settings.epsilon_load_step,
            )
            if relaxed > failed_spec.epsilon_load:
                updated = replace(updated, epsilon_load=relaxed)
                changed = True

        if certificate.rho < 0.90:
            # Ordinal misalignment on the deployed stack traces back to shaping
            # terms the learner can optimise without improving the objective.
            if updated.weights_shaping:
                updated = replace(updated, weights_shaping={})
                changed = True

        if not changed:
            return None
        return updated

    @staticmethod
    def can_repair(certificate: CertificateReport) -> bool:
        """Whether any specification change could plausibly address this failure."""
        return (
            certificate.kappa > 1.0
            or certificate.rho < 0.90
            or certificate.shield_yield < 0.95
        )

    # -- introspection ---------------------------------------------------

    @property
    def proposals(self) -> int:
        return self._proposals


# ---------------------------------------------------------------------------
# Mask-aware multi-objective deterministic symbolic tuner
# ---------------------------------------------------------------------------

_KNOWN_CLASS_TOKENS: tuple[str, ...] = (
    "ingest",
    "perception",
    "fusion",
    "phi",
    "phi_raw",
    "raw_video",
    "camera",
    "inference",
    "alert",
    "ocr",
)

_SNAKE_TOKEN_RE = re.compile(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b")
_RISK_RE = re.compile(
    r"(?:risk|epsilon_sec)[^0-9]{0,20}(?:below|under|<=|<|at most)?\s*(0?\.\d+)",
    re.IGNORECASE,
)
_PERCENT_BUDGET_RE = re.compile(
    r"(?:more than|above|exceed|cap(?:ped)? at|<=?)\s*(\d+(?:\.\d+)?)\s*%",
    re.IGNORECASE,
)
_SLO_MS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*ms\b", re.IGNORECASE)


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


def _snapshot_physics_summary(snapshot: TwinSnapshot) -> dict[str, Any]:
    """Extract deterministic physical scale descriptors from ``snapshot``."""
    safe_nodes = [
        node
        for node in snapshot.state.nodes
        if node.trusted and not snapshot.security.blocked(node.host_id)
    ]
    nodes = safe_nodes or list(snapshot.state.nodes)
    rates = [float(node.service_rate) for node in nodes]
    tiers_present = tuple(sorted({str(node.tier) for node in nodes}))
    rate_min = min(rates) if rates else 1.0
    rate_max = max(rates) if rates else 1.0
    rate_ratio = rate_max / max(rate_min, 1e-6)
    links = list(snapshot.state.links)
    latencies = [float(link.latency_ms) for link in links] if links else [1.0]
    median_lat = sorted(latencies)[len(latencies) // 2]
    max_lat = max(latencies)
    max_queue_ms = max(
        (float(node.queue_backlog_ms) / max(float(node.service_rate), 1e-6)
         for node in nodes),
        default=0.0,
    )
    return {
        "n_safe": len(nodes),
        "tiers_present": tiers_present,
        "rate_min": rate_min,
        "rate_max": rate_max,
        "rate_ratio": rate_ratio,
        "median_latency_ms": median_lat,
        "max_latency_ms": max_lat,
        "max_queue_ms": max_queue_ms,
    }


class MaskAwareSymbolicAutoTunerPlugin:
    """Mask-aware multi-objective deterministic symbolic tuner.

    Parses tier-residency constraints, security budgets, load bounds, and
    multi-objective keyword hints from the operator intent, then performs a
    fast deterministic two-stage search (coarse structured grid + Nelder-Mead
    simplex refinement) over the 8-dimensional control vector
    ``(w_response, w_processing, w_network, w_imbalance, w_overload,
    time_scale_ms, epsilon_load, queue_gate_ms)``.
    """

    metadata = PluginMetadata(
        name="mask-aware-symbolic-tuner",
        kind=PluginKind.SYMBOLIC,
        deterministic=True,
        requires_network=False,
        reference="fogbus6_core.intelligence.symbolic_advisor",
        notes=(
            "Mask-aware multi-objective deterministic grid + Nelder-Mead "
            "search over ControlSpec parameters; declines unrepairable "
            "separability failures."
        ),
    )

    def __init__(
        self,
        settings: TunerSettings | None = None,
        *,
        known_tasks: Sequence[str] = (),
        known_classes: Mapping[str, str] | None = None,
    ) -> None:
        self.settings = settings or TunerSettings()
        self._known_tasks = tuple(str(t) for t in known_tasks)
        self._known_classes = {
            str(k): str(v) for k, v in (known_classes or {}).items()
        }
        self._proposals = 0
        self._last_context = ""
        self._last_snapshot: TwinSnapshot | None = None
        self.last_search_info: dict[str, Any] = {}

    # -- intent parsing --------------------------------------------------

    def _parse_intent(
        self, context: str, snapshot: TwinSnapshot
    ) -> dict[str, Any]:
        text = str(context or "")
        lowered = text.lower()
        phys = _snapshot_physics_summary(snapshot)
        tiers_present = set(phys["tiers_present"])

        tags: list[str] = []
        if any(
            kw in lowered
            for kw in (
                "latency", "tail", "slo", "response time", "fastest",
                "real-time", "realtime", "end-to-end",
            )
        ):
            tags.append("latency_critical")
        if any(
            kw in lowered
            for kw in (
                "network", "bandwidth", "wan", "hop", "transfer", "mbps",
                "2 mb", "link",
            )
        ):
            tags.append("network_heavy")
        if any(
            kw in lowered
            for kw in (
                "phi", "hipaa", "privacy", "residency", "on-premises",
                "on-prem", "may not leave", "stay on", "confined", "pin ",
                "pinned",
            )
        ):
            tags.append("residency")
        if any(
            kw in lowered
            for kw in ("cost", "batch", "overnight", "energy", "processing cost")
        ):
            tags.append("cost_energy")
        if any(
            kw in lowered
            for kw in (
                "balanced", "equally", "throughput", "spread", "overload",
                "burst", "balance",
            )
        ):
            tags.append("balanced_throughput")
        if any(
            kw in lowered
            for kw in ("security", "risk", "incident", "verified", "conservative")
        ):
            tags.append("security_strict")

        # -- tier_mask extraction ----------------------------------------
        tier_mask: dict[str, tuple[str, ...]] = {}
        allowed_tiers: tuple[str, ...] | None = None
        if "cloud tier" in lowered or "cloud-only" in lowered or "cloud only" in lowered:
            allowed_tiers = ("cloud",)
        elif (
            "edge and fog" in lowered
            or "edge/fog" in lowered
            or "hipaa" in lowered
            or ("phi" in lowered and "edge" not in lowered)
        ):
            allowed_tiers = tuple(t for t in ("edge", "fog") if t in tiers_present) or ("edge", "fog")
        elif (
            "edge tier" in lowered
            or "edge actors" in lowered
            or "edge-only" in lowered
            or "on-premises" in lowered
            or "on-prem" in lowered
        ):
            allowed_tiers = ("edge",)
        elif "fog tier" in lowered or "fog-only" in lowered or "fog only" in lowered:
            allowed_tiers = ("fog",)

        if allowed_tiers is not None:
            # Restrict to tiers actually present in the snapshot unless pinned explicitly.
            valid_tiers = tuple(t for t in allowed_tiers if t in tiers_present) or allowed_tiers
            # 1) Explicit task names (restricted to known_tasks when supplied so
            # we never emit an unapplied mask key that fails closed in certify).
            if self._known_tasks:
                matched_tasks = [
                    task for task in self._known_tasks if task.lower() in lowered
                ]
            else:
                matched_tasks = [
                    token
                    for token in _SNAKE_TOKEN_RE.findall(lowered)
                    if token not in ("on_prem", "tier_mask", "epsilon_load", "epsilon_sec")
                ]
            # 2) Explicit class keys when the intent specifies class-based rules.
            matched_classes: list[str] = []
            if "class" in lowered:
                known_cls_vals = (
                    set(self._known_classes.values())
                    if self._known_classes
                    else set(_KNOWN_CLASS_TOKENS)
                )
                for cls_name in sorted(known_cls_vals):
                    if re.search(rf"\b{re.escape(cls_name.lower())}\b", lowered):
                        matched_classes.append(cls_name)
            if "every task" in lowered or "all tasks" in lowered:
                tier_mask["*"] = valid_tiers
            elif matched_classes:
                for cls_name in matched_classes:
                    tier_mask[cls_name] = valid_tiers
            elif matched_tasks:
                for task_name in dict.fromkeys(matched_tasks):
                    tier_mask[task_name] = valid_tiers
            else:
                tier_mask["*"] = valid_tiers

        # -- security / load threshold extraction ------------------------
        epsilon_sec = self.settings.initial_epsilon_sec
        risk_match = _RISK_RE.search(text)
        if risk_match:
            epsilon_sec = _clip(float(risk_match.group(1)), 0.01, 0.95)
        elif "incident response" in lowered or "tolerance for degradation is low" in lowered:
            epsilon_sec = 0.05
        elif "conservative" in lowered and "risk" in lowered:
            epsilon_sec = 0.10

        epsilon_load_target = self.settings.initial_epsilon_load
        pct_match = _PERCENT_BUDGET_RE.search(text)
        if pct_match:
            epsilon_load_target = _clip(float(pct_match.group(1)) / 100.0, 0.10, 0.95)
        elif "burst" in lowered or "uneven" in lowered:
            epsilon_load_target = 0.95
        elif "throughput" in lowered or "largest placement set" in lowered:
            epsilon_load_target = 0.85
        elif "loose" in lowered:
            epsilon_load_target = 0.55
        elif "conservative" in lowered:
            epsilon_load_target = 0.25

        slo_ms = None
        slo_match = _SLO_MS_RE.search(text)
        if slo_match:
            slo_ms = float(slo_match.group(1))

        wants_shaping = any(
            kw in lowered
            for kw in ("overload", "load-imbalance", "imbalance", "auxiliary penalt", "spreads work")
        )
        only_response = "only cares about response time" in lowered or "response time only" in lowered
        equal_physical = "equally" in lowered and "response" in lowered

        return {
            "tags": tuple(tags) or ("default_physical",),
            "tier_mask": tier_mask,
            "epsilon_sec": epsilon_sec,
            "epsilon_load_target": epsilon_load_target,
            "slo_ms": slo_ms,
            "wants_shaping": wants_shaping,
            "only_response": only_response,
            "equal_physical": equal_physical,
            "physics": phys,
        }

    # -- deterministic multi-objective grid + Nelder-Mead search ---------

    @staticmethod
    def _target_vector(parsed: Mapping[str, Any], settings: TunerSettings) -> list[float]:
        """Anchor preference vector in 8-D parameter space."""
        tags = set(parsed["tags"])
        eps_load = float(parsed["epsilon_load_target"])
        q_gate = float(settings.default_queue_gate_ms)
        time_scale = 1000.0
        w_r, w_p, w_n = 1.0, 0.15, 0.20
        w_i, w_o = 0.0, 0.0

        if parsed["only_response"]:
            w_r, w_p, w_n = 1.0, 0.0, 0.0
            time_scale = 500.0
            q_gate = 7.5
        elif parsed["equal_physical"]:
            w_r, w_p, w_n = 0.50, 0.50, 0.50
            time_scale = 1000.0
        else:
            if "latency_critical" in tags:
                w_r, w_p, w_n = 1.0, 0.08, 0.15
                time_scale = float(parsed["slo_ms"] or 500.0)
                q_gate = 8.0
            if "network_heavy" in tags:
                w_r, w_p, w_n = 1.0, 0.10, 0.85
                time_scale = 750.0
                q_gate = 5.0
            if "cost_energy" in tags:
                # Keep response >= processing so ordinal alignment rho >= 0.90 holds
                # while meaningfully elevating processing weight for cost-aware intents.
                w_r, w_p, w_n = 0.70, 0.55, 0.10
                time_scale = 1200.0
                q_gate = 3.0
            if "balanced_throughput" in tags and not ("network_heavy" in tags or "cost_energy" in tags):
                w_r, w_p, w_n = 1.0, 0.25, 0.25
                if parsed["wants_shaping"]:
                    # Small certified-safe shaping hint (refined by surrogate kappa bound).
                    w_i, w_o = 0.02, 0.04
                q_gate = 2.0 if eps_load < 0.35 else 6.0
            if "residency" in tags and "latency_critical" not in tags:
                q_gate = 5.0

        return [
            w_r, w_p, w_n, w_i, w_o,
            math.log10(max(50.0, time_scale)),
            eps_load,
            q_gate,
        ]

    @staticmethod
    def _project_vector(x: Sequence[float]) -> list[float]:
        w_r = _clip(x[0], 0.25, 2.0)
        w_p = _clip(x[1], 0.0, 1.5)
        w_n = _clip(x[2], 0.0, 1.5)
        w_i = _clip(x[3], 0.0, 0.15)
        w_o = _clip(x[4], 0.0, 0.20)
        log_tau = _clip(x[5], math.log10(50.0), math.log10(5000.0))
        eps_load = _clip(x[6], 0.10, 0.95)
        q_gate = _clip(x[7], 0.0, 25.0)
        return [w_r, w_p, w_n, w_i, w_o, log_tau, eps_load, q_gate]

    @classmethod
    def _surrogate_loss(
        cls,
        raw_x: Sequence[float],
        target: Sequence[float],
        parsed: Mapping[str, Any],
    ) -> float:
        """Deterministic multi-objective loss balancing intent fidelity and audit safety."""
        x = cls._project_vector(raw_x)
        w_r, w_p, w_n, w_i, w_o, log_tau, eps_load, q_gate = x
        tau = 10.0 ** log_tau
        phys = parsed["physics"]
        rate_ratio = max(1.05, float(phys["rate_ratio"]))

        # Surrogate physical log1p spread over a reference 50..200 ms DAG range.
        j_fast = 60.0 / float(phys["rate_max"])
        j_slow = 60.0 / float(phys["rate_min"])
        spread_resp = math.log1p(j_slow / tau) - math.log1p(j_fast / tau)
        spread_phys = max(1e-6, (w_r + 0.5 * w_p + 0.2 * w_n) * spread_resp)
        # Surrogate shaping spread (imbalance in [0, 1], overload in [0, 0.5]).
        spread_shape = w_i * 0.95 + w_o * 0.45
        hat_kappa = spread_shape / spread_phys

        # Penalize shaping dominance (hat_kappa > 0.75) and ordinal-drift ratios.
        kappa_pen = 20.0 * max(0.0, hat_kappa - 0.70) ** 2
        if not parsed["wants_shaping"]:
            kappa_pen += 8.0 * (w_i + w_o)

        # Keep response dominant enough to protect top-1 regret and rho >= 0.90.
        non_resp_ratio = (w_p + w_n) / max(w_r, 1e-6)
        regret_cap = 2.1 if parsed["equal_physical"] else 1.45
        regret_pen = 6.0 * max(0.0, non_resp_ratio - regret_cap) ** 2

        # Queue gate penalty: avoid zero gate on heterogeneous tiers when fast tier is idle.
        gate_pen = 0.0
        if rate_ratio > 1.5 and eps_load <= 0.65 and q_gate < 1.0 and float(parsed["epsilon_load_target"]) >= 0.30:
            gate_pen = 0.5 * (1.0 - q_gate) ** 2

        # Weighted fidelity to the intent's anchor preference vector.
        scales = (1.0, 1.0, 1.0, 2.0, 2.0, 0.6, 2.5, 0.12)
        fidelity = sum(
            ((x[i] - target[i]) * scales[i]) ** 2 for i in range(len(x))
        )
        return fidelity + kappa_pen + regret_pen + gate_pen

    @classmethod
    def _nelder_mead(
        cls,
        x0: Sequence[float],
        target: Sequence[float],
        parsed: Mapping[str, Any],
        max_iter: int = 20,
    ) -> tuple[list[float], float, int]:
        """Pure-Python deterministic Nelder-Mead simplex search (zero RNG)."""
        dim = len(x0)
        steps = (0.12, 0.08, 0.08, 0.02, 0.02, 0.15, 0.06, 1.5)
        simplex: list[list[float]] = [cls._project_vector(x0)]
        for i in range(dim):
            pt = list(simplex[0])
            pt[i] = pt[i] + steps[i]
            simplex.append(cls._project_vector(pt))
        scores = [cls._surrogate_loss(pt, target, parsed) for pt in simplex]

        evals = len(simplex)
        for _ in range(max(1, int(max_iter))):
            order = sorted(range(dim + 1), key=lambda idx: (scores[idx], idx))
            simplex = [simplex[idx] for idx in order]
            scores = [scores[idx] for idx in order]
            if scores[-1] - scores[0] <= 1e-9:
                break
            centroid = [
                sum(simplex[k][j] for k in range(dim)) / dim for j in range(dim)
            ]
            worst = simplex[-1]
            # Reflection
            xr = cls._project_vector(
                [centroid[j] + (centroid[j] - worst[j]) for j in range(dim)]
            )
            fr = cls._surrogate_loss(xr, target, parsed)
            evals += 1
            if scores[0] <= fr < scores[-2]:
                simplex[-1], scores[-1] = xr, fr
                continue
            if fr < scores[0]:
                # Expansion
                xe = cls._project_vector(
                    [centroid[j] + 2.0 * (xr[j] - centroid[j]) for j in range(dim)]
                )
                fe = cls._surrogate_loss(xe, target, parsed)
                evals += 1
                if fe < fr:
                    simplex[-1], scores[-1] = xe, fe
                else:
                    simplex[-1], scores[-1] = xr, fr
                continue
            # Contraction
            xc = cls._project_vector(
                [centroid[j] + 0.5 * (worst[j] - centroid[j]) for j in range(dim)]
            )
            fc = cls._surrogate_loss(xc, target, parsed)
            evals += 1
            if fc < scores[-1]:
                simplex[-1], scores[-1] = xc, fc
                continue
            # Shrink toward best
            best = simplex[0]
            for k in range(1, dim + 1):
                simplex[k] = cls._project_vector(
                    [best[j] + 0.5 * (simplex[k][j] - best[j]) for j in range(dim)]
                )
                scores[k] = cls._surrogate_loss(simplex[k], target, parsed)
                evals += 1
        best_idx = min(range(len(scores)), key=lambda idx: (scores[idx], idx))
        return simplex[best_idx], scores[best_idx], evals

    def _vector_to_spec(
        self,
        vec: Sequence[float],
        *,
        spec_id: str,
        epsilon_sec: float,
        tier_mask: Mapping[str, tuple[str, ...]],
        iteration: int = 0,
    ) -> ControlSpec:
        w_r, w_p, w_n, w_i, w_o, log_tau, eps_load, q_gate = self._project_vector(vec)
        weights_physical: dict[str, float] = {"response": round(w_r, 4)}
        if w_p >= 0.005:
            weights_physical["processing"] = round(w_p, 4)
        if w_n >= 0.005:
            weights_physical["network"] = round(w_n, 4)
        weights_shaping: dict[str, float] = {}
        if w_i >= 0.005:
            weights_shaping["imbalance"] = round(w_i, 4)
        if w_o >= 0.005:
            weights_shaping["overload"] = round(w_o, 4)
        return ControlSpec(
            spec_id=spec_id,
            weights_physical=weights_physical,
            weights_shaping=weights_shaping,
            time_scale_ms=round(10.0 ** log_tau, 2),
            epsilon_sec=round(float(epsilon_sec), 4),
            epsilon_load=round(float(eps_load), 4),
            queue_gate_ms=round(float(q_gate), 3),
            tier_mask=dict(tier_mask),
            provenance=f"{PluginKind.SYMBOLIC}:mask-aware",
            iteration=iteration,
        )

    # -- SpecAdvisorPlugin interface -------------------------------------

    def propose_spec(
        self, context: str, snapshot: TwinSnapshot
    ) -> ControlSpec | None:
        self._proposals += 1
        self._last_context = str(context or "")
        self._last_snapshot = snapshot
        parsed = self._parse_intent(self._last_context, snapshot)
        target = self._target_vector(parsed, self.settings)

        # Stage 1: deterministic structured multi-objective grid around target.
        grid_candidates: list[list[float]] = [list(target)]
        for scale_p in (0.6, 1.0, 1.25):
            for scale_n in (0.6, 1.0, 1.25):
                for tau_shift in (-0.25, 0.0, 0.25):
                    cand = list(target)
                    cand[1] = target[1] * scale_p
                    cand[2] = target[2] * scale_n
                    cand[5] = target[5] + tau_shift
                    grid_candidates.append(self._project_vector(cand))
        if parsed["wants_shaping"]:
            for sh_scale in (0.0, 0.5, 1.0):
                cand = list(target)
                cand[3] = target[3] * sh_scale
                cand[4] = target[4] * sh_scale
                grid_candidates.append(self._project_vector(cand))

        best_grid = min(
            grid_candidates,
            key=lambda pt: self._surrogate_loss(pt, target, parsed),
        )
        # Stage 2: deterministic Nelder-Mead continuous refinement.
        refined, loss_val, nm_evals = self._nelder_mead(
            best_grid,
            target,
            parsed,
            max_iter=self.settings.nelder_mead_iters,
        )
        spec = self._vector_to_spec(
            refined,
            spec_id=f"mask-symbolic-{self._proposals}",
            epsilon_sec=parsed["epsilon_sec"],
            tier_mask=parsed["tier_mask"],
            iteration=0,
        )
        self.last_search_info = {
            "tags": list(parsed["tags"]),
            "grid_candidates": len(grid_candidates),
            "nelder_mead_evals": nm_evals,
            "surrogate_loss": round(float(loss_val), 6),
            "tier_mask": {k: list(v) for k, v in spec.tier_mask.items()},
        }
        return spec

    def repair_spec(
        self,
        failed_spec: ControlSpec,
        certificate: CertificateReport,
        iteration: int,
    ) -> ControlSpec | None:
        """Repair ``kappa``, ``rho``, ``Regret_1``, ``shield_yield``, or mask keys."""
        if not self.can_repair(certificate):
            return None

        updated = replace(
            failed_spec,
            spec_id=f"{failed_spec.spec_id}-r{iteration + 1}",
            iteration=failed_spec.iteration + 1,
        )
        changed = False
        failures_text = " ".join(str(f) for f in certificate.failures).lower()
        detail = certificate.detail if isinstance(certificate.detail, Mapping) else {}
        obj_detail = detail.get("objective", {}) if isinstance(detail, Mapping) else {}
        regret_ms = float(
            obj_detail.get("top1_regret_ms", obj_detail.get("regret_top1_ms", 0.0))
            or 0.0
        )

        # 1) Repair shaping dominance (kappa > 1.0).
        if certificate.kappa > 1.0:
            if updated.weights_shaping:
                updated = replace(updated, weights_shaping={})
                changed = True
            if updated.time_scale_ms > 200.0:
                updated = replace(
                    updated,
                    time_scale_ms=round(max(100.0, updated.time_scale_ms * 0.5), 2),
                )
                changed = True

        # 2) Repair ordinal misalignment (rho < 0.90) or top-1 regret failure.
        regret_failed = "regret" in failures_text or regret_ms > 0.0
        if certificate.rho < 0.90 or (regret_failed and not certificate.passed):
            if updated.weights_shaping:
                updated = replace(updated, weights_shaping={})
                changed = True
            phys = dict(updated.weights_physical)
            resp = max(1.0, float(phys.get("response", 1.0)))
            new_phys: dict[str, float] = {"response": round(resp, 4)}
            for term in ("processing", "network"):
                if term in phys and float(phys[term]) > 0.0:
                    decayed = float(phys[term]) * (0.25 if iteration >= 1 else 0.5)
                    if decayed >= 0.05:
                        new_phys[term] = round(decayed, 4)
            if new_phys != phys:
                updated = replace(updated, weights_physical=new_phys)
                changed = True

        # 3) Repair shield yield failure by relaxing epsilon_load / queue_gate_ms.
        if certificate.shield_yield < 0.95 and (
            "shield" in failures_text or certificate.shield_yield < 0.50
        ):
            relaxed = min(
                self.settings.epsilon_ceiling,
                round(updated.epsilon_load + self.settings.epsilon_load_step, 4),
            )
            if relaxed > updated.epsilon_load:
                updated = replace(updated, epsilon_load=relaxed)
                changed = True
            if updated.queue_gate_ms < self.settings.default_queue_gate_ms:
                updated = replace(
                    updated, queue_gate_ms=float(self.settings.default_queue_gate_ms)
                )
                changed = True

        # 4) Repair unapplied or unsatisfiable tier_mask keys.
        feas_detail = detail.get("feasibility", {}) if isinstance(detail, Mapping) else {}
        unapplied = list(feas_detail.get("tier_mask_unapplied_keys", ()) or ())
        if unapplied or "tier_mask" in failures_text or "residency" in failures_text:
            current_mask = dict(updated.tier_mask)
            if unapplied:
                for key in unapplied:
                    current_mask.pop(key, None)
                if not current_mask and updated.tier_mask:
                    # Preserve residency intent via wildcard over requested tiers.
                    union_tiers = tuple(
                        t for t in TIERS
                        if any(t in vals for vals in updated.tier_mask.values())
                    )
                    if union_tiers:
                        current_mask = {"*": union_tiers}
            elif current_mask and self._last_snapshot is not None:
                safe_tiers = tuple(
                    sorted({
                        self._last_snapshot.state.node(h).tier
                        for h in self._last_snapshot.safe_hosts
                    })
                )
                repaired_mask: dict[str, tuple[str, ...]] = {}
                for k, vals in current_mask.items():
                    kept = tuple(t for t in vals if t in safe_tiers)
                    repaired_mask[k] = kept if kept else safe_tiers
                current_mask = repaired_mask
            if current_mask != dict(updated.tier_mask):
                updated = replace(updated, tier_mask=current_mask)
                changed = True

        if not changed:
            return None
        return updated

    @staticmethod
    def can_repair(certificate: CertificateReport) -> bool:
        """Whether any ControlSpec adjustment can plausibly fix this rejection."""
        failures_text = " ".join(str(f) for f in certificate.failures).lower()
        if (
            certificate.kappa > 1.0
            or certificate.rho < 0.90
            or "regret" in failures_text
            or "tier_mask" in failures_text
            or "residency" in failures_text
            or "shield" in failures_text
        ):
            return True
        if certificate.shield_yield < 0.95 and (
            "placement range" not in failures_text
            and "placement separability" not in failures_text
        ):
            return True
        return False

    @property
    def proposals(self) -> int:
        return self._proposals
