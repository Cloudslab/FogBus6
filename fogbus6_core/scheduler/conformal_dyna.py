"""Conformal gating of Dyna-style synthetic rollouts.

Darpan's twin exists to manufacture training experience faster than the physics
allows. That is also how a model-based learner quietly destroys itself: once
synthetic rollouts outnumber real ones, the policy optimises the twin's
idiosyncrasies, and the twin is fitted to a subsystem whose error grows exactly
where the policy is exploring.

The gate here is deliberately simple and conservative, and it is expressed in the
units the experiment cares about. A rollout is admitted only when the twin's
split-conformal error bound — a distribution-free quantile of the recent
absolute twin-vs-physical residuals — is small relative to the decision the
rollout is meant to inform:

    admit  iff  q_hat(alpha) <= margin_ratio * delta_hat

where ``delta_hat`` is the estimated placement range. The intuition is that a
twin whose error is comparable to the spread it is trying to resolve cannot teach
anything about that spread, no matter how accurate it looks in absolute terms.
Expressing the threshold against ``delta_hat`` rather than a fixed millisecond
budget is what makes the gate transfer across workloads: a 0.3 ms twin error is
excellent when the placement range is 100 ms and useless when it is 0.3 ms.

Two refusals are deliberate:

* **during warm-up, nothing is admitted.** ``q_hat`` is ``None`` until enough
  residuals exist to make a quantile meaningful, and treating that as "admit"
  would let the least-calibrated twin contribute the most experience.
* **an unknown ``delta_hat`` admits nothing.** If the certificate could not
  bound the placement range, there is no scale against which to judge the twin.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from ..twin.calibrator import ConformalCalibrator, TwinCalibrator

__all__ = ["GateDecision", "ConformalDynaGate"]


@dataclass(frozen=True, slots=True)
class GateDecision:
    """Whether one synthetic rollout may enter the replay buffer."""

    admitted: bool
    reason: str
    quantile_ms: float | None = None
    threshold_ms: float | None = None
    delta_hat_ms: float | None = None
    residuals: int = 0
    detail: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "admitted": self.admitted,
            "reason": self.reason,
            "quantile_ms": self.quantile_ms,
            "threshold_ms": self.threshold_ms,
            "delta_hat_ms": self.delta_hat_ms,
            "residuals": self.residuals,
            "detail": dict(self.detail),
        }


class ConformalDynaGate:
    """Admit synthetic rollouts only while the twin is accurate enough to teach."""

    def __init__(
        self,
        conformal: ConformalCalibrator,
        *,
        alpha: float = 0.1,
        margin_ratio: float = 0.25,
    ) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
        if not 0.0 < margin_ratio <= 1.0:
            raise ValueError(f"margin_ratio must lie in (0, 1], got {margin_ratio}")
        self._conformal = conformal
        self._alpha = float(alpha)
        self._margin_ratio = float(margin_ratio)
        self._admitted = 0
        self._rejected = 0

    # -- inspection --------------------------------------------------------

    @property
    def alpha(self) -> float:
        return self._alpha

    @property
    def margin_ratio(self) -> float:
        return self._margin_ratio

    @property
    def admitted(self) -> int:
        return self._admitted

    @property
    def rejected(self) -> int:
        return self._rejected

    # -- feedback ----------------------------------------------------------

    def observe(self, predicted_ms: float, measured_ms: float) -> None:
        """Record one real twin-vs-physical residual.

        Only *real* episodes may be observed: feeding a synthetic rollout's own
        prediction back as if it were a measurement makes the twin's error
        estimate collapse toward zero and the gate admit everything.
        """
        self._conformal.observe(predicted_ms, measured_ms)

    # -- the gate ----------------------------------------------------------

    def decide(self, delta_hat_ms: float | None) -> GateDecision:
        """Decide whether the next synthetic rollout may be admitted.

        Refusals are explicit for every non-finite input. ``inf`` is not a scale:
        an unbounded placement range and an infinite placement range are both
        "there is no finite effect size to judge the twin against", and
        ``inf <= inf`` would otherwise read as *admissible* — the least
        conservative answer for the most uncertain input. ``nan`` fails every
        comparison too, so it is refused for the same reason the warm-up case is.
        """
        quantile = self._conformal.conformal_quantile(self._alpha)
        residuals = len(self._conformal.residuals)

        if delta_hat_ms is None:
            self._rejected += 1
            return GateDecision(
                admitted=False,
                reason=(
                    "placement range is unbounded, so there is no scale against "
                    "which to judge the twin"
                ),
                quantile_ms=quantile,
                delta_hat_ms=None,
                residuals=residuals,
            )

        if isinstance(delta_hat_ms, bool) or not isinstance(
            delta_hat_ms, (int, float)
        ):
            self._rejected += 1
            return GateDecision(
                admitted=False,
                reason=(
                    f"placement range {delta_hat_ms!r} is not a number, so there "
                    "is no scale against which to judge the twin"
                ),
                quantile_ms=quantile,
                delta_hat_ms=None,
                residuals=residuals,
            )
        scale = float(delta_hat_ms)
        if not math.isfinite(scale):
            self._rejected += 1
            return GateDecision(
                admitted=False,
                reason=(
                    f"placement range {scale!r} is not a finite number of "
                    "milliseconds, so there is no scale against which to judge "
                    "the twin"
                ),
                quantile_ms=quantile,
                delta_hat_ms=None,
                residuals=residuals,
            )

        if quantile is None:
            self._rejected += 1
            return GateDecision(
                admitted=False,
                reason=(
                    f"twin is still warming up ({residuals} real residual(s)); "
                    "no conformal bound yet"
                ),
                quantile_ms=None,
                delta_hat_ms=scale,
                residuals=residuals,
            )

        if scale <= 0.0:
            self._rejected += 1
            return GateDecision(
                admitted=False,
                reason=(
                    f"placement range {scale:.4g} ms is non-positive; "
                    "no predicted distributed advantage to justify twin rollouts"
                ),
                quantile_ms=float(quantile),
                delta_hat_ms=scale,
                residuals=residuals,
            )

        if not math.isfinite(float(quantile)):
            self._rejected += 1
            return GateDecision(
                admitted=False,
                reason=(
                    f"conformal bound {quantile!r} ms is not finite, so it cannot "
                    "be compared with a finite placement range"
                ),
                quantile_ms=None,
                delta_hat_ms=scale,
                residuals=residuals,
            )

        threshold = self._margin_ratio * scale
        admitted = float(quantile) <= threshold
        if admitted:
            self._admitted += 1
        else:
            self._rejected += 1
        return GateDecision(
            admitted=admitted,
            reason=(
                f"twin error bound {float(quantile):.4g} ms "
                f"{'is within' if admitted else 'exceeds'} "
                f"{self._margin_ratio:.2g} x placement range "
                f"({threshold:.4g} ms)"
            ),
            quantile_ms=float(quantile),
            threshold_ms=float(threshold),
            delta_hat_ms=scale,
            residuals=residuals,
        )

    @classmethod
    def from_calibrator(
        cls,
        calibrator: TwinCalibrator,
        *,
        alpha: float = 0.1,
        margin_ratio: float = 0.25,
    ) -> ConformalDynaGate:
        """Build a gate over a calibrator's own conformal window."""
        return cls(calibrator.conformal, alpha=alpha, margin_ratio=margin_ratio)

    def admit(self, delta_hat_ms: float | None) -> bool:
        """Convenience predicate for the replay-buffer writer."""
        return self.decide(delta_hat_ms).admitted
