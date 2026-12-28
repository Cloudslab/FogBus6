"""The certificate-guided propose / certify / repair loop.

This is the "verify" half of the plug-and-verify contract, and it is the same
code for every kind of advisor: an LLM, a symbolic tuner, a human operator. The
loop's guarantees are deliberately narrow and therefore checkable:

1. **Nothing uncertified is ever returned as usable.** The only way to obtain a
   specification from this module is a certificate that passed. There is no
   ``force``, no ``best_effort``, and no exception that quietly yields the last
   proposal anyway.
2. **Bounded effort.** At most ``max_rounds`` proposals are certified. When they
   are exhausted the loop reports failure with the full certificate history, so
   the caller can log why and fall back to a safe default rather than guess.
3. **The repairer sees the failure.** Every ``repair_spec`` call carries the
   rejected specification and the certificate that rejected it, because the
   useful part of a rejection is the diagnosis, not the verdict.
4. **Cost is measurable.** Each certification is timed, which is what lets the
   paper claim a repair loop completes in milliseconds.

The certifier is injected rather than imported. That keeps this module testable
with a stub and, more importantly, keeps the definition of "certified" in one
place — `fogbus6_core.pramana` — instead of duplicated here.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from ..contracts import CertificateReport, ControlSpec, TwinSnapshot
from .plugin import AdvisorCallError, SpecAdvisorPlugin, check_spec_plugin

__all__ = [
    "Certifier",
    "RepairAttempt",
    "VerificationOutcome",
    "VerifierLoop",
    "CertificatePolicy",
]


#: A certifier maps a candidate specification and the snapshot it will run
#: against to a certificate. `fogbus6_core.pramana.certificate.certify` is the
#: production implementation; tests inject stubs.
Certifier = Callable[[ControlSpec, TwinSnapshot], CertificateReport]


@dataclass(frozen=True, slots=True)
class CertificatePolicy:
    """The acceptance thresholds, in one place so they cannot drift.

    The defaults match the paper's online/offline acceptance criteria: shaping
    dominance ``kappa <= 1``, ordinal alignment ``rho >= 0.90``, placement
    range separability ``require_separable = True``, and strict shield
    feasibility yield ``shield_yield_min = 0.0`` (recorded as diagnostic
    context unless an opt-in floor is specified).
    """

    kappa_max: float = 1.0
    rho_min: float = 0.90
    #: Opt-in, and 0.0 by default. The blueprint proposes 0.95, but no rule it
    #: defines reaches it on three or more actors: the raw CoV bound is
    #: unsatisfiable in [0, 1], the capacity bound never fires while the
    #: accounting window dwarfs a task's demand, and the normalised rule binds
    #: only from the second placement step. A threshold belongs in the experiment,
    #: taken from the measured distribution, not in a default.
    shield_yield_min: float = 0.0
    require_separable: bool = True

    def __post_init__(self) -> None:
        if self.kappa_max <= 0:
            raise ValueError("kappa_max must be positive")
        if not 0.0 <= self.rho_min <= 1.0:
            raise ValueError("rho_min must lie in [0, 1]")
        if not 0.0 <= self.shield_yield_min <= 1.0:
            raise ValueError("shield_yield_min must lie in [0, 1]")

    def violations(self, report: CertificateReport) -> list[str]:
        """Which conditions a report fails, in a stable order."""
        failures: list[str] = []
        if report.kappa > self.kappa_max:
            failures.append(
                f"kappa {report.kappa:.4g} exceeds {self.kappa_max:.4g} "
                "(the objective is shaping-dominated)"
            )
        if report.rho < self.rho_min:
            failures.append(
                f"rho {report.rho:.4g} is below {self.rho_min:.4g} "
                "(reward and objective disagree on the ranking)"
            )
        if report.shield_yield < self.shield_yield_min:
            failures.append(
                f"shield yield {report.shield_yield:.4g} is below "
                f"{self.shield_yield_min:.4g} (the constraint set is usually empty)"
            )
        if self.require_separable and not report.separable:
            failures.append(
                f"placement range [{report.delta_lower_ms:.4g}, "
                f"{report.delta_upper_ms:.4g}] ms does not clear the detection "
                f"floor {report.mdd_ms:.4g} ms"
            )
        if not report.passed:
            for failure in report.failures:
                if failure not in failures:
                    failures.append(failure)
            if not failures:
                failures.append("certificate report marked passed=False")
        return failures

    def accepts(self, report: CertificateReport) -> bool:
        return not self.violations(report)


@dataclass(frozen=True, slots=True)
class RepairAttempt:
    """One round of the loop, recorded for the provenance trail."""

    iteration: int
    spec: ControlSpec
    report: CertificateReport
    elapsed_ms: float

    @property
    def accepted(self) -> bool:
        return self.report.passed

    def to_dict(self) -> dict[str, Any]:
        return {
            "iteration": self.iteration,
            "spec": self.spec.to_dict(),
            "report": self.report.to_dict(),
            "elapsed_ms": self.elapsed_ms,
            "accepted": self.accepted,
        }


@dataclass(frozen=True, slots=True)
class VerificationOutcome:
    """The result of running the loop.

    ``spec`` is non-``None`` if and only if ``accepted`` is true. Callers that
    ignore ``accepted`` and use ``spec`` anyway get ``None`` and a crash, which
    is the intended failure mode.

    ``failure`` is ``None`` for an ordinary outcome (accepted, declined or
    exhausted) and a structured record when an advisor *call* failed — the
    transport was lost or the reply was unreadable. A failed call is not a
    decline: the advisor never made a decision, so the intent cannot be counted
    as a refusal. ``reason`` still starts with ``"advisor declined"`` for a
    decline and with ``"advisor transport failure"`` / ``"advisor reply
    rejected"`` for a call failure, so a caller that only has the string can
    still tell them apart.
    """

    accepted: bool
    spec: ControlSpec | None
    attempts: tuple[RepairAttempt, ...] = ()
    reason: str = ""
    failure: Mapping[str, Any] | None = None

    @property
    def rounds(self) -> int:
        return len(self.attempts)

    @property
    def total_elapsed_ms(self) -> float:
        return sum(attempt.elapsed_ms for attempt in self.attempts)

    @property
    def max_elapsed_ms(self) -> float:
        return max((attempt.elapsed_ms for attempt in self.attempts), default=0.0)

    @property
    def call_failed(self) -> bool:
        """True when this outcome is a lost/unreadable call, not a decision."""
        return self.failure is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "reason": self.reason,
            "rounds": self.rounds,
            "total_elapsed_ms": self.total_elapsed_ms,
            "max_elapsed_ms": self.max_elapsed_ms,
            "spec_id": None if self.spec is None else self.spec.spec_id,
            "failure": None if self.failure is None else dict(self.failure),
            "attempts": [attempt.to_dict() for attempt in self.attempts],
        }


class VerifierLoop:
    """Propose, certify, repair, or refuse.

    Usage::

        loop = VerifierLoop(certify, policy=CertificatePolicy())
        outcome = loop.run(advisor, context="reduce tail latency", snapshot=snap)
        if not outcome.accepted:
            ...  # fall back to the safe default; never use a rejected spec
    """

    def __init__(
        self,
        certifier: Certifier,
        *,
        policy: CertificatePolicy | None = None,
        max_rounds: int = 3,
    ) -> None:
        if max_rounds < 1:
            raise ValueError("max_rounds must be at least 1")
        if not callable(certifier):
            raise TypeError("certifier must be callable")
        self._certifier = certifier
        self._policy = policy or CertificatePolicy()
        self._max_rounds = int(max_rounds)

    # -- inspection ------------------------------------------------------

    @property
    def policy(self) -> CertificatePolicy:
        return self._policy

    @property
    def max_rounds(self) -> int:
        return self._max_rounds

    # -- the loop --------------------------------------------------------

    def certify_once(
        self, candidate: ControlSpec, snapshot: TwinSnapshot
    ) -> tuple[CertificateReport, float]:
        """Certify one candidate, timing the check. Returns (report, elapsed_ms)."""
        started = perf_counter()
        report = self._certifier(candidate, snapshot)
        elapsed_ms = (perf_counter() - started) * 1000.0
        if not isinstance(report, CertificateReport):
            raise TypeError(
                "certifier must return a CertificateReport, got "
                f"{type(report).__name__}"
            )
        return report, elapsed_ms

    def _effective(
        self, report: CertificateReport, candidate: ControlSpec
    ) -> CertificateReport:
        """Recompute the verdict against the loop's own acceptance policy.

        A certifier may be lenient, or may be configured for a different
        threshold set. The loop does not trust the ``passed`` flag it receives:
        it applies :class:`CertificatePolicy` itself, so a mismatch between the
        two can only ever make acceptance *harder*, never easier.
        """
        violations = self._policy.violations(report)
        if report.passed and not violations:
            return report
        merged = tuple(violations) + tuple(
            failure for failure in report.failures if failure not in violations
        )
        from dataclasses import replace

        return replace(report, passed=False, failures=merged or ("uncertified",))

    def run(
        self,
        advisor: SpecAdvisorPlugin,
        context: str,
        snapshot: TwinSnapshot,
    ) -> VerificationOutcome:
        """Run propose/certify/repair against one snapshot."""
        check_spec_plugin(advisor)

        attempts: list[RepairAttempt] = []
        try:
            candidate = advisor.propose_spec(context, snapshot)
        except AdvisorCallError as error:
            return self._call_failure(error, attempts=(), phase="proposal")
        if candidate is None:
            return VerificationOutcome(
                accepted=False,
                spec=None,
                attempts=(),
                reason="advisor declined to propose a specification",
            )

        for iteration in range(self._max_rounds):
            report, elapsed_ms = self.certify_once(candidate, snapshot)
            effective = self._effective(report, candidate)
            attempts.append(
                RepairAttempt(
                    iteration=iteration,
                    spec=candidate,
                    report=effective,
                    elapsed_ms=elapsed_ms,
                )
            )
            if effective.passed:
                return VerificationOutcome(
                    accepted=True,
                    spec=candidate,
                    attempts=tuple(attempts),
                    reason=f"certified after {iteration + 1} round(s)",
                )

            if iteration == self._max_rounds - 1:
                break
            try:
                repaired = advisor.repair_spec(candidate, effective, iteration)
            except AdvisorCallError as error:
                return self._call_failure(
                    error, attempts=tuple(attempts), phase="repair"
                )
            if repaired is None:
                return VerificationOutcome(
                    accepted=False,
                    spec=None,
                    attempts=tuple(attempts),
                    reason=(
                        f"advisor could not repair the specification after "
                        f"{iteration + 1} round(s)"
                    ),
                )
            candidate = repaired

        return VerificationOutcome(
            accepted=False,
            spec=None,
            attempts=tuple(attempts),
            reason=(
                f"no certified specification after {len(attempts)} round(s); "
                "last failures: " + "; ".join(attempts[-1].report.failures)
            ),
        )

    def _call_failure(
        self,
        error: AdvisorCallError,
        *,
        attempts: tuple[RepairAttempt, ...],
        phase: str,
    ) -> VerificationOutcome:
        """A failed call: no decision was made, so the loop made none either.

        The exception is retained in the outcome (``failure``) instead of being
        flattened into a ``None`` that reads as a decline. That is the whole
        difference between "the model refused" and "the model was never asked".
        """
        failure = dict(error.to_dict())
        failure["phase"] = phase
        return VerificationOutcome(
            accepted=False,
            spec=None,
            attempts=attempts,
            reason=f"advisor {error.failure_kind.replace('_', ' ')}: {error}",
            failure=failure,
        )

    def run_to_history(
        self,
        advisor: SpecAdvisorPlugin,
        context: str,
        snapshot: TwinSnapshot,
    ) -> dict[str, Any]:
        """Convenience wrapper returning the JSON form, for experiment records."""
        return self.run(advisor, context, snapshot).to_dict()
