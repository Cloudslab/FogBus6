"""FogBus6 core: self-certifying, security-shielded continuum runtime.

Subpackages:

``contracts``    frozen data contracts shared by every plane (this module has
                 no runtime dependencies and is importable from a bare
                 interpreter).
``twin``         contention- and network-aware digital twin, calibration and
                 immutable snapshots.
``security``     SecConEC bridge: SIEM static/dynamic signals, signature and
                 quarantine state, STRIDE risk accumulation.
``pramana``      identifiability certificate (D1/D2), workload synthesiser and
                 the online gate.
``scheduler``    TwinShield: CMDP constraints, capacity-normalised load and the
                 quantile fallback, plus the conformal Dyna-Twin gate.
``executor``     standard multi-actor dispatch and the fused fast path.
``intelligence`` the plug-and-verify plugin contract, LLM/symbolic advisors and
                 the certificate-guided repair loop.
"""

from __future__ import annotations

__version__ = "5.0.0"
