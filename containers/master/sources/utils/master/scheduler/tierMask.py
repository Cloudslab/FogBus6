"""Residency masks for the live schedulers: the twin's ``feasible_hosts``, live.

Supports qualified task names (``W3_ingest_vitals``, ``S36_client_a``, ``A01_t1``),
numeric aliases (``S36_client_0``, ``client_0``, ``S33_branch_0``), unqualified
stage names (``ingest_vitals``, ``client_a``, ``t1``) without false digit-prefix
collisions (``t1`` never matches ``A01_t10``), class prefixes (``camera``),
explicit workload task-class names (``phi_raw``, ``entry_sensor``, ``raw_video``),
and ``Fused*`` stage-mask intersections across ``stageTaskNames``.
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

#: The mask shape: task class -> tiers the class may execute on.
TierMask = dict[str, tuple[str, ...]]

_SHORT_STAGE_TOKEN_RE = re.compile(r"^[a-z]+\d+$")

#: Qualified bare live task name (lower-case) -> canonical WorkloadSpec task class.
KNOWN_STAGE_CLASSES: dict[str, str] = {
    'a01_t1': 'entry_sensor',
    'a01_t2': 'compute',
    'a01_t3': 'compute',
    'a01_t4': 'compute',
    'a01_t5': 'compute',
    'a01_t6': 'compute',
    'a02_t1': 'compute',
    'a02_t2': 'compute',
    'a02_t3': 'compute',
    'a02_t4': 'compute',
    'a02_t5': 'compute',
    'a03_t1': 'entry_sensor',
    'a03_t2': 'entry_sensor',
    'a03_t3': 'compute',
    'a03_t4': 'compute',
    'a03_t5': 'compute',
    'a04_t1': 'compute',
    'a04_t2': 'compute',
    'a04_t3': 'compute',
    'a04_t4': 'compute',
    'a04_t5': 'compute',
    'a05_t1': 'entry_sensor',
    'a05_t2': 'entry_sensor',
    'a05_t3': 'compute',
    'a05_t4': 'compute',
    'a05_t5': 'compute',
    'a06_t1': 'compute',
    'a06_t2': 'compute',
    'a06_t3': 'compute',
    'a06_t4': 'compute',
    'a06_t5': 'compute',
    'a06_t6': 'compute',
    'a06_t7': 'compute',
    'a06_t8': 'compute',
    'a07_t1': 'entry_sensor',
    'a07_t2': 'compute',
    'a07_t3': 'compute',
    'a07_t4': 'compute',
    'a07_t5': 'compute',
    'a07_t6': 'compute',
    'a07_t7': 'compute',
    'a07_t8': 'compute',
    'a08_t1': 'compute',
    'a08_t2': 'compute',
    'a08_t3': 'compute',
    'a08_t4': 'compute',
    'a08_t5': 'compute',
    'a08_t6': 'compute',
    'a08_t7': 'compute',
    'a09_t1': 'entry_sensor',
    'a09_t10': 'compute',
    'a09_t2': 'entry_sensor',
    'a09_t3': 'entry_sensor',
    'a09_t4': 'compute',
    'a09_t5': 'compute',
    'a09_t6': 'compute',
    'a09_t7': 'compute',
    'a09_t8': 'compute',
    'a09_t9': 'compute',
    'a10_t1': 'compute',
    'a10_t2': 'compute',
    'a10_t3': 'compute',
    'a10_t4': 'compute',
    'a10_t5': 'compute',
    'a10_t6': 'compute',
    'a10_t7': 'compute',
    'a11_t1': 'entry_sensor',
    'a11_t10': 'compute',
    'a11_t2': 'compute',
    'a11_t3': 'compute',
    'a11_t4': 'compute',
    'a11_t5': 'compute',
    'a11_t6': 'compute',
    'a11_t7': 'compute',
    'a11_t8': 'compute',
    'a11_t9': 'compute',
    'a12_t1': 'compute',
    'a12_t2': 'compute',
    'a12_t3': 'compute',
    'a12_t4': 'compute',
    'a12_t5': 'compute',
    'a12_t6': 'compute',
    'a12_t7': 'compute',
    'a12_t8': 'compute',
    'a12_t9': 'compute',
    'a13_t1': 'entry_sensor',
    'a13_t10': 'compute',
    'a13_t11': 'compute',
    'a13_t12': 'compute',
    'a13_t2': 'entry_sensor',
    'a13_t3': 'entry_sensor',
    'a13_t4': 'compute',
    'a13_t5': 'compute',
    'a13_t6': 'compute',
    'a13_t7': 'compute',
    'a13_t8': 'compute',
    'a13_t9': 'compute',
    'a14_t1': 'compute',
    'a14_t10': 'compute',
    'a14_t11': 'compute',
    'a14_t12': 'compute',
    'a14_t13': 'compute',
    'a14_t14': 'compute',
    'a14_t2': 'compute',
    'a14_t3': 'compute',
    'a14_t4': 'compute',
    'a14_t5': 'compute',
    'a14_t6': 'compute',
    'a14_t7': 'compute',
    'a14_t8': 'compute',
    'a14_t9': 'compute',
    'a15_t1': 'entry_sensor',
    'a15_t2': 'entry_sensor',
    'a15_t3': 'entry_sensor',
    'a15_t4': 'entry_sensor',
    'a15_t5': 'entry_sensor',
    'a15_t6': 'compute',
    'a15_t7': 'compute',
    'a15_t8': 'compute',
    'a15_t9': 'compute',
    'a16_t1': 'compute',
    'a16_t10': 'compute',
    'a16_t11': 'compute',
    'a16_t12': 'compute',
    'a16_t13': 'compute',
    'a16_t14': 'compute',
    'a16_t15': 'compute',
    'a16_t16': 'compute',
    'a16_t2': 'compute',
    'a16_t3': 'compute',
    'a16_t4': 'compute',
    'a16_t5': 'compute',
    'a16_t6': 'compute',
    'a16_t7': 'compute',
    'a16_t8': 'compute',
    'a16_t9': 'compute',
    'a17_t1': 'entry_sensor',
    'a17_t10': 'compute',
    'a17_t11': 'compute',
    'a17_t12': 'compute',
    'a17_t13': 'compute',
    'a17_t14': 'compute',
    'a17_t15': 'compute',
    'a17_t16': 'compute',
    'a17_t17': 'compute',
    'a17_t18': 'compute',
    'a17_t2': 'entry_sensor',
    'a17_t3': 'entry_sensor',
    'a17_t4': 'entry_sensor',
    'a17_t5': 'entry_sensor',
    'a17_t6': 'entry_sensor',
    'a17_t7': 'compute',
    'a17_t8': 'compute',
    'a17_t9': 'compute',
    'a18_t1': 'compute',
    'a18_t10': 'compute',
    'a18_t11': 'compute',
    'a18_t12': 'compute',
    'a18_t13': 'compute',
    'a18_t14': 'compute',
    'a18_t15': 'compute',
    'a18_t2': 'compute',
    'a18_t3': 'compute',
    'a18_t4': 'compute',
    'a18_t5': 'compute',
    'a18_t6': 'compute',
    'a18_t7': 'compute',
    'a18_t8': 'compute',
    'a18_t9': 'compute',
    'a19_t1': 'entry_sensor',
    'a19_t10': 'entry_sensor',
    'a19_t11': 'compute',
    'a19_t12': 'compute',
    'a19_t13': 'compute',
    'a19_t14': 'compute',
    'a19_t15': 'compute',
    'a19_t16': 'compute',
    'a19_t17': 'compute',
    'a19_t18': 'compute',
    'a19_t2': 'entry_sensor',
    'a19_t3': 'entry_sensor',
    'a19_t4': 'entry_sensor',
    'a19_t5': 'entry_sensor',
    'a19_t6': 'entry_sensor',
    'a19_t7': 'entry_sensor',
    'a19_t8': 'entry_sensor',
    'a19_t9': 'entry_sensor',
    'a20_t1': 'compute',
    'a20_t10': 'compute',
    'a20_t11': 'compute',
    'a20_t12': 'compute',
    'a20_t13': 'compute',
    'a20_t14': 'compute',
    'a20_t15': 'compute',
    'a20_t16': 'compute',
    'a20_t2': 'compute',
    'a20_t3': 'compute',
    'a20_t4': 'compute',
    'a20_t5': 'compute',
    'a20_t6': 'compute',
    'a20_t7': 'compute',
    'a20_t8': 'compute',
    'a20_t9': 'compute',
    'naiveformula0': 'telemetry',
    'naiveformula1': 'telemetry',
    'naiveformula2': 'telemetry',
    'naiveformula3': 'telemetry',
    's09_capture': 'raw_frame',
    's09_demosaic': 'raw_frame',
    's09_denoise': 'raw_frame',
    's09_encode': 'processed',
    's09_store': 'processed',
    's09_tone_map': 'processed',
    's10_cross': 'derived',
    's10_decode': 'derived',
    's10_encode': 'raw_sensor',
    's10_infer': 'derived',
    's10_ingest': 'raw_sensor',
    's15_ack': 'frame',
    's15_encode': 'session',
    's15_input': 'session',
    's15_packetise': 'frame',
    's15_render': 'session',
    's15_stream': 'frame',
    's19_digest': 'public',
    's19_filter': 'public',
    's19_ingest': 'public',
    's19_parse': 'public',
    's19_seal': 'public',
    's33_branch_a': 'public',
    's33_branch_b': 'public',
    's33_branch_c': 'public',
    's33_branch_d': 'public',
    's33_branch_e': 'public',
    's33_branch_f': 'public',
    's33_branch_g': 'public',
    's33_branch_h': 'public',
    's36_aggregate': 'model',
    's36_client_a': 'client_update',
    's36_client_b': 'client_update',
    's36_client_c': 'client_update',
    's36_client_d': 'client_update',
    's36_client_e': 'client_update',
    's36_client_f': 'client_update',
    's36_publish': 'model',
    's41_alert': 'alert',
    's41_classify': 'phi',
    's41_features': 'phi',
    's41_filter': 'phi',
    's41_read': 'phi',
    's41_summarize': 'phi',
    's46_capture_tile': 'raw_imagery',
    's46_geotag': 'raw_imagery',
    's46_index': 'product',
    's46_orthomosaic': 'processed',
    's46_publish': 'product',
    's46_stitch': 'processed',
    's47_dispatch': 'control',
    's47_plan': 'control',
    's47_predict': 'roadside',
    's47_schedule': 'roadside',
    's47_sense': 'roadside',
    's50_decode_frame': 'raw_video',
    's50_emit_alert': 'alert',
    's50_letterbox_blob': 'raw_video',
    's50_nms_associate': 'features',
    's50_onnx_infer': 'features',
    's51_arrhythmia_score': 'phi',
    's51_bandpass_qrs': 'phi',
    's51_clinical_alert': 'alert',
    's51_decode_mit212': 'phi',
    's51_hrv_morphology': 'phi',
    's51_rpeak_segment': 'phi',
    'surveillancealert': 'alert',
    'surveillancecapture': 'raw_video',
    'surveillanceclassify': 'derived_video',
    'surveillancedetect': 'raw_video',
    'surveillancedownscale': 'raw_video',
    'surveillancemotiongate': 'raw_video',
    'surveillancenms': 'raw_video',
    'surveillancescenestats': 'raw_video',
    'surveillancetrack': 'derived_video',
    'w2_alert_dispatch': 'dispatch',
    'w2_frame_decode': 'perception',
    'w2_object_detect': 'perception',
    'w2_ocr_infer': 'perception',
    'w2_result_fusion': 'fusion',
    'w2_video_ingest': 'ingest',
    'w3_deidentify_phi': 'phi_derived',
    'w3_ingest_vitals': 'phi_raw',
    'w3_lab_risk_score': 'phi_derived',
    'w3_parse_imaging': 'phi_raw',
    'w3_parse_labs': 'phi_raw',
    'w3_parse_vitals': 'phi_raw',
    'w3_stream_aggregate': 'deidentified',
    'w3_vitals_anomaly': 'phi_derived',
}


def _bare_lower(taskName: str) -> str:
    lowered = str(taskName).strip().lower()
    head, dash, _tail = lowered.partition("-")
    return head if dash else lowered


def _numeric_aliases(bare: str) -> list[str]:
    """Generate 0-indexed <-> letter-indexed aliases for client_a..f / branch_a..h."""
    out = []
    for token_prefix, letters in (("client_", "abcdef"), ("branch_", "abcdefgh")):
        idx = bare.find(token_prefix)
        if idx == -1:
            continue
        head = bare[: idx + len(token_prefix)]
        suffix = bare[idx + len(token_prefix) :]
        if len(suffix) == 1 and suffix in letters:
            out.append(f"{head}{letters.index(suffix)}")
        elif suffix.isdigit():
            pos = int(suffix)
            if 0 <= pos < len(letters):
                out.append(f"{head}{letters[pos]}")
    return out


def _key_matches_target(key: str, target: str) -> bool:
    """Return True if ``key`` matches ``target`` without digit-run prefix collisions."""
    if not key:
        return False
    if key == "*":
        return True
    if key == target:
        return True
    requires_token_start = bool(_SHORT_STAGE_TOKEN_RE.match(key))
    key_ends_digit = key[-1].isdigit()
    start = 0
    klen = len(key)
    tlen = len(target)
    while True:
        pos = target.find(key, start)
        if pos == -1:
            return False
        end = pos + klen
        # Never let a key ending in a digit match a longer multi-digit number
        # (e.g. "t1" must not match "a01_t10").
        if key_ends_digit and end < tlen and target[end].isdigit():
            start = pos + 1
            continue
        # Short numbered stage keys like "t1" must sit on a token boundary
        # (start of string, '_' or '-') so "t1" cannot match "alert1" or "part1".
        if requires_token_start and pos > 0 and target[pos - 1] not in ("_", "-"):
            start = pos + 1
            continue
        return True


class MaskUnsatisfiableError(RuntimeError):
    """A residency mask admits no registered actor, so nothing can be placed."""

    def __init__(
            self,
            taskName: str,
            tiers: tuple[str, ...],
            registered: tuple[str, ...]):
        self.taskName = taskName
        self.tiers = tuple(tiers)
        self.registered = tuple(registered)
        super().__init__(
            "residency mask admits no actor for task {!r}: the class permits "
            "tiers {} and the deployment registered {}; the request is refused "
            "rather than scheduled outside the mask".format(
                taskName, list(self.tiers),
                list(self.registered) or ["no labelled actor"]))


def normaliseMask(mask: TierMask | None) -> TierMask:
    """Lower-case a mask's keys and tiers; ``None`` and ``{}`` mean mask-free."""
    if not mask:
        return {}
    normalised: TierMask = {}
    for key, tiers in dict(mask).items():
        if isinstance(tiers, str):
            tiers = [tiers]
        normalised[str(key).strip().lower()] = tuple(
            str(tier).strip().lower() for tier in tiers)
    return normalised


def taskClass(taskName: str, mask: TierMask) -> str | None:
    """The mask key matching ``taskName`` (or its canonical stage class), longest first."""
    if not mask:
        return None
    lowered = str(taskName).strip().lower()
    bare = _bare_lower(lowered)
    targets = [lowered]
    if bare != lowered:
        targets.append(bare)
    for alias in _numeric_aliases(bare):
        if alias not in targets:
            targets.append(alias)

    non_wildcard = [
        key for key in mask
        if key and key != "*" and any(_key_matches_target(key, t) for t in targets)
    ]
    if non_wildcard:
        return max(non_wildcard, key=len)

    # Check canonical WorkloadSpec task_classes for bare task name (or alias).
    for candidate in (bare, *_numeric_aliases(bare)):
        canonical_cls = KNOWN_STAGE_CLASSES.get(candidate)
        if canonical_cls and canonical_cls in mask:
            return canonical_cls

    if "*" in mask:
        return "*"
    return None


def allowedTiers(taskName: str, mask: TierMask) -> tuple[str, ...] | None:
    """The tiers ``taskName`` may run on, or ``None`` when it is unconstrained."""
    cls = taskClass(taskName, mask)
    if cls is None:
        return None
    return mask[cls]


def actorTier(actor) -> str | None:
    """An actor's tier, lower-cased, or ``None`` when it did not report one."""
    tier = getattr(actor, "tier", None)
    if not tier:
        return None
    return str(tier).strip().lower()


def registeredTiers(allActors: list) -> tuple[str, ...]:
    """The sorted tiers the deployment reported, for an error message."""
    return tuple(sorted({actorTier(actor) or "unlabelled" for actor in allActors}))


def allowedIndices(allActors: list, taskName: str, mask: TierMask) -> list[int]:
    """Indices of the actors ``taskName`` may use, in registration order."""
    every = list(range(len(allActors)))
    tiers = allowedTiers(taskName, normaliseMask(mask))
    if tiers is None:
        return every
    allowed = [
        index for index, actor in enumerate(allActors)
        if actorTier(actor) in tiers
    ]
    if allowed:
        return allowed
    logger.error(
        "residency mask has no candidate for task %s (allowed tiers %s; "
        "registered tiers %s); refusing the placement",
        taskName, list(tiers), list(registeredTiers(allActors)))
    raise MaskUnsatisfiableError(taskName, tiers, registeredTiers(allActors))


def fusedAllowedIndices(
        allActors: list, taskNames: list[str], mask: TierMask) -> list[int]:
    """Indices admissible for a fused placement: the intersection over stages."""
    every = list(range(len(allActors)))
    normalised = normaliseMask(mask)
    if not normalised or not taskNames:
        return every
    candidates = set(every)
    for taskName in taskNames:
        candidates &= set(allowedIndices(allActors, taskName, normalised))
        if not candidates:
            logger.error(
                "residency mask admits no single actor for every stage of a "
                "fused request (%s); refusing the placement",
                list(taskNames))
            raise MaskUnsatisfiableError(
                "fused: " + ", ".join(str(name) for name in taskNames),
                tuple(sorted(normalised)), registeredTiers(allActors))
    return sorted(candidates)


def placementIndices(
        allActors: list,
        taskName: str,
        mask: TierMask,
        stageTaskNames: list[str] | tuple[str, ...] = ()) -> list[int]:
    """The actors a placement for ``taskName`` may use, fused or not."""
    if stageTaskNames:
        return fusedAllowedIndices(allActors, list(stageTaskNames), mask)
    return allowedIndices(allActors, taskName, mask)
