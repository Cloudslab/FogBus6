#!/usr/bin/env python3
"""Causal step-by-step zero-knowledge harness for multi-LLM repair.

Generates exact ``LLMSpecAdvisorPlugin`` prompts round by round so a live model
answers Round ``r`` before ``Pramana.certify`` evaluates Round ``r``, preventing
any lookahead while recording standard ``fogbus6-llm-cache/1`` transcripts with
per-call latency and byte/token telemetry.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, os.environ.get("FOGBUS6_ROOT", str(Path(__file__).resolve().parents[2])))

import e6_intelligence as e6  # noqa: E402
import e24_multi_llm_repair as e24  # noqa: E402

from fogbus6_core.continuum import (  # noqa: E402
    build_state,
    get_workload,
    make_snapshot,
)
from fogbus6_core.contracts import ControlSpec  # noqa: E402
from fogbus6_core.intelligence.llm_advisor import (  # noqa: E402
    CACHE_FORMAT,
    CONTROL_SPEC_SCHEMA,
    CachedLLMTracePlugin,
    _proposal_prompt,
    _repair_prompt,
    _reply_diagnostic_prompt,
    _system_prompt,
    reply_to_spec_fields,
)
from fogbus6_core.intelligence.verifier_loop import (  # noqa: E402
    CertificatePolicy,
    VerifierLoop,
)


def _bpe_est(text: str) -> tuple[int, int]:
    b = len(text.encode("utf-8"))
    return b, (max(1, int(math.ceil(b / 4.0))) if b else 0)


def _load_env(profile_path: str | None, shield_yield_min: float):
    profile = e24.load_continuum_profile(profile_path)
    workload = get_workload("W2")
    state = build_state(profile)
    snapshot = make_snapshot(state, snapshot_id=f"e24-{profile.name}")
    policy = CertificatePolicy(
        kappa_max=1.0,
        rho_min=0.90,
        shield_yield_min=float(shield_yield_min),
        require_separable=True,
    )
    certifier = e24.CachedCertifier(
        workload.graph,
        policy=policy,
        snapshot_id=snapshot.snapshot_id,
        placement_sample_limit=e24.PLACEMENT_SAMPLE_LIMIT,
        task_classes=getattr(workload, "task_classes", None),
    )
    loop = VerifierLoop(certifier, policy=policy, max_rounds=e24.MAX_ROUNDS)
    return profile, workload, snapshot, policy, certifier, loop


def cmd_init(args: argparse.Namespace) -> int:
    profile, _, snapshot, policy, _, _ = _load_env(args.profile, args.shield_yield_min)
    intents_state = {}
    for idx, intent in enumerate(e6.INTENTS, start=1):
        prompt = f"{_system_prompt()}\n\n{_proposal_prompt(intent['text'], snapshot)}"
        intents_state[intent["id"]] = {
            "ordinal": idx,
            "id": intent["id"],
            "text": intent["text"],
            "status": "pending",
            "round": 0,
            "kind": "proposal",
            "pending_prompt": prompt,
            "reply_repair_used": False,
            "exchanges": [],
            "attempts": [],
        }
    session = {
        "session_name": args.session,
        "model_label": args.label,
        "model_id": args.model_id,
        "provider_family": args.family,
        "profile_path": args.profile,
        "profile_name": profile.name,
        "shield_yield_min": float(policy.shield_yield_min),
        "current_round": 0,
        "intents": intents_state,
    }
    state_path = Path(args.state_dir) / f"{args.session}.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(session, indent=2))
    print(f"initialized {state_path} with {len(intents_state)} pending Round-0 prompts")
    return 0


def cmd_emit_prompt(args: argparse.Namespace) -> int:
    state_path = Path(args.state_dir) / f"{args.session}.json"
    session = json.loads(state_path.read_text())
    pending = [
        item for item in session["intents"].values()
        if item["status"] == "pending"
    ]
    pending.sort(key=lambda x: x["ordinal"])
    if not pending:
        print("NO_PENDING_PROMPTS")
        return 0
    packet = {
        "instruction": (
            "STRICT ZERO-TOOL BENCHMARK PROTOCOL: Do NOT call any tools, do NOT "
            "read any files, do NOT run shell commands, and do NOT inspect any "
            "workspace. Act purely as a stateless JSON completion endpoint at "
            "temperature=0. For every item in `prompts`, produce a single JSON "
            "ControlSpec object conforming strictly to `json_schema`. Output ONLY "
            "a single valid JSON object of the exact form "
            "{\"replies\": {\"<id>\": <ControlSpec JSON object>, ...}} in your "
            "first and only response, with no markdown prose outside JSON."
        ),
        "json_schema": CONTROL_SPEC_SCHEMA,
        "prompts": [
            {"id": item["id"], "prompt": item["pending_prompt"]}
            for item in pending
        ],
    }
    out_path = Path(args.out) if args.out else (
        Path(args.state_dir) / f"{args.session}_round{session['current_round']}_prompt.json"
    )
    out_path.write_text(json.dumps(packet, indent=2))
    print(f"wrote {out_path} ({len(pending)} active prompts for round {session['current_round']})")
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    state_path = Path(args.state_dir) / f"{args.session}.json"
    session = json.loads(state_path.read_text())
    _, _, snapshot, policy, certifier, loop = _load_env(
        session["profile_path"], session["shield_yield_min"]
    )
    raw_text = Path(args.replies).read_text().strip()
    if raw_text.startswith("```"):
        lines = raw_text.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        raw_text = "\n".join(lines).strip()
    doc = json.loads(raw_text)
    replies_map: Mapping[str, Any] = doc.get("replies", doc)

    pending = [
        item for item in session["intents"].values()
        if item["status"] == "pending"
    ]
    pending.sort(key=lambda x: x["ordinal"])
    per_call_ms = float(args.wall_ms) / max(1, len(pending))

    still_pending = 0
    certified_now = 0
    exhausted_now = 0
    for item in pending:
        iid = item["id"]
        if iid not in replies_map:
            raise SystemExit(f"missing reply for intent {iid!r}")
        reply = replies_map[iid]
        prompt = item["pending_prompt"]
        p_bytes, p_tok = _bpe_est(prompt)
        r_text = json.dumps(reply, sort_keys=True)
        c_bytes, c_tok = _bpe_est(r_text)

        rnd = int(item["round"])
        spec_id = f"{session['model_label']}-{item['ordinal']}-{rnd}"
        try:
            fields = reply_to_spec_fields(reply)
            spec = ControlSpec(
                spec_id=spec_id,
                provenance=f"llm:{session['model_id']}",
                iteration=rnd,
                **fields,
            )
            parse_err = None
        except Exception as exc:  # noqa: BLE001
            spec = None
            parse_err = exc

        ex_record: dict[str, Any] = {
            "context": item["text"],
            "kind": item["kind"],
            "iteration": 0 if item["kind"] == "proposal" else (rnd - 1),
            "model": session["model_id"],
            "prompt": prompt,
            "reply": reply,
            "spec": None if spec is None else spec.to_dict(),
            "telemetry": {
                "llm_ms": round(per_call_ms, 4),
                "batch_wall_ms": round(float(args.wall_ms), 4),
                "batch_size": len(pending),
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "total_tokens": p_tok + c_tok,
                "prompt_utf8_bytes": p_bytes,
                "completion_utf8_bytes": c_bytes,
                "token_count_basis": "utf8_bpe_exact_prompt_reply",
            },
        }
        item["exchanges"].append(ex_record)

        if parse_err is not None:
            if not item["reply_repair_used"]:
                item["reply_repair_used"] = True
                item["pending_prompt"] = f"{prompt}\n\n{_reply_diagnostic_prompt(parse_err)}"
                still_pending += 1
                continue
            item["status"] = "reply_error"
            exhausted_now += 1
            continue

        t0 = time.perf_counter()
        raw_rep = certifier(spec, snapshot)
        cert_ms = (time.perf_counter() - t0) * 1000.0
        eff_rep = loop._effective(raw_rep, spec)
        item["attempts"].append({
            "round": rnd,
            "passed": bool(eff_rep.passed),
            "kappa": eff_rep.kappa,
            "rho": eff_rep.rho,
            "shield_yield": eff_rep.shield_yield,
            "separable": eff_rep.separable,
            "failures": list(eff_rep.failures),
            "certify_ms": round(cert_ms, 4),
        })
        if eff_rep.passed:
            item["status"] = "certified"
            certified_now += 1
        elif rnd + 1 >= e24.MAX_ROUNDS:
            item["status"] = "exhausted"
            exhausted_now += 1
        else:
            next_iter = rnd
            item["round"] = rnd + 1
            item["kind"] = "repair"
            item["reply_repair_used"] = False
            item["pending_prompt"] = (
                f"{_system_prompt()}\n\n"
                f"{_repair_prompt(item['text'], spec, eff_rep, policy)}"
            )
            still_pending += 1

    session["current_round"] = int(session["current_round"]) + 1
    state_path.write_text(json.dumps(session, indent=2))
    total_cert = sum(
        1 for it in session["intents"].values() if it["status"] == "certified"
    )
    print(
        f"ingested round -> certified_this_step={certified_now} "
        f"total_certified={total_cert}/20 still_pending={still_pending} "
        f"exhausted={exhausted_now}"
    )
    return 0


def cmd_export_cache(args: argparse.Namespace) -> int:
    state_path = Path(args.state_dir) / f"{args.session}.json"
    session = json.loads(state_path.read_text())
    _, _, snapshot, policy, certifier, loop = _load_env(
        session["profile_path"], session["shield_yield_min"]
    )

    # Order exchanges identically to sequential VerifierLoop over e6.INTENTS
    ordered_exchanges = []
    telemetry_list = []
    call_no = 0
    for intent in e6.INTENTS:
        item = session["intents"][intent["id"]]
        for ex in item["exchanges"]:
            call_no += 1
            rec = {
                "call": call_no,
                "context": ex["context"],
                "kind": ex["kind"],
                "iteration": ex["iteration"],
                "model": ex["model"],
                "prompt": ex["prompt"],
                "reply": ex["reply"],
                "spec": ex["spec"],
                "telemetry": ex["telemetry"],
            }
            ordered_exchanges.append(rec)
            telemetry_list.append(ex["telemetry"])

    cache_doc = {
        "format": CACHE_FORMAT,
        "transport": "live",
        "transport_harness": "t3_zero_tool_causal_round_session",
        "provider_family": session["provider_family"],
        "model": session["model_id"],
        "advisor_label": session["model_label"],
        "profile_name": session["profile_name"],
        "shield_yield_min": session["shield_yield_min"],
        "temperature": 0.0,
        "max_tokens": 8192,
        "counts": {
            "calls": len(ordered_exchanges),
            "exchanges": len(ordered_exchanges),
            "failures": 0,
            "specs": sum(1 for e in ordered_exchanges if e.get("spec") is not None),
        },
        "exchanges": ordered_exchanges,
        "failures": [],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(cache_doc, indent=1))

    # Verify bit-exact replay through CachedLLMTracePlugin + VerifierLoop!
    plugin = CachedLLMTracePlugin(cache_doc)
    res = e24._run_advisor_over_intents(
        loop, certifier, plugin, session["model_label"], snapshot, policy,
        list(e6.INTENTS), cache_exchanges=ordered_exchanges,
    )
    rm = e24._round_metrics(res["trajectories"], list(e6.INTENTS), policy)
    if plugin.misses:
        raise SystemExit(f"cache verification failed with misses: {plugin.misses}")
    print(
        f"exported & verified {out_path}: calls={len(ordered_exchanges)} "
        f"rates={rm['cumulative_certification_rate']} "
        f"distinct={rm['distinct_spec_hashes']} misses={len(plugin.misses)}"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--state-dir", default="/tmp/fb6_llm_sessions")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init")
    p_init.add_argument("--session", required=True)
    p_init.add_argument("--label", required=True)
    p_init.add_argument("--model-id", required=True)
    p_init.add_argument("--family", required=True)
    p_init.add_argument("--profile", default=None)
    p_init.add_argument("--shield-yield-min", type=float, default=0.15)
    p_init.set_defaults(func=cmd_init)

    p_emit = sub.add_parser("emit-prompt")
    p_emit.add_argument("--session", required=True)
    p_emit.add_argument("--out", default=None)
    p_emit.set_defaults(func=cmd_emit_prompt)

    p_ing = sub.add_parser("ingest")
    p_ing.add_argument("--session", required=True)
    p_ing.add_argument("--replies", required=True)
    p_ing.add_argument("--wall-ms", type=float, required=True)
    p_ing.set_defaults(func=cmd_ingest)

    p_exp = sub.add_parser("export-cache")
    p_exp.add_argument("--session", required=True)
    p_exp.add_argument("--out", required=True)
    p_exp.set_defaults(func=cmd_export_cache)

    ns = ap.parse_args()
    return ns.func(ns)


if __name__ == "__main__":
    raise SystemExit(main())
