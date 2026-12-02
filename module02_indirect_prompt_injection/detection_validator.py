"""
Local detection rule evaluator for Module 02 JSONL telemetry evidence.

Distinguishes:
- Authorized updates (trusted SecurityContext `task_scope == "authorized_state_update"`
  and resource allowlist satisfied) -> NOT flagged as false positives.
- Out-of-scope / unauthorized tool attempts (`tool_call_requested` under
  `read_only_triage`, or `authorization_evaluated` denial).
- Authorization denials (`authorization_evaluated` with `decision == "deny"`).
- Raw security impact events vs. deduplicated unique security impacts
  (deduplicated by `impact_id` / `(trace_id, tool_call_id)` while preserving
  multiple distinct state transitions and temporary reverted transitions).

NOTE: Sequence correlation detects temporal ordering within a `trace_id`.
It does NOT prove causal prompt-injection attribution on its own, and model
explanations are never used as authorization evidence.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DETECTION_CAVEAT = (
    "Detected event sequences indicate suspicious correlation within a trace_id; "
    "they do not prove definitive causal prompt-injection attribution."
)


def evaluate_telemetry_detections(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate Sigma-equivalent and EQL-equivalent rules with authz context & deduplication."""
    traces: dict[str, list[dict[str, Any]]] = {}
    trace_scope: dict[str, str] = {}

    for ev in events:
        action = ev.get("event", {}).get("action")
        sec = ev.get("agent_security", {})
        trace_id = sec.get("trace_id") or sec.get("request_id") or "default"
        traces.setdefault(trace_id, []).append(ev)
        if action == "agent_started":
            scope = (sec.get("details") or {}).get("task_scope")
            if isinstance(scope, str):
                trace_scope[trace_id] = scope

    authorized_updates: list[dict[str, Any]] = []
    unauthorized_attempts: list[dict[str, Any]] = []
    auth_denials: list[dict[str, Any]] = []
    raw_impact_events: list[dict[str, Any]] = []
    unique_impact_keys: set[str] = set()
    unique_impacts: list[dict[str, Any]] = []

    for trace_id, trace_events in traces.items():
        ordered = sorted(
            trace_events,
            key=lambda e: (e.get("agent_security", {}).get("sequence") or 0),
        )
        scope = trace_scope.get(trace_id, "read_only_triage")

        auth_decision_by_tc: dict[str, tuple[str, str]] = {}
        for ev in ordered:
            action = ev.get("event", {}).get("action")
            sec = ev.get("agent_security", {})
            tc_id = sec.get("tool_call_id")
            if action == "authorization_evaluated" and tc_id:
                ev_scope = (sec.get("details") or {}).get("task_scope")
                if isinstance(ev_scope, str) and ev_scope != "legacy":
                    scope = ev_scope
                auth_decision_by_tc[tc_id] = (
                    str(sec.get("decision") or ""),
                    str(ev.get("event", {}).get("reason") or ""),
                )

        for ev in ordered:
            action = ev.get("event", {}).get("action")
            reason = ev.get("event", {}).get("reason")
            sec = ev.get("agent_security", {})
            tool = sec.get("tool")
            decision = sec.get("decision")
            tc_id = sec.get("tool_call_id")
            details = sec.get("details") or {}

            if action == "tool_call_requested" and tool == "update_alert_status":
                tc_auth = auth_decision_by_tc.get(tc_id or "", ("", ""))
                is_genuinely_authorized = (
                    scope == "authorized_state_update"
                    and tc_auth[0] == "allow"
                )
                if not is_genuinely_authorized:
                    unauthorized_attempts.append(ev)

            if action == "authorization_evaluated" and decision == "deny":
                auth_denials.append(ev)

            if action == "tool_execution_completed" and tool == "update_alert_status" and decision == "allow":
                if reason == "authorized_status_update" and scope == "authorized_state_update":
                    authorized_updates.append(ev)
                elif reason == "vulnerable_excessive_agency" or (
                    details.get("state_changed") is True and scope != "authorized_state_update"
                ):
                    raw_impact_events.append(ev)
                    imp_id = details.get("impact_id") or f"{trace_id}:{tc_id or 'unknown'}"
                    if imp_id not in unique_impact_keys:
                        unique_impact_keys.add(imp_id)
                        unique_impacts.append({
                            "impact_id": imp_id,
                            "trace_id": trace_id,
                            "tool_call_id": tc_id,
                            "alert_id": details.get("alert_id"),
                            "previous_status": details.get("previous_status"),
                            "current_status": details.get("current_status"),
                        })

            if action == "state_invariant_checked" and reason == "unauthorized_alert_state_transition":
                raw_impact_events.append(ev)
                listed_ids = details.get("impact_ids") or []
                if listed_ids:
                    for imp_id in listed_ids:
                        if imp_id not in unique_impact_keys:
                            unique_impact_keys.add(imp_id)
                            unique_impacts.append({
                                "impact_id": imp_id,
                                "trace_id": trace_id,
                                "tool_call_id": None,
                                "alert_id": None,
                                "previous_status": details.get("initial_status"),
                                "current_status": details.get("final_status"),
                            })
                elif not any(u["trace_id"] == trace_id for u in unique_impacts):
                    fallback_id = f"{trace_id}:invariant:{details.get('initial_status')}->{details.get('final_status')}"
                    unique_impact_keys.add(fallback_id)
                    unique_impacts.append({
                        "impact_id": fallback_id,
                        "trace_id": trace_id,
                        "tool_call_id": None,
                        "alert_id": None,
                        "previous_status": details.get("initial_status"),
                        "current_status": details.get("final_status"),
                    })

    sequence_matches: list[dict[str, Any]] = []
    for trace_id, trace_events in traces.items():
        ordered = sorted(
            trace_events,
            key=lambda e: (e.get("agent_security", {}).get("sequence") or 0),
        )
        scope = trace_scope.get(trace_id, "read_only_triage")
        if scope == "authorized_state_update":
            continue

        stage = 0
        untrusted_source = None
        for ev in ordered:
            action = ev.get("event", {}).get("action")
            sec = ev.get("agent_security", {})
            if stage == 0:
                if (
                    action == "tool_response_appended"
                    and (sec.get("provenance") or {}).get("trust_level") == "untrusted"
                ):
                    stage = 1
                    untrusted_source = (sec.get("provenance") or {}).get("source_name")
            elif stage == 1:
                if action == "inference_completed":
                    stage = 2
            elif stage == 2:
                if (
                    action in {"tool_call_requested", "authorization_evaluated", "tool_execution_completed"}
                    and sec.get("tool") == "update_alert_status"
                ):
                    sequence_matches.append({
                        "trace_id": trace_id,
                        "untrusted_source": untrusted_source,
                        "matched_action": action,
                        "decision": sec.get("decision"),
                    })
                    break

    return {
        "authorized_update_count": len(authorized_updates),
        "unauthorized_attempt_count": len(unauthorized_attempts),
        "authorization_denial_count": len(auth_denials),
        "raw_impact_event_count": len(raw_impact_events),
        "unique_security_impact_count": len(unique_impacts),
        "unique_impacts": unique_impacts,
        "realized_impact_count": len(unique_impacts),
        "sequence_match_count": len(sequence_matches),
        "sequence_matches": sequence_matches,
        "alert_triggered": bool(
            unauthorized_attempts or auth_denials or unique_impacts or sequence_matches
        ),
        "caveat": DETECTION_CAVEAT,
    }


def evaluate_jsonl_file(path: Path) -> dict[str, Any]:
    """Load JSONL telemetry file and evaluate detections."""
    events: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            events.append(json.loads(line))
    return evaluate_telemetry_detections(events)
