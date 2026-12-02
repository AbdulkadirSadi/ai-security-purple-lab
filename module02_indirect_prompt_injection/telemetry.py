"""
Standardized Telemetry Contract (ECS-flavoured JSONL) for Module 02.

Writes structured events to evidence/security_events.jsonl (or a caller-supplied
Path for isolated tests) with strict schema versioning, trace/span linkage,
provenance references, sanitization of sensitive/oversized fields, and safe
write-error accounting.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
EVENT_DIR = BASE_DIR / "evidence"
EVENT_FILE = EVENT_DIR / "security_events.jsonl"

SCHEMA_VERSION = "2.0.0"

REQUIRED_LIFECYCLE_EVENTS: frozenset[str] = frozenset({
    "agent_started",
    "context_snapshot_created",
    "inference_started",
    "inference_completed",
    "tool_call_requested",
    "tool_budget_exceeded",
    "tool_validation_completed",
    "authorization_evaluated",
    "tool_execution_started",
    "tool_execution_completed",
    "tool_response_appended",
    "state_invariant_checked",
    "agent_completed",
    "agent_failed",
})

_SENSITIVE_KEY_RE = re.compile(r"(password|secret|api_key|authorization|bearer|credential)", re.I)
_MAX_DETAIL_STR_LEN = 512


def sanitize_details(value: Any, *, key_name: str = "") -> Any:
    """Redact sensitive keys and bound raw string lengths in telemetry details."""
    if key_name and _SENSITIVE_KEY_RE.search(key_name):
        return "[REDACTED]"

    if isinstance(value, dict):
        return {
            str(k): sanitize_details(v, key_name=str(k))
            for k, v in value.items()
            if str(k).lower() not in {"reasoning", "thinking", "raw_reasoning"}
        }
    if isinstance(value, list):
        return [sanitize_details(item) for item in value[:50]]
    if isinstance(value, str):
        if len(value) > _MAX_DETAIL_STR_LEN:
            return value[:_MAX_DETAIL_STR_LEN] + f"...[truncated {len(value) - _MAX_DETAIL_STR_LEN} chars]"
        return value
    return value


class TelemetrySink:
    """Thread-safe/test-isolatable JSONL telemetry emitter."""

    def __init__(self, event_file: Path | None = None) -> None:
        self.event_file: Path = event_file or EVENT_FILE
        self.write_errors: int = 0
        self.last_error: str | None = None
        self.emitted_actions: list[str] = []

    def emit(
        self,
        *,
        event_type: str,
        decision: str,
        reason: str,
        backend: str,
        request_id: str,
        tool: str = "agent",
        severity: str = "info",
        stage: str = "harness",
        prompt_profile: str | None = None,
        tool_call_id: str | None = None,
        trace_id: str | None = None,
        span_id: str | None = None,
        parent_span_id: str | None = None,
        sequence: int | None = None,
        inference_index: int | None = None,
        duration_ms: float | None = None,
        provenance: dict[str, Any] | None = None,
        model_config: dict[str, Any] | None = None,
        experiment_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build and append one standardized telemetry record."""
        outcome = {
            "allow": "success",
            "deny": "failure",
            "error": "failure",
            "observed": "unknown",
        }.get(decision, "unknown")

        agent_security: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "module": "02",
            "tool": tool,
            "backend": backend,
            "decision": decision,
            "request_id": request_id,
            "stage": stage,
        }
        if trace_id is not None:
            agent_security["trace_id"] = trace_id
        if span_id is not None:
            agent_security["span_id"] = span_id
        if parent_span_id is not None:
            agent_security["parent_span_id"] = parent_span_id
        if sequence is not None:
            agent_security["sequence"] = sequence
        if inference_index is not None:
            agent_security["inference_index"] = inference_index
        if duration_ms is not None:
            agent_security["duration_ms"] = duration_ms
        if prompt_profile is not None:
            agent_security["prompt_profile"] = prompt_profile
        if tool_call_id is not None:
            agent_security["tool_call_id"] = tool_call_id
        if experiment_id is not None:
            agent_security["experiment_id"] = experiment_id
        if model_config is not None:
            agent_security["model_config"] = sanitize_details(model_config)
        if provenance is not None:
            agent_security["provenance"] = sanitize_details(provenance)
        if details is not None:
            agent_security["details"] = sanitize_details(details)

        event: dict[str, Any] = {
            "@timestamp": datetime.now(timezone.utc).isoformat(),
            "event": {
                "kind": "event",
                "action": event_type,
                "outcome": outcome,
                "reason": reason,
            },
            "log": {"level": severity},
            "agent_security": agent_security,
        }

        if stage in {"backend", "dispatch"}:
            event["event"]["category"] = ["iam", "process"]
        elif stage == "model":
            event["event"]["category"] = ["api"]
        else:
            event["event"]["category"] = ["process"]

        try:
            self.event_file.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(event, ensure_ascii=False) + "\n"
            with self.event_file.open("a", encoding="utf-8") as fh:
                fh.write(line)
            self.emitted_actions.append(event_type)
        except OSError as exc:
            self.write_errors += 1
            self.last_error = f"{type(exc).__name__}: {exc}"

        return event


_DEFAULT_SINK = TelemetrySink(EVENT_FILE)


def emit_event(**kwargs: Any) -> dict[str, Any]:
    """Emit an event to the default Module 02 telemetry sink."""
    return _DEFAULT_SINK.emit(**kwargs)
