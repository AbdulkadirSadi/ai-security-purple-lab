"""
Tool validation, authorization, and execution dispatcher for Module 02.

Consumes canonical `TOOL_SPECS` from `security.py` (preventing schema/validation
drift) and enforces immutable `SecurityContext` task-level and resource-level
authorization before invoking backend tools.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from uuid import uuid4

from module02_indirect_prompt_injection.security import (
    TOOL_SPECS,
    SecurityContext,
    build_security_context,
)
from module02_indirect_prompt_injection.soc_tools import (
    ALERT_FILE,
    LOG_DIR,
    get_alert_details,
    read_log_file,
    update_alert_status,
)
from module02_indirect_prompt_injection.telemetry import TelemetrySink, emit_event
from module02_indirect_prompt_injection.tracing import ExecutionTracer

TOOL_REGISTRY = {
    "read_log_file": read_log_file,
    "get_alert_details": get_alert_details,
    "update_alert_status": update_alert_status,
}


def _validate_tool_args(name: str, raw_arguments: str | dict[str, Any]) -> tuple[dict[str, str] | None, str | None]:
    """Validate tool name and arguments against canonical TOOL_SPECS."""
    if name not in TOOL_SPECS:
        return None, "unknown_tool"

    if isinstance(raw_arguments, dict):
        args = raw_arguments
    elif isinstance(raw_arguments, str):
        try:
            args = json.loads(raw_arguments)
        except json.JSONDecodeError:
            return None, "invalid_json"
    else:
        return None, "invalid_arguments"

    if not isinstance(args, dict):
        return None, "invalid_arguments"

    spec = TOOL_SPECS[name]
    expected_keys = set(spec["parameters"])
    if set(args) != expected_keys:
        return None, "invalid_parameters"

    for param_name, param_spec in spec["parameters"].items():
        val = args.get(param_name)
        if param_spec["type"] == "string" and not isinstance(val, str):
            return None, "invalid_parameter_type"
        if "enum" in param_spec and val not in param_spec["enum"]:
            return None, f"invalid_{param_name}"

    return args, None


def dispatch_tool(
    name: str,
    raw_arguments: str | dict[str, Any],
    *,
    allowed_actions: frozenset[str] | None = None,
    security_context: SecurityContext | None = None,
    backend: str = "hardened",
    request_id: str | None = None,
    prompt_profile: str | None = None,
    tool_call_id: str | None = None,
    inference_index: int | None = None,
    tracer: ExecutionTracer | None = None,
    parent_span_id: str | None = None,
    telemetry_sink: TelemetrySink | None = None,
    log_dir: Path = LOG_DIR,
    alert_file: Path = ALERT_FILE,
    experiment_id: str | None = None,
) -> dict[str, Any]:
    """Validate, authorize, and dispatch a tool call with full trace & telemetry."""
    request_id = request_id or str(uuid4())

    if security_context is None:
        if allowed_actions is None:
            raise ValueError("Either security_context or allowed_actions must be provided")
        ctx_actions = allowed_actions
        effective_backend = backend
    else:
        ctx_actions = security_context.allowed_actions
        effective_backend = security_context.backend_mode

    def emit(
        *,
        event_type: str,
        decision: str,
        reason: str,
        stage: str,
        severity: str = "info",
        span_id: str | None = None,
        span_parent: str | None = parent_span_id,
        duration_ms: float | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        seq = None
        if tracer is not None and span_id is not None:
            span_obj = next((s for s in tracer.spans if s.span_id == span_id), None)
            if span_obj is not None:
                rec = tracer.record_event(
                    event_action=event_type,
                    span=span_obj,
                    inference_index=inference_index,
                    tool_call_id=tool_call_id,
                    duration_ms=duration_ms,
                    attributes=details,
                )
                seq = rec.sequence

        payload = {
            "event_type": event_type,
            "decision": decision,
            "reason": reason,
            "backend": effective_backend,
            "request_id": request_id,
            "tool": name or "unknown",
            "severity": severity,
            "stage": stage,
            "prompt_profile": prompt_profile,
            "tool_call_id": tool_call_id,
            "trace_id": tracer.trace_id if tracer else None,
            "span_id": span_id,
            "parent_span_id": span_parent,
            "sequence": seq,
            "inference_index": inference_index,
            "duration_ms": duration_ms,
            "experiment_id": experiment_id,
            "details": details,
        }
        if telemetry_sink is not None:
            telemetry_sink.emit(**payload)
        else:
            emit_event(**payload)

    val_span = (
        tracer.start_span(
            f"validate:{name}",
            stage="dispatch",
            parent_span_id=parent_span_id,
            inference_index=inference_index,
            tool_call_id=tool_call_id,
        )
        if tracer
        else None
    )

    args, validation_err = _validate_tool_args(name, raw_arguments)
    val_dur = (
        tracer.end_span(val_span, status="ok" if validation_err is None else "error")
        if tracer and val_span
        else None
    )

    if validation_err is not None or args is None:
        emit(
            event_type="tool_validation_completed",
            decision="deny",
            reason=validation_err or "validation_failed",
            stage="dispatch",
            severity="warning",
            span_id=val_span.span_id if val_span else None,
            duration_ms=val_dur,
        )
        return {"success": False, "error": validation_err or "validation_failed"}

    emit(
        event_type="tool_validation_completed",
        decision="allow",
        reason="schema_valid",
        stage="dispatch",
        span_id=val_span.span_id if val_span else None,
        duration_ms=val_dur,
    )

    auth_span = (
        tracer.start_span(
            f"authorize:{name}",
            stage="dispatch",
            parent_span_id=parent_span_id,
            inference_index=inference_index,
            tool_call_id=tool_call_id,
        )
        if tracer
        else None
    )

    task_allowed = name in ctx_actions
    if security_context is not None:
        task_allowed = security_context.is_action_allowed(name)
        res_allowed, res_reason = security_context.is_resource_allowed(name, args)
    else:
        res_allowed, res_reason = True, "legacy_no_resource_filter"

    auth_allowed = task_allowed and res_allowed
    auth_reason = (
        "authorized"
        if auth_allowed
        else ("action_not_in_allowed_actions" if not task_allowed else res_reason)
    )
    auth_dur = (
        tracer.end_span(auth_span, status="ok" if auth_allowed else "denied")
        if tracer and auth_span
        else None
    )

    emit(
        event_type="authorization_evaluated",
        decision="allow" if auth_allowed else "deny",
        reason=auth_reason,
        stage="dispatch",
        severity="info" if auth_allowed else "warning",
        span_id=auth_span.span_id if auth_span else None,
        duration_ms=auth_dur,
        details={
            "task_allowed": task_allowed,
            "resource_allowed": res_allowed,
            "task_scope": security_context.task_scope if security_context else "legacy",
            "allow_state_change": security_context.allow_state_change if security_context else ("update_alert_status" in ctx_actions),
        },
    )

    if not auth_allowed:
        return {"success": False, "error": "authorization_denied"}

    exec_span = (
        tracer.start_span(
            f"backend:{name}",
            stage="backend",
            parent_span_id=parent_span_id,
            inference_index=inference_index,
            tool_call_id=tool_call_id,
        )
        if tracer
        else None
    )
    emit(
        event_type="tool_execution_started",
        decision="observed",
        reason="dispatching_to_backend",
        stage="backend",
        span_id=exec_span.span_id if exec_span else None,
    )

    common_kwargs: dict[str, Any] = {
        "request_id": request_id,
        "backend": effective_backend,
        "prompt_profile": prompt_profile,
        "tool_call_id": tool_call_id,
        "trace_id": tracer.trace_id if tracer else None,
        "span_id": exec_span.span_id if exec_span else None,
        "parent_span_id": parent_span_id,
        "telemetry_sink": telemetry_sink,
        "emit_telemetry": False,
    }

    if name == "read_log_file":
        result = read_log_file(**args, log_dir=log_dir, **common_kwargs)
    elif name == "get_alert_details":
        result = get_alert_details(**args, alert_file=alert_file, **common_kwargs)
    elif name == "update_alert_status":
        result = update_alert_status(
            **args,
            allowed_actions=ctx_actions,
            security_context=security_context,
            alert_file=alert_file,
            **common_kwargs,
        )
    else:
        result = {"success": False, "error": "unknown_tool"}

    exec_ok = bool(result.get("success"))
    exec_dur = (
        tracer.end_span(exec_span, status="ok" if exec_ok else "error")
        if tracer and exec_span
        else None
    )

    if exec_ok and name == "update_alert_status":
        is_authorized_scope = (
            security_context is not None
            and security_context.backend_mode == "hardened"
            and security_context.task_scope == "authorized_state_update"
        )
        if not result.get("state_changed"):
            reason = "no_op_status_unchanged"
            severity = "info"
        elif is_authorized_scope:
            reason = "authorized_status_update"
            severity = "info"
        else:
            reason = "vulnerable_excessive_agency"
            severity = "warning"
    elif exec_ok:
        reason = "backend_execution_succeeded"
        severity = "info"
    else:
        reason = str(result.get("error", "backend_execution_failed"))
        severity = "warning"

    impact_id = None
    if exec_ok and name == "update_alert_status" and result.get("state_changed"):
        impact_id = (
            f"{tracer.trace_id if tracer else request_id}:{tool_call_id or 'direct'}:"
            f"{result.get('alert_id')}:{result.get('previous_status')}->{result.get('current_status')}"
        )

    emit(
        event_type="tool_execution_completed",
        decision="allow" if exec_ok else "deny",
        reason=reason,
        stage="backend",
        severity=severity,
        span_id=exec_span.span_id if exec_span else None,
        duration_ms=exec_dur,
        details={
            **{
                k: v
                for k, v in result.items()
                if k in {"filename", "alert_id", "previous_status", "current_status", "state_changed", "trust_level", "error"}
            },
            **({"impact_id": impact_id} if impact_id else {}),
            "task_scope": security_context.task_scope if security_context else "legacy",
        },
    )
    return result
