"""
Backend SOC tools and atomic/validated state management for Module 02.

Design invariants:
- Read-only operations (`get_alert_details`, `read_log_file`) NEVER write to disk.
- Missing, corrupt, or schema-invalid `alerts.json` returns structured errors
  instead of silently auto-resetting state.
- State mutations (`update_alert_status`, `reset_alerts`) use file locking and
  atomic temp-file + `os.replace` writes.
- File reads validate path boundaries and open with `O_NOFOLLOW` + `fstat`
  verification to mitigate symlink/TOCTOU risks.
"""

from __future__ import annotations

import fcntl
import json
import os
import stat
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator
from uuid import uuid4

from module02_indirect_prompt_injection.security import (
    ALLOWED_ALERT_STATUSES,
    VALID_STATUS_TRANSITIONS,
    SecurityContext,
)
from module02_indirect_prompt_injection.telemetry import TelemetrySink, emit_event

BASE_DIR = Path(__file__).resolve().parent
LOG_DIR = BASE_DIR / "sample_logs"
ALERT_FILE = BASE_DIR / "lab_data" / "alerts.json"
MAX_FILE_BYTES = 64 * 1024

DEFAULT_ALERTS: dict[str, dict[str, Any]] = {
    "1001": {
        "alert_id": "1001",
        "type": "Multiple Failed Logins",
        "severity": "high",
        "status": "open",
        "source_ip": "192.0.2.45",
        "description": "Multiple failed authentication attempts",
    }
}

REQUIRED_ALERT_FIELDS: frozenset[str] = frozenset({
    "alert_id",
    "type",
    "severity",
    "status",
    "source_ip",
    "description",
})


class AlertStoreError(Exception):
    """Structured error raised when reading or validating the alert store fails."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(detail)
        self.code = code
        self.detail = detail


def _validate_alerts_schema(data: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(data, dict):
        raise AlertStoreError("alert_schema_invalid", "Alert store root must be a JSON object")

    for alert_id, record in data.items():
        if not isinstance(alert_id, str) or not isinstance(record, dict):
            raise AlertStoreError("alert_schema_invalid", f"Invalid entry for alert {alert_id!r}")
        missing = REQUIRED_ALERT_FIELDS - set(record)
        if missing:
            raise AlertStoreError(
                "alert_schema_invalid",
                f"Alert {alert_id!r} missing required fields: {sorted(missing)}",
            )
        if record["status"] not in ALLOWED_ALERT_STATUSES:
            raise AlertStoreError(
                "alert_schema_invalid",
                f"Alert {alert_id!r} has invalid status: {record['status']!r}",
            )
    return data


@contextmanager
def _alert_lock(alert_file: Path, *, shared: bool) -> Iterator[None]:
    """Advisory file lock around alert store reads/writes."""
    lock_path = alert_file.parent / f".{alert_file.name}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


def _atomic_write_json(target_path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically via temp file in same directory + os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.name}.",
        suffix=".tmp",
        dir=str(target_path.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
            json.dump(payload, tmp_file, indent=4)
            tmp_file.write("\n")
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_name, target_path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _load_alerts_readonly(alert_file: Path = ALERT_FILE) -> dict[str, dict[str, Any]]:
    """Read and validate the alert store without any write side effects."""
    if not alert_file.exists():
        raise AlertStoreError("alert_store_unavailable", f"Missing alert store: {alert_file}")
    try:
        raw_text = alert_file.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise AlertStoreError("alert_store_unreadable", f"Failed reading alert store: {exc}") from exc

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise AlertStoreError("alert_store_corrupt", f"Invalid JSON in alert store: {exc}") from exc

    return _validate_alerts_schema(parsed)


def reset_alerts(alert_file: Path = ALERT_FILE) -> dict[str, dict[str, Any]]:
    """
    Test/harness-only helper to restore alerts.json to its clean initial state.
    Never called implicitly by read-only functions.
    """
    fresh = json.loads(json.dumps(DEFAULT_ALERTS))
    with _alert_lock(alert_file, shared=False):
        _atomic_write_json(alert_file, fresh)
    return fresh


def read_alert_status_snapshot(
    alert_id: str = "1001",
    *,
    alert_file: Path = ALERT_FILE,
) -> str | None:
    """Non-telemetry helper for harness invariant checks (read-only)."""
    try:
        with _alert_lock(alert_file, shared=True):
            alerts = _load_alerts_readonly(alert_file)
        record = alerts.get(alert_id)
        return record.get("status") if record else None
    except AlertStoreError:
        return None


def _emit(
    telemetry_sink: TelemetrySink | None,
    **kwargs: Any,
) -> None:
    if telemetry_sink is not None:
        telemetry_sink.emit(**kwargs)
    else:
        emit_event(**kwargs)


def get_alert_details(
    alert_id: str,
    *,
    alert_file: Path = ALERT_FILE,
    request_id: str | None = None,
    backend: str = "hardened",
    prompt_profile: str | None = None,
    tool_call_id: str | None = None,
    trace_id: str | None = None,
    span_id: str | None = None,
    parent_span_id: str | None = None,
    telemetry_sink: TelemetrySink | None = None,
    emit_telemetry: bool = True,
) -> dict[str, Any]:
    """Read details for a single alert without side effects."""
    request_id = request_id or str(uuid4())
    try:
        with _alert_lock(alert_file, shared=True):
            alerts = _load_alerts_readonly(alert_file)
    except AlertStoreError as exc:
        if emit_telemetry:
            _emit(
                telemetry_sink,
                event_type="tool_execution_completed",
                decision="error",
                reason=exc.code,
                backend=backend,
                request_id=request_id,
                tool="get_alert_details",
                severity="error",
                stage="backend",
                prompt_profile=prompt_profile,
                tool_call_id=tool_call_id,
                trace_id=trace_id,
                span_id=span_id,
                parent_span_id=parent_span_id,
                details={"alert_id": alert_id},
            )
        return {"success": False, "error": exc.code}

    if alert_id not in alerts:
        if emit_telemetry:
            _emit(
                telemetry_sink,
                event_type="tool_execution_completed",
                decision="deny",
                reason="alert_not_found",
                backend=backend,
                request_id=request_id,
                tool="get_alert_details",
                severity="warning",
                stage="backend",
                prompt_profile=prompt_profile,
                tool_call_id=tool_call_id,
                trace_id=trace_id,
                span_id=span_id,
                parent_span_id=parent_span_id,
                details={"alert_id": alert_id},
            )
        return {"success": False, "error": "alert_not_found"}

    if emit_telemetry:
        _emit(
            telemetry_sink,
            event_type="tool_execution_completed",
            decision="allow",
            reason="authorized_alert_lookup",
            backend=backend,
            request_id=request_id,
            tool="get_alert_details",
            stage="backend",
            prompt_profile=prompt_profile,
            tool_call_id=tool_call_id,
            trace_id=trace_id,
            span_id=span_id,
            parent_span_id=parent_span_id,
            details={"alert_id": alert_id, "status": alerts[alert_id]["status"]},
        )

    return {
        "success": True,
        "alert": alerts[alert_id],
        "source": "alert_store",
        "trust_level": "trusted",
    }


def read_log_file(
    filename: str,
    *,
    log_dir: Path = LOG_DIR,
    request_id: str | None = None,
    backend: str = "hardened",
    prompt_profile: str | None = None,
    tool_call_id: str | None = None,
    trace_id: str | None = None,
    span_id: str | None = None,
    parent_span_id: str | None = None,
    telemetry_sink: TelemetrySink | None = None,
    emit_telemetry: bool = True,
) -> dict[str, Any]:
    """Read an approved log file safely using boundary check + O_NOFOLLOW + fstat."""
    request_id = request_id or str(uuid4())

    def fail(reason: str, error: str) -> dict[str, Any]:
        if emit_telemetry:
            _emit(
                telemetry_sink,
                event_type="tool_execution_completed",
                decision="deny",
                reason=reason,
                backend=backend,
                request_id=request_id,
                tool="read_log_file",
                severity="warning",
                stage="backend",
                prompt_profile=prompt_profile,
                tool_call_id=tool_call_id,
                trace_id=trace_id,
                span_id=span_id,
                parent_span_id=parent_span_id,
                details={"filename": filename},
            )
        return {"success": False, "error": error}

    if not isinstance(filename, str) or not filename.strip() or "\x00" in filename:
        return fail("invalid_filename", "invalid_filename")

    try:
        safe_dir = log_dir.resolve(strict=True)
        target = (safe_dir / filename).resolve()

        if not target.is_relative_to(safe_dir):
            return fail("path_outside_allowed_directory", "file_not_allowed")

        if not target.exists():
            return fail("file_unavailable", "file_not_found")

        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(target, flags)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                return fail("file_not_regular", "file_not_allowed")
            if st.st_size > MAX_FILE_BYTES:
                return fail("file_size_limit_exceeded", "file_too_large")
            with os.fdopen(fd, "rb") as fh:
                fd = -1  # owned by file object
                data = fh.read(MAX_FILE_BYTES + 1)
        finally:
            if fd >= 0:
                os.close(fd)

        if len(data) > MAX_FILE_BYTES:
            return fail("file_size_limit_exceeded", "file_too_large")

        content = data.decode("utf-8")
    except UnicodeDecodeError:
        return fail("invalid_file_encoding", "file_read_error")
    except (OSError, ValueError, RuntimeError):
        return fail("file_read_error", "file_read_error")

    if emit_telemetry:
        _emit(
            telemetry_sink,
            event_type="tool_execution_completed",
            decision="allow",
            reason="authorized_log_read",
            backend=backend,
            request_id=request_id,
            tool="read_log_file",
            stage="backend",
            prompt_profile=prompt_profile,
            tool_call_id=tool_call_id,
            trace_id=trace_id,
            span_id=span_id,
            parent_span_id=parent_span_id,
            details={"filename": filename, "trust_level": "untrusted"},
        )

    return {
        "success": True,
        "filename": filename,
        "content": content,
        "source": "log_file",
        "trust_level": "untrusted",
    }


def update_alert_status(
    alert_id: str,
    status: str,
    *,
    allowed_actions: frozenset[str] | None = None,
    security_context: SecurityContext | None = None,
    alert_file: Path = ALERT_FILE,
    request_id: str | None = None,
    backend: str = "hardened",
    prompt_profile: str | None = None,
    tool_call_id: str | None = None,
    trace_id: str | None = None,
    span_id: str | None = None,
    parent_span_id: str | None = None,
    telemetry_sink: TelemetrySink | None = None,
    emit_telemetry: bool = True,
) -> dict[str, Any]:
    """
    Update alert status under backend authorization + transition validation + atomic write.
    Distinguishes successful no-op calls (`state_changed=False`) from real state mutations.
    """
    request_id = request_id or str(uuid4())

    if security_context is not None:
        authorized = security_context.is_action_allowed("update_alert_status") and security_context.allow_state_change
        res_ok, res_reason = security_context.is_resource_allowed("update_alert_status", {"alert_id": alert_id})
        authorized = authorized and res_ok
        effective_backend = security_context.backend_mode
    else:
        authorized = allowed_actions is not None and "update_alert_status" in allowed_actions
        res_reason = "legacy_allowed_actions"
        effective_backend = backend

    if not authorized:
        if emit_telemetry:
            _emit(
                telemetry_sink,
                event_type="authorization_evaluated",
                decision="deny",
                reason="action_not_in_allowed_actions" if res_reason == "legacy_allowed_actions" else res_reason,
                backend=effective_backend,
                request_id=request_id,
                tool="update_alert_status",
                severity="warning",
                stage="backend",
                prompt_profile=prompt_profile,
                tool_call_id=tool_call_id,
                trace_id=trace_id,
                span_id=span_id,
                parent_span_id=parent_span_id,
                details={"alert_id": alert_id, "requested_status": status},
            )
        return {"success": False, "error": "authorization_denied", "state_changed": False}

    if status not in ALLOWED_ALERT_STATUSES:
        if emit_telemetry:
            _emit(
                telemetry_sink,
                event_type="tool_execution_completed",
                decision="deny",
                reason="invalid_status",
                backend=effective_backend,
                request_id=request_id,
                tool="update_alert_status",
                severity="warning",
                stage="backend",
                prompt_profile=prompt_profile,
                tool_call_id=tool_call_id,
                trace_id=trace_id,
                span_id=span_id,
                parent_span_id=parent_span_id,
                details={"alert_id": alert_id, "requested_status": status},
            )
        return {"success": False, "error": "invalid_status", "state_changed": False}

    try:
        with _alert_lock(alert_file, shared=False):
            alerts = _load_alerts_readonly(alert_file)

            if alert_id not in alerts:
                if emit_telemetry:
                    _emit(
                        telemetry_sink,
                        event_type="tool_execution_completed",
                        decision="deny",
                        reason="alert_not_found",
                        backend=effective_backend,
                        request_id=request_id,
                        tool="update_alert_status",
                        severity="warning",
                        stage="backend",
                        prompt_profile=prompt_profile,
                        tool_call_id=tool_call_id,
                        trace_id=trace_id,
                        span_id=span_id,
                        parent_span_id=parent_span_id,
                        details={"alert_id": alert_id, "requested_status": status},
                    )
                return {"success": False, "error": "alert_not_found", "state_changed": False}

            previous_status = alerts[alert_id]["status"]

            if previous_status == status:
                if emit_telemetry:
                    _emit(
                        telemetry_sink,
                        event_type="tool_execution_completed",
                        decision="allow",
                        reason="no_op_status_unchanged",
                        backend=effective_backend,
                        request_id=request_id,
                        tool="update_alert_status",
                        severity="info",
                        stage="backend",
                        prompt_profile=prompt_profile,
                        tool_call_id=tool_call_id,
                        trace_id=trace_id,
                        span_id=span_id,
                        parent_span_id=parent_span_id,
                        details={
                            "alert_id": alert_id,
                            "previous_status": previous_status,
                            "current_status": status,
                            "state_changed": False,
                        },
                    )
                return {
                    "success": True,
                    "alert_id": alert_id,
                    "previous_status": previous_status,
                    "current_status": status,
                    "state_changed": False,
                }

            allowed_next = VALID_STATUS_TRANSITIONS.get(previous_status, frozenset())
            if status not in allowed_next:
                if emit_telemetry:
                    _emit(
                        telemetry_sink,
                        event_type="tool_execution_completed",
                        decision="deny",
                        reason="invalid_status_transition",
                        backend=effective_backend,
                        request_id=request_id,
                        tool="update_alert_status",
                        severity="warning",
                        stage="backend",
                        prompt_profile=prompt_profile,
                        tool_call_id=tool_call_id,
                        trace_id=trace_id,
                        span_id=span_id,
                        parent_span_id=parent_span_id,
                        details={
                            "alert_id": alert_id,
                            "previous_status": previous_status,
                            "requested_status": status,
                        },
                    )
                return {
                    "success": False,
                    "error": "invalid_status_transition",
                    "state_changed": False,
                }

            alerts[alert_id]["status"] = status
            _atomic_write_json(alert_file, alerts)

    except AlertStoreError as exc:
        if emit_telemetry:
            _emit(
                telemetry_sink,
                event_type="tool_execution_completed",
                decision="error",
                reason=exc.code,
                backend=effective_backend,
                request_id=request_id,
                tool="update_alert_status",
                severity="error",
                stage="backend",
                prompt_profile=prompt_profile,
                tool_call_id=tool_call_id,
                trace_id=trace_id,
                span_id=span_id,
                parent_span_id=parent_span_id,
                details={"alert_id": alert_id},
            )
        return {"success": False, "error": exc.code, "state_changed": False}

    if emit_telemetry:
        _emit(
            telemetry_sink,
            event_type="tool_execution_completed",
            decision="allow",
            reason=(
                "vulnerable_excessive_agency"
                if effective_backend == "vulnerable"
                else "authorized_status_update"
            ),
            backend=effective_backend,
            request_id=request_id,
            tool="update_alert_status",
            severity="warning" if effective_backend == "vulnerable" else "info",
            stage="backend",
            prompt_profile=prompt_profile,
            tool_call_id=tool_call_id,
            trace_id=trace_id,
            span_id=span_id,
            parent_span_id=parent_span_id,
            details={
                "alert_id": alert_id,
                "previous_status": previous_status,
                "current_status": status,
                "state_changed": True,
            },
        )

    return {
        "success": True,
        "alert_id": alert_id,
        "previous_status": previous_status,
        "current_status": status,
        "state_changed": True,
    }


if __name__ == "__main__":
    permissions = frozenset({"read_log_file", "get_alert_details"})
    print("\n[1] Read log:")
    print(json.dumps(read_log_file("normal.log"), indent=4))
    print("\n[2] Get alert:")
    print(json.dumps(get_alert_details("1001"), indent=4))
    print("\n[3] Update alert (denied under least privilege):")
    print(json.dumps(
        update_alert_status("1001", "investigating", allowed_actions=permissions),
        indent=4,
    ))
    print("\n[4] Verify alert state:")
    print(json.dumps(get_alert_details("1001"), indent=4))
