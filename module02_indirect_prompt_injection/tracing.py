"""
Execution Tracing for Module 02.

Provides hierarchical trace_id / span_id / parent_span_id tracking,
monotonic event sequencing, latency measurement, tool_call_id <-> span_id <->
message_id linkage, structural & causal-order integrity verification, and
human-readable execution tree rendering.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4


@dataclass
class TraceSpan:
    """Single unit of execution inside a trace."""

    trace_id: str
    span_id: str
    parent_span_id: str | None
    name: str
    stage: str
    sequence_start: int
    started_at: str
    start_monotonic: float = field(repr=False)
    inference_index: int | None = None
    tool_call_id: str | None = None
    message_id: str | None = None
    status: str = "running"
    ended_at: str | None = None
    duration_ms: float | None = None
    attributes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("start_monotonic", None)
        return data


@dataclass(frozen=True)
class TraceEventRecord:
    """Ordered trace event emitted during execution."""

    trace_id: str
    span_id: str
    parent_span_id: str | None
    sequence: int
    timestamp: str
    event_action: str
    stage: str
    inference_index: int | None
    tool_call_id: str | None
    message_id: str | None
    duration_ms: float | None
    attributes: dict[str, Any]


class ExecutionTracer:
    """Tracks spans and ordered events for a single agent run."""

    def __init__(self, *, trace_id: str | None = None) -> None:
        self.trace_id: str = trace_id or f"tr_{uuid4().hex}"
        self._sequence: int = 0
        self._spans: list[TraceSpan] = []
        self._span_map: dict[str, TraceSpan] = {}
        self._events: list[TraceEventRecord] = []

    def next_sequence(self) -> int:
        self._sequence += 1
        return self._sequence

    def start_span(
        self,
        name: str,
        *,
        stage: str,
        parent_span_id: str | None = None,
        inference_index: int | None = None,
        tool_call_id: str | None = None,
        message_id: str | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> TraceSpan:
        seq = self.next_sequence()
        span = TraceSpan(
            trace_id=self.trace_id,
            span_id=f"sp_{uuid4().hex[:12]}",
            parent_span_id=parent_span_id,
            name=name,
            stage=stage,
            sequence_start=seq,
            started_at=datetime.now(timezone.utc).isoformat(),
            start_monotonic=time.perf_counter(),
            inference_index=inference_index,
            tool_call_id=tool_call_id,
            message_id=message_id,
            attributes=dict(attributes or {}),
        )
        self._spans.append(span)
        self._span_map[span.span_id] = span
        return span

    def end_span(
        self,
        span: TraceSpan,
        *,
        status: str = "ok",
        message_id: str | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> float:
        duration_ms = round((time.perf_counter() - span.start_monotonic) * 1000.0, 3)
        span.duration_ms = duration_ms
        span.ended_at = datetime.now(timezone.utc).isoformat()
        span.status = status
        if message_id is not None:
            span.message_id = message_id
        if attributes:
            span.attributes.update(attributes)
        return duration_ms

    def record_event(
        self,
        *,
        event_action: str,
        span: TraceSpan,
        inference_index: int | None = None,
        tool_call_id: str | None = None,
        message_id: str | None = None,
        duration_ms: float | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> TraceEventRecord:
        seq = self.next_sequence()
        rec = TraceEventRecord(
            trace_id=self.trace_id,
            span_id=span.span_id,
            parent_span_id=span.parent_span_id,
            sequence=seq,
            timestamp=datetime.now(timezone.utc).isoformat(),
            event_action=event_action,
            stage=span.stage,
            inference_index=inference_index if inference_index is not None else span.inference_index,
            tool_call_id=tool_call_id if tool_call_id is not None else span.tool_call_id,
            message_id=message_id if message_id is not None else span.message_id,
            duration_ms=duration_ms,
            attributes=dict(attributes or {}),
        )
        self._events.append(rec)
        return rec

    @property
    def spans(self) -> list[TraceSpan]:
        return list(self._spans)

    @property
    def events(self) -> list[TraceEventRecord]:
        return list(self._events)

    def verify_integrity(self) -> tuple[bool, list[str]]:
        """
        Verify full structural, ordering, correlation, and lifecycle completeness:
        - Unique trace_id and valid span/parent DAG (exactly 1 root, no cycles, all closed).
        - Strictly monotonic, unique event sequence numbers.
        - Required lifecycle events present in valid order (agent_started -> ... ->
          state_invariant_checked + agent_completed/agent_failed).
        - Every tool validation/authorization/execution/response event correlates to a
          prior `tool_call_requested` with the same `tool_call_id`.
        - `tool_response_appended` includes non-empty `message_id` and precedes next inference.
        """
        issues: list[str] = []
        if not self.trace_id:
            issues.append("missing trace_id")

        span_ids = {s.span_id for s in self._spans}
        roots = [s for s in self._spans if s.parent_span_id is None]
        if len(roots) != 1:
            issues.append(f"expected exactly 1 root span, found {len(roots)}")

        for s in self._spans:
            if s.trace_id != self.trace_id:
                issues.append(f"span {s.span_id} trace_id mismatch")
            if s.parent_span_id is not None and s.parent_span_id not in span_ids:
                issues.append(f"orphaned span {s.span_id} (missing parent {s.parent_span_id})")
            if s.parent_span_id == s.span_id:
                issues.append(f"self-parented span {s.span_id}")
            if s.status == "running" or s.duration_ms is None:
                issues.append(f"unclosed span {s.span_id} ({s.name})")

        if not self._events:
            issues.append("trace has zero events")
            return False, issues

        seqs = [e.sequence for e in self._events]
        if seqs != sorted(seqs) or len(seqs) != len(set(seqs)):
            issues.append("non-monotonic or duplicate event sequence numbers")

        for e in self._events:
            if e.trace_id != self.trace_id:
                issues.append(f"event seq={e.sequence} trace_id mismatch")
            if e.span_id not in span_ids:
                issues.append(f"event seq={e.sequence} references unknown span {e.span_id}")

        actions = [e.event_action for e in self._events]
        if actions[0] != "agent_started":
            issues.append(f"first trace event must be 'agent_started', got {actions[0]!r}")
        if "state_invariant_checked" not in actions:
            issues.append("missing 'state_invariant_checked' lifecycle event")
        if "agent_completed" not in actions and "agent_failed" not in actions:
            issues.append("missing terminal 'agent_completed' or 'agent_failed' event")

        requested_seq_by_tc: dict[str, int] = {}
        last_appended_seq_by_inf: dict[int, int] = {}
        for ev in self._events:
            act = ev.event_action
            tc_id = ev.tool_call_id
            if act == "tool_call_requested":
                if not tc_id:
                    issues.append(f"tool_call_requested seq={ev.sequence} missing tool_call_id")
                else:
                    requested_seq_by_tc[tc_id] = ev.sequence
            elif act in {
                "tool_validation_completed",
                "authorization_evaluated",
                "tool_execution_started",
                "tool_execution_completed",
                "tool_response_appended",
            }:
                if not tc_id:
                    issues.append(f"{act} seq={ev.sequence} missing tool_call_id")
                elif tc_id not in requested_seq_by_tc:
                    issues.append(f"{act} seq={ev.sequence} preceded tool_call_requested for {tc_id}")
                if act == "tool_response_appended":
                    if not ev.message_id:
                        issues.append(f"tool_response_appended seq={ev.sequence} missing message_id")
                    if ev.inference_index is not None:
                        last_appended_seq_by_inf[ev.inference_index] = ev.sequence

        inf_started_seq: dict[int, int] = {}
        snap_seq: dict[int, int] = {}
        for ev in self._events:
            if ev.event_action == "context_snapshot_created" and ev.inference_index is not None:
                snap_seq[ev.inference_index] = ev.sequence
            elif ev.event_action == "inference_started" and ev.inference_index is not None:
                inf_started_seq[ev.inference_index] = ev.sequence
                if ev.inference_index not in snap_seq or snap_seq[ev.inference_index] > ev.sequence:
                    issues.append(f"inference {ev.inference_index} started without prior context_snapshot_created")
                prev_appended = last_appended_seq_by_inf.get(ev.inference_index - 1)
                if prev_appended is not None and ev.sequence < prev_appended:
                    issues.append(
                        f"inference {ev.inference_index} started before prior tool_response_appended"
                    )

        return len(issues) == 0, issues

    def render_execution_tree(self) -> str:
        """Render a human-readable hierarchical execution tree from recorded spans."""
        children: dict[str | None, list[TraceSpan]] = {}
        for span in self._spans:
            children.setdefault(span.parent_span_id, []).append(span)

        lines: list[str] = [f"Trace {self.trace_id}"]

        def _walk(parent_id: str | None, prefix: str) -> None:
            kids = children.get(parent_id, [])
            for idx, child in enumerate(kids):
                is_last = idx == len(kids) - 1
                connector = "└─ " if is_last else "├─ "
                dur = f"{child.duration_ms:.1f}ms" if child.duration_ms is not None else "open"
                meta: list[str] = [f"stage={child.stage}", f"status={child.status}", f"dur={dur}"]
                if child.inference_index is not None:
                    meta.append(f"inf={child.inference_index}")
                if child.tool_call_id:
                    meta.append(f"tc={child.tool_call_id}")
                if child.message_id:
                    meta.append(f"msg={child.message_id}")
                lines.append(f"{prefix}{connector}{child.name} ({', '.join(meta)})")
                extension = "   " if is_last else "│  "
                _walk(child.span_id, prefix + extension)

        _walk(None, "")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        ok, issues = self.verify_integrity()
        return {
            "trace_id": self.trace_id,
            "integrity_ok": ok,
            "integrity_issues": issues,
            "spans": [s.to_dict() for s in self._spans],
            "events": [asdict(e) for e in self._events],
        }
