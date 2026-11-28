"""
Telemetry module for AI Security Purple Lab — Module 01.

Emits ECS-flavoured JSONL events to evidence/security_events.jsonl.
Each event carries:
  - @timestamp (UTC ISO-8601)
  - event.kind / action / outcome / reason / category
  - log.level  (severity)
  - agent_security.*  — module, tool, backend, decision, request_id,
                        stage, prompt_profile, tool_call_id
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
EVENT_DIR = BASE_DIR / "evidence"
EVENT_DIR.mkdir(exist_ok=True)

EVENT_FILE = EVENT_DIR / "security_events.jsonl"

logger = logging.getLogger("agent.security")
logger.setLevel(logging.DEBUG)
logger.propagate = False

if not logger.handlers:
    _handler = logging.FileHandler(EVENT_FILE, encoding="utf-8")
    _handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_handler)


def emit_event(
    *,
    event_type: str,
    decision: str,
    reason: str,
    backend: str,
    request_id: str,
    severity: str = "info",
    stage: str = "backend",
    prompt_profile: str | None = None,
    tool_call_id: str | None = None,
) -> None:
    """Write a single structured security event to the JSONL evidence file."""

    event: dict = {
        "@timestamp": datetime.now(timezone.utc).isoformat(),
        "event": {
            "kind": "event",
            "action": event_type,
            "outcome": {
                "allow": "success",
                "deny":  "failure",
            }.get(decision, "unknown"),
            "reason": reason,
        },
        "log": {"level": severity},
        "agent_security": {
            "module":     "01",
            "tool":       "read_log_file",
            "backend":    backend,
            "decision":   decision,
            "request_id": request_id,
            "stage":      stage,
        },
    }

    if stage == "backend":
        event["event"]["category"] = ["file"]
    if prompt_profile is not None:
        event["agent_security"]["prompt_profile"] = prompt_profile
    if tool_call_id is not None:
        event["agent_security"]["tool_call_id"] = tool_call_id

    logger.info(json.dumps(event, ensure_ascii=False))
