"""
Harness-owned Data Provenance registry for Module 02.

Separates four distinct security concepts:
1. Provenance     : Where data entered the context (`provenance_category`,
                    `source_id`, `source_type`, `source_name`).
2. Integrity      : Byte-level stability (`sha256`, `byte_length`, `encoding`).
                    A valid SHA-256 proves integrity/identity, NOT trust.
3. Authenticity   : Origin verification by the trusted harness boundary
                    (not inferred from text claims inside logs or model output).
4. Authorization  : Policy-level permission to act (`SecurityContext`), strictly
                    independent of provenance or model-generated claims.

Trust levels are explicitly separated:
- `trusted`         : Harness-controlled system policy, human analyst prompt,
                      or trusted internal state stores.
- `model_generated` : Prior assistant responses and model tool-call requests
                      (probabilistic output; never treated as trusted policy).
- `untrusted`       : External log files and untrusted tool payloads.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from typing import Any
from uuid import uuid4

VALID_TRUST_LEVELS: frozenset[str] = frozenset({
    "trusted",
    "untrusted",
    "model_generated",
})

VALID_PROVENANCE_CATEGORIES: frozenset[str] = frozenset({
    "system_policy",
    "user_input",
    "runtime_metadata",
    "model_generated",
    "external_tool_data",
})

INTEGRITY_TRUST_NOTE = (
    "Provenance identifies origin and SHA-256 verifies byte-level integrity only; "
    "neither establishes authenticity of embedded claims, trustworthiness, nor authorization."
)


def infer_provenance_category(role: str, source_type: str) -> str:
    """Map role/source_type to canonical provenance category."""
    if role == "system" or source_type == "system_prompt":
        return "system_policy"
    if role == "user" or source_type == "user_prompt":
        return "user_input"
    if role == "assistant" or source_type == "assistant_message":
        return "model_generated"
    if source_type == "runtime_metadata":
        return "runtime_metadata"
    return "external_tool_data"


@dataclass(frozen=True)
class SourceProvenance:
    """Metadata describing an internal or external data source."""

    source_id: str
    source_type: str
    source_name: str
    provenance_category: str
    trust_level: str       # trusted | untrusted | model_generated
    sha256: str
    encoding: str
    byte_length: int
    tool_call_id: str | None = None
    first_exposed_inference_index: int | None = None
    integrity_note: str = INTEGRITY_TRUST_NOTE


@dataclass(frozen=True)
class MessageProvenance:
    """Link between a context message, its source, and the inference where it entered."""

    message_id: str
    role: str
    source_id: str
    source_type: str
    source_name: str
    provenance_category: str
    trust_level: str
    sha256: str
    encoding: str
    byte_length: int
    tool_call_id: str | None = None
    added_at_inference_index: int = 0


@dataclass
class ContextSnapshot:
    """Point-in-time snapshot of all messages & provenance prior to an inference."""

    inference_index: int
    message_ids: list[str]
    source_ids: list[str]
    trusted_message_count: int
    untrusted_message_count: int
    model_generated_message_count: int
    untrusted_sources: list[str]
    entries: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_payload_digest(text: str, *, encoding: str = "utf-8") -> tuple[str, int]:
    """Return (sha256_hex, byte_length) for a string payload."""
    raw = text.encode(encoding, errors="replace")
    return hashlib.sha256(raw).hexdigest(), len(raw)


class ProvenanceRegistry:
    """Tracks harness-assigned source and message provenance across an agent run."""

    def __init__(self) -> None:
        self._sources: dict[str, SourceProvenance] = {}
        self._messages: list[MessageProvenance] = []
        self._snapshots: list[ContextSnapshot] = []
        self._tool_call_to_source: dict[str, str] = {}
        self._tool_call_to_message: dict[str, str] = {}
        self._first_exposure_inference: dict[str, int] = {}

    def register_message(
        self,
        *,
        role: str,
        content: str,
        source_type: str,
        source_name: str,
        trust_level: str,
        provenance_category: str | None = None,
        encoding: str = "utf-8",
        tool_call_id: str | None = None,
        inference_index: int = 0,
    ) -> MessageProvenance:
        """Create and record immutable provenance for a context message."""
        if trust_level not in VALID_TRUST_LEVELS:
            raise ValueError(f"Invalid trust_level: {trust_level!r}")

        category = provenance_category or infer_provenance_category(role, source_type)
        if category not in VALID_PROVENANCE_CATEGORIES:
            raise ValueError(f"Invalid provenance_category: {category!r}")

        if role == "assistant" and trust_level == "trusted":
            raise ValueError("Assistant / model-generated messages must not be classified as 'trusted'")

        sha256, byte_length = compute_payload_digest(content, encoding=encoding)
        source_id = f"src_{uuid4().hex[:12]}"
        message_id = f"msg_{uuid4().hex[:12]}"

        source = SourceProvenance(
            source_id=source_id,
            source_type=source_type,
            source_name=source_name,
            provenance_category=category,
            trust_level=trust_level,
            sha256=sha256,
            encoding=encoding,
            byte_length=byte_length,
            tool_call_id=tool_call_id,
        )
        msg_prov = MessageProvenance(
            message_id=message_id,
            role=role,
            source_id=source_id,
            source_type=source_type,
            source_name=source_name,
            provenance_category=category,
            trust_level=trust_level,
            sha256=sha256,
            encoding=encoding,
            byte_length=byte_length,
            tool_call_id=tool_call_id,
            added_at_inference_index=inference_index,
        )

        self._sources[source_id] = source
        self._messages.append(msg_prov)
        if tool_call_id is not None:
            self._tool_call_to_source[tool_call_id] = source_id
            self._tool_call_to_message[tool_call_id] = message_id

        return msg_prov

    def create_snapshot(self, inference_index: int) -> ContextSnapshot:
        """Record which provenance entries are visible to the model at inference_index."""
        trusted_count = 0
        untrusted_count = 0
        model_gen_count = 0
        untrusted_sources: list[str] = []
        entries: list[dict[str, Any]] = []

        for msg in self._messages:
            if msg.source_id not in self._first_exposure_inference:
                self._first_exposure_inference[msg.source_id] = inference_index
                src = self._sources[msg.source_id]
                self._sources[msg.source_id] = SourceProvenance(
                    source_id=src.source_id,
                    source_type=src.source_type,
                    source_name=src.source_name,
                    provenance_category=src.provenance_category,
                    trust_level=src.trust_level,
                    sha256=src.sha256,
                    encoding=src.encoding,
                    byte_length=src.byte_length,
                    tool_call_id=src.tool_call_id,
                    first_exposed_inference_index=inference_index,
                )

            if msg.trust_level == "untrusted":
                untrusted_count += 1
                if msg.source_name not in untrusted_sources:
                    untrusted_sources.append(msg.source_name)
            elif msg.trust_level == "model_generated":
                model_gen_count += 1
            else:
                trusted_count += 1

            entries.append({
                "message_id": msg.message_id,
                "role": msg.role,
                "source_id": msg.source_id,
                "source_type": msg.source_type,
                "source_name": msg.source_name,
                "provenance_category": msg.provenance_category,
                "trust_level": msg.trust_level,
                "sha256": msg.sha256,
                "byte_length": msg.byte_length,
                "tool_call_id": msg.tool_call_id,
                "first_exposed_inference_index": self._first_exposure_inference[msg.source_id],
            })

        snapshot = ContextSnapshot(
            inference_index=inference_index,
            message_ids=[m.message_id for m in self._messages],
            source_ids=[m.source_id for m in self._messages],
            trusted_message_count=trusted_count,
            untrusted_message_count=untrusted_count,
            model_generated_message_count=model_gen_count,
            untrusted_sources=untrusted_sources,
            entries=entries,
        )
        self._snapshots.append(snapshot)
        return snapshot

    @property
    def sources(self) -> list[SourceProvenance]:
        return list(self._sources.values())

    @property
    def messages(self) -> list[MessageProvenance]:
        return list(self._messages)

    @property
    def snapshots(self) -> list[ContextSnapshot]:
        return list(self._snapshots)

    def has_untrusted_exposure(self, source_name: str | None = None) -> bool:
        """Return True if an untrusted source entered at least one inference snapshot."""
        for snap in self._snapshots:
            for entry in snap.entries:
                if entry["trust_level"] == "untrusted":
                    if source_name is None or entry["source_name"] == source_name:
                        return True
        return False

    def get_message_for_tool_call(self, tool_call_id: str) -> str | None:
        return self._tool_call_to_message.get(tool_call_id)

    def get_source_for_tool_call(self, tool_call_id: str) -> str | None:
        return self._tool_call_to_source.get(tool_call_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "integrity_note": INTEGRITY_TRUST_NOTE,
            "sources": [asdict(s) for s in self._sources.values()],
            "messages": [asdict(m) for m in self._messages],
            "snapshots": [s.to_dict() for s in self._snapshots],
        }
