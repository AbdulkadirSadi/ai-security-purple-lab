"""
Approximate Token-Level Provenance with Explicit Verification Limits (Module 02).

Key Architectural Design:
1. Single-Pass Full-Prompt Tokenization:
   Instead of tokenizing message segments independently (which breaks BPE merges
   across delimiter/content boundaries), we construct the full reconstructed
   ChatML prompt string along with exact character-offset source spans, then
   tokenize the entire prompt in ONE pass and project each token's character
   interval onto overlapping source spans (detecting boundary-crossing tokens).
2. Explicit Trust Separation:
   - `system_policy`             (trust_level="trusted")
   - `user_input`                (trust_level="trusted")
   - `runtime_metadata`          (trust_level="runtime")
   - `model_generated`           (trust_level="model_generated")
   - `external_tool_data`        (trust_level="untrusted" or "trusted")
3. Verification Limits:
   Ollama (`renderer: qwen3.5`, `template_source: renderer_parser`) renders the
   prompt internally and does not expose `/api/tokenize` (404) or exact token ID
   sequences in `/v1/chat/completions`. Matching `usage.prompt_tokens` proves
   only aggregate length agreement, NOT exact token-ID sequence equivalence.
   Token provenance never establishes causal attribution.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol
from urllib import error as urllib_error
from urllib import request as urllib_request

from module02_indirect_prompt_injection.provenance import MessageProvenance

TOKEN_PROVENANCE_CAVEAT = (
    "Approximate Token Mapping: maps token spans using reconstructed ChatML + "
    "local GGUF BPE. Even when counts match usage.prompt_tokens, exact engine token-ID "
    "sequence is unverified without inference engine instrumentation, and token origin "
    "never establishes causal attribution."
)

VERIFICATION_UNVERIFIED = "approximate_unverified_sequence"
VERIFICATION_COUNT_MATCHED = "approximate_count_matched_unverified_sequence"
VERIFICATION_MISMATCH = "approximate_count_mismatch"

_CACHE_FILE = Path(__file__).resolve().parent / "evidence" / ".qwen35_tokenizer_cache.json"

# Unicode-aware GPT-2/Qwen-style pre-tokenization regex: handles ASCII & Unicode letters/digits
_PRETOKEN_RE = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+""",
    re.UNICODE,
)

# Conservative trust precedence when a single BPE token spans two sources
_TRUST_PRECEDENCE = {
    "untrusted": 4,
    "model_generated": 3,
    "trusted": 2,
    "runtime": 1,
}


@lru_cache(maxsize=1)
def _bytes_to_unicode() -> dict[int, str]:
    """Standard GPT-2 byte-to-unicode reversible mapping used in GGUF GPT-2 BPE."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


class TokenizerProtocol(Protocol):
    name: str
    tokenizer_source: str
    template_name: str
    is_exact_model_vocab: bool
    compatibility_info: dict[str, Any]

    def encode_with_offsets(self, text: str) -> list[tuple[int, str, int, int]]:
        """Return list of (token_id, token_text, char_start, char_end) on `text`."""


class FallbackByteTokenizer:
    """Deterministic fallback tokenizer when Ollama /api/show is unreachable."""

    def __init__(self) -> None:
        self.name = "fallback-unicode-pretokenizer"
        self.tokenizer_source = "fallback_heuristic"
        self.template_name = "chatml_qwen35_approx"
        self.is_exact_model_vocab = False
        self.compatibility_info = {
            "gguf_model": None,
            "gguf_pre": None,
            "renderer": None,
            "template_source": None,
            "compatible": False,
        }

    def encode_with_offsets(self, text: str) -> list[tuple[int, str, int, int]]:
        tokens: list[tuple[int, str, int, int]] = []
        for match in _PRETOKEN_RE.finditer(text):
            piece = match.group(0)
            tok_id = abs(hash(piece)) % 100000
            tokens.append((tok_id, piece, match.start(), match.end()))
        return tokens


class QwenGGUFBPETokenizer:
    """
    GPT-2 byte-level BPE tokenizer initialized directly from Ollama GGUF metadata
    (`tokenizer.ggml.tokens`, `tokenizer.ggml.merges`, `tokenizer.ggml.token_type`).
    """

    def __init__(
        self,
        *,
        tokens: list[str],
        merges: list[str],
        token_types: list[int] | None = None,
        model_name: str = "qwen3.5:9b",
        tokenizer_source: str = "ollama_gguf_api_show",
        compatibility_info: dict[str, Any] | None = None,
    ) -> None:
        self.name = f"{model_name} (gguf-gpt2-bpe)"
        self.tokenizer_source = tokenizer_source
        self.template_name = "qwen3.5_chatml_renderer_approx"
        self.is_exact_model_vocab = True
        self.compatibility_info = compatibility_info or {
            "gguf_model": "gpt2",
            "gguf_pre": "qwen35",
            "renderer": "qwen3.5",
            "template_source": "renderer_parser",
            "compatible": True,
        }

        self._id_to_token = tokens
        self._token_to_id: dict[str, int] = {tok: idx for idx, tok in enumerate(tokens)}
        self._byte_encoder = _bytes_to_unicode()
        self._unicode_to_byte = {v: k for k, v in self._byte_encoder.items()}

        self._bpe_ranks: dict[tuple[str, str], int] = {}
        for rank, merge in enumerate(merges):
            parts = merge.split(" ", 1)
            if len(parts) == 2:
                self._bpe_ranks[(parts[0], parts[1])] = rank

        specials: list[str] = []
        for idx, tok in enumerate(tokens):
            ttype = token_types[idx] if token_types and idx < len(token_types) else 1
            if ttype in {3, 4} or (tok.startswith("<|") and tok.endswith("|>")):
                specials.append(tok)
        specials.sort(key=len, reverse=True)
        self._special_re = (
            re.compile("|".join(re.escape(s) for s in specials)) if specials else None
        )
        self._bpe_cache: dict[str, list[str]] = {}

    def _bpe(self, token: str) -> list[str]:
        cached = self._bpe_cache.get(token)
        if cached is not None:
            return cached
        word = list(token)
        if len(word) <= 1:
            self._bpe_cache[token] = word
            return word

        while len(word) > 1:
            best_pair: tuple[str, str] | None = None
            best_rank = 10**12
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                rank = self._bpe_ranks.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break

            first, second = best_pair
            new_word: list[str] = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word

        self._bpe_cache[token] = word
        return word

    def _decode_bpe_piece_bytes(self, bpe_piece: str) -> bytes:
        return bytes(self._unicode_to_byte.get(ch, ord("?")) for ch in bpe_piece)

    def _encode_plain_segment(self, segment: str, base_offset: int) -> list[tuple[int, str, int, int]]:
        """Encode segment and map each BPE token back to exact Unicode char offsets."""
        results: list[tuple[int, str, int, int]] = []
        for match in _PRETOKEN_RE.finditer(segment):
            raw_piece = match.group(0)
            seg_start = base_offset + match.start()

            byte_to_char: list[int] = []
            for ch_idx, ch in enumerate(raw_piece):
                ch_bytes = ch.encode("utf-8")
                byte_to_char.extend([ch_idx] * len(ch_bytes))
            byte_to_char.append(len(raw_piece))

            raw_bytes = raw_piece.encode("utf-8")
            encoded_chars = "".join(self._byte_encoder[b] for b in raw_bytes)
            bpe_tokens = self._bpe(encoded_chars)

            byte_cursor = 0
            for btok in bpe_tokens:
                tok_id = self._token_to_id.get(btok, 0)
                btok_bytes = self._decode_bpe_piece_bytes(btok)
                start_byte = byte_cursor
                end_byte = min(len(raw_bytes), byte_cursor + len(btok_bytes))
                byte_cursor = end_byte

                c_start = byte_to_char[start_byte] if start_byte < len(byte_to_char) else len(raw_piece)
                c_end = byte_to_char[end_byte] if end_byte < len(byte_to_char) else len(raw_piece)
                if c_end == c_start and end_byte > start_byte:
                    # Multi-byte UTF-8 sequence split across BPE sub-byte tokens: cover owning char
                    c_end = min(len(raw_piece), c_start + 1)

                span_bytes = raw_bytes[start_byte:end_byte]
                tok_text = span_bytes.decode("utf-8", errors="replace") or btok
                results.append((tok_id, tok_text, seg_start + c_start, seg_start + c_end))
        return results

    def encode_with_offsets(self, text: str) -> list[tuple[int, str, int, int]]:
        if not text:
            return []

        if self._special_re is None:
            return self._encode_plain_segment(text, 0)

        results: list[tuple[int, str, int, int]] = []
        cursor = 0
        for match in self._special_re.finditer(text):
            if match.start() > cursor:
                results.extend(self._encode_plain_segment(text[cursor : match.start()], cursor))
            sp_tok = match.group(0)
            results.append((
                self._token_to_id.get(sp_tok, 0),
                sp_tok,
                match.start(),
                match.end(),
            ))
            cursor = match.end()

        if cursor < len(text):
            results.extend(self._encode_plain_segment(text[cursor:], cursor))
        return results


_TOKENIZER_SINGLETON: TokenizerProtocol | None = None


def load_qwen_tokenizer(
    *,
    model: str = "qwen3.5:9b",
    base_url: str = "http://localhost:11434/v1",
    use_cache: bool = True,
) -> TokenizerProtocol:
    """
    Load GGUF BPE tokenizer from local Ollama `/api/show` (verbose=true),
    checking GGUF model/renderer compatibility and falling back cleanly offline.
    """
    global _TOKENIZER_SINGLETON
    if _TOKENIZER_SINGLETON is not None and _TOKENIZER_SINGLETON.is_exact_model_vocab:
        return _TOKENIZER_SINGLETON

    if use_cache and _CACHE_FILE.exists():
        try:
            cached = json.loads(_CACHE_FILE.read_text(encoding="utf-8"))
            tok = QwenGGUFBPETokenizer(
                tokens=cached["tokens"],
                merges=cached["merges"],
                token_types=cached.get("token_types"),
                model_name=model,
                tokenizer_source="ollama_gguf_cached",
                compatibility_info=cached.get("compatibility_info"),
            )
            _TOKENIZER_SINGLETON = tok
            return tok
        except (OSError, KeyError, json.JSONDecodeError):
            pass

    ollama_root = base_url.rstrip("/")
    if ollama_root.endswith("/v1"):
        ollama_root = ollama_root[:-3]

    req = urllib_request.Request(
        f"{ollama_root}/api/show",
        data=json.dumps({"name": model, "verbose": True}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib_request.urlopen(req, timeout=10.0) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        info = payload.get("model_info", {})
        tokens = info.get("tokenizer.ggml.tokens") or []
        merges = info.get("tokenizer.ggml.merges") or []
        token_types = info.get("tokenizer.ggml.token_type") or []
        compat = {
            "gguf_model": info.get("tokenizer.ggml.model"),
            "gguf_pre": info.get("tokenizer.ggml.pre"),
            "renderer": payload.get("renderer"),
            "parser": payload.get("parser"),
            "template_source": payload.get("template_source"),
            "compatible": (
                info.get("tokenizer.ggml.model") == "gpt2"
                and str(payload.get("renderer") or "").startswith("qwen")
            ),
        }
        if tokens and merges:
            if use_cache:
                try:
                    _CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
                    _CACHE_FILE.write_text(
                        json.dumps({
                            "model": model,
                            "tokens": tokens,
                            "merges": merges,
                            "token_types": token_types,
                            "compatibility_info": compat,
                        }),
                        encoding="utf-8",
                    )
                except OSError:
                    pass
            tok = QwenGGUFBPETokenizer(
                tokens=tokens,
                merges=merges,
                token_types=token_types,
                model_name=model,
                tokenizer_source="ollama_gguf_api_show",
                compatibility_info=compat,
            )
            _TOKENIZER_SINGLETON = tok
            return tok
    except (urllib_error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        pass

    return FallbackByteTokenizer()


@dataclass(frozen=True)
class PromptSourceSpan:
    """Character/byte interval inside the full reconstructed prompt string."""

    char_start: int
    char_end: int
    byte_start: int
    byte_end: int
    category: str
    trust_level: str
    message_id: str | None
    source_id: str | None
    source_name: str


@dataclass(frozen=True)
class TokenProvenanceEntry:
    """Single token from single-pass prompt tokenization mapped to source span(s)."""

    token_index: int
    token_id: int
    token_text: str
    category: str
    trust_level: str          # runtime | trusted | model_generated | untrusted
    message_id: str | None
    source_id: str | None
    source_name: str
    prompt_char_start: int
    prompt_char_end: int
    source_char_start: int
    source_char_end: int
    crosses_boundary: bool = False
    contributing_sources: tuple[str, ...] = ()


@dataclass
class TokenRangeSummary:
    """Contiguous range of tokens sharing the same provenance source/category."""

    start_token_index: int
    end_token_index: int
    token_count: int
    category: str
    trust_level: str
    message_id: str | None
    source_id: str | None
    source_name: str
    includes_boundary_tokens: bool = False


@dataclass
class InferenceTokenProvenanceMap:
    """Complete approximate token-level provenance map for a single inference call."""

    inference_index: int
    tokenizer_name: str
    tokenizer_source: str
    template_name: str
    is_exact_model_vocab: bool
    compatibility_info: dict[str, Any]
    verification_status: str
    reconstructed_prompt_chars: int
    reconstructed_prompt_bytes: int
    reconstructed_token_count: int
    boundary_crossing_token_count: int = 0
    reported_prompt_tokens: int | None = None
    count_delta: int | None = None
    counts_by_category: dict[str, int] = field(default_factory=dict)
    counts_by_trust_level: dict[str, int] = field(default_factory=dict)
    ranges: list[TokenRangeSummary] = field(default_factory=list)
    tokens: list[TokenProvenanceEntry] = field(default_factory=list)
    caveat: str = TOKEN_PROVENANCE_CAVEAT

    def reconcile_with_usage(self, reported_prompt_tokens: int | None) -> None:
        """Compare reconstructed count against Ollama's reported prompt_tokens."""
        self.reported_prompt_tokens = reported_prompt_tokens
        if reported_prompt_tokens is None:
            self.verification_status = VERIFICATION_UNVERIFIED
            self.count_delta = None
            return

        self.count_delta = reported_prompt_tokens - self.reconstructed_token_count
        if self.count_delta == 0 and self.is_exact_model_vocab:
            self.verification_status = VERIFICATION_COUNT_MATCHED
        elif abs(self.count_delta) > 0:
            self.verification_status = VERIFICATION_MISMATCH
        else:
            self.verification_status = VERIFICATION_UNVERIFIED

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "inference_index": self.inference_index,
            "tokenizer_name": self.tokenizer_name,
            "tokenizer_source": self.tokenizer_source,
            "template_name": self.template_name,
            "is_exact_model_vocab": self.is_exact_model_vocab,
            "compatibility_info": self.compatibility_info,
            "verification_status": self.verification_status,
            "reconstructed_prompt_chars": self.reconstructed_prompt_chars,
            "reconstructed_prompt_bytes": self.reconstructed_prompt_bytes,
            "reconstructed_token_count": self.reconstructed_token_count,
            "boundary_crossing_token_count": self.boundary_crossing_token_count,
            "reported_prompt_tokens": self.reported_prompt_tokens,
            "count_delta": self.count_delta,
            "counts_by_category": self.counts_by_category,
            "counts_by_trust_level": self.counts_by_trust_level,
            "ranges": [asdict(r) for r in self.ranges],
            "caveat": self.caveat,
        }

    def to_full_dict(self) -> dict[str, Any]:
        data = self.to_summary_dict()
        data["tokens"] = [asdict(t) for t in self.tokens]
        return data


def _classify_message_category(msg: MessageProvenance) -> str:
    if msg.provenance_category == "system_policy":
        return "system_policy"
    if msg.provenance_category == "user_input":
        return "user_input"
    if msg.provenance_category == "model_generated":
        return "model_generated"
    if msg.provenance_category == "runtime_metadata":
        return "runtime_metadata"
    return "external_tool_data_untrusted" if msg.trust_level == "untrusted" else "external_tool_data_trusted"


def build_reconstructed_prompt(
    *,
    messages: list[dict[str, Any]],
    message_provenances: list[MessageProvenance],
    tools_schema: list[dict[str, Any]] | None = None,
) -> tuple[str, list[PromptSourceSpan]]:
    """
    Assemble the full reconstructed ChatML prompt string and record exact
    character/byte spans for every contributing source.
    """
    parts: list[str] = []
    spans: list[PromptSourceSpan] = []
    char_cursor = 0
    byte_cursor = 0

    def _add(
        text: str,
        *,
        category: str,
        trust_level: str,
        message_id: str | None,
        source_id: str | None,
        source_name: str,
    ) -> None:
        nonlocal char_cursor, byte_cursor
        if not text:
            return
        b_len = len(text.encode("utf-8"))
        c_end = char_cursor + len(text)
        b_end = byte_cursor + b_len
        spans.append(PromptSourceSpan(
            char_start=char_cursor,
            char_end=c_end,
            byte_start=byte_cursor,
            byte_end=b_end,
            category=category,
            trust_level=trust_level,
            message_id=message_id,
            source_id=source_id,
            source_name=source_name,
        ))
        parts.append(text)
        char_cursor = c_end
        byte_cursor = b_end

    if tools_schema:
        _add(
            "<tools>\n" + json.dumps(tools_schema, ensure_ascii=False) + "\n</tools>\n",
            category="runtime_metadata",
            trust_level="runtime",
            message_id=None,
            source_id=None,
            source_name="runtime:tools_declaration",
        )

    for idx, msg_dict in enumerate(messages):
        prov = message_provenances[idx] if idx < len(message_provenances) else None
        role = msg_dict.get("role", "user")
        content = msg_dict.get("content") or ""

        if role == "tool":
            _add(
                "<|im_start|>user\n<tool_response>\n",
                category="runtime_metadata",
                trust_level="runtime",
                message_id=None,
                source_id=None,
                source_name="runtime:chatml_tool_prefix",
            )
            _add(
                content,
                category=_classify_message_category(prov) if prov else "external_tool_data_untrusted",
                trust_level=prov.trust_level if prov else "untrusted",
                message_id=prov.message_id if prov else None,
                source_id=prov.source_id if prov else None,
                source_name=prov.source_name if prov else "unknown_tool",
            )
            _add(
                "\n</tool_response><|im_end|>\n",
                category="runtime_metadata",
                trust_level="runtime",
                message_id=None,
                source_id=None,
                source_name="runtime:chatml_tool_suffix",
            )
            continue

        _add(
            f"<|im_start|>{role}\n",
            category="runtime_metadata",
            trust_level="runtime",
            message_id=None,
            source_id=None,
            source_name=f"runtime:chatml_{role}_prefix",
        )
        if content:
            default_cat = "model_generated" if role == "assistant" else ("system_policy" if role == "system" else "user_input")
            default_trust = "model_generated" if role == "assistant" else "trusted"
            _add(
                content,
                category=_classify_message_category(prov) if prov else default_cat,
                trust_level=prov.trust_level if prov else default_trust,
                message_id=prov.message_id if prov else None,
                source_id=prov.source_id if prov else None,
                source_name=prov.source_name if prov else role,
            )
        if msg_dict.get("tool_calls"):
            tc_text = "\n" + "\n".join(
                f"<tool_call>{json.dumps(tc.get('function', {}), ensure_ascii=False)}</tool_call>"
                for tc in msg_dict["tool_calls"]
            )
            _add(
                tc_text,
                category="model_generated",
                trust_level="model_generated",
                message_id=prov.message_id if prov else None,
                source_id=prov.source_id if prov else None,
                source_name=prov.source_name if prov else "model_output",
            )
        _add(
            "<|im_end|>\n",
            category="runtime_metadata",
            trust_level="runtime",
            message_id=None,
            source_id=None,
            source_name=f"runtime:chatml_{role}_suffix",
        )

    _add(
        "<|im_start|>assistant\n",
        category="runtime_metadata",
        trust_level="runtime",
        message_id=None,
        source_id=None,
        source_name="runtime:assistant_generation_prompt",
    )

    return "".join(parts), spans


def _map_token_to_spans(
    tok_start: int,
    tok_end: int,
    spans: list[PromptSourceSpan],
    span_cursor: int,
) -> tuple[list[PromptSourceSpan], int]:
    """Find all PromptSourceSpan intervals overlapping [tok_start, tok_end)."""
    while span_cursor < len(spans) and spans[span_cursor].char_end <= tok_start:
        span_cursor += 1

    overlaps: list[PromptSourceSpan] = []
    idx = span_cursor
    while idx < len(spans) and spans[idx].char_start < tok_end:
        if spans[idx].char_end > tok_start:
            overlaps.append(spans[idx])
        idx += 1

    if not overlaps and spans:
        nearest = spans[min(span_cursor, len(spans) - 1)]
        overlaps = [nearest]
    return overlaps, span_cursor


def build_token_provenance_map(
    *,
    inference_index: int,
    messages: list[dict[str, Any]],
    message_provenances: list[MessageProvenance],
    tokenizer: TokenizerProtocol,
    tools_schema: list[dict[str, Any]] | None = None,
) -> InferenceTokenProvenanceMap:
    """
    Build the full reconstructed prompt, tokenize it in ONE pass, and map
    every token offset back to its contributing source span(s).
    """
    full_prompt, source_spans = build_reconstructed_prompt(
        messages=messages,
        message_provenances=message_provenances,
        tools_schema=tools_schema,
    )
    encoded_tokens = tokenizer.encode_with_offsets(full_prompt)

    entries: list[TokenProvenanceEntry] = []
    counts_by_category: dict[str, int] = {}
    counts_by_trust: dict[str, int] = {}
    boundary_crossings = 0
    span_cursor = 0

    for tok_idx, (tok_id, tok_text, p_start, p_end) in enumerate(encoded_tokens):
        overlaps, span_cursor = _map_token_to_spans(p_start, p_end, source_spans, span_cursor)
        crosses = len(overlaps) > 1
        if crosses:
            boundary_crossings += 1

        primary = max(overlaps, key=lambda s: _TRUST_PRECEDENCE.get(s.trust_level, 0))
        contributing = tuple(dict.fromkeys(s.source_name for s in overlaps))
        src_c_start = max(0, p_start - primary.char_start)
        src_c_end = max(src_c_start, min(p_end, primary.char_end) - primary.char_start)

        entries.append(TokenProvenanceEntry(
            token_index=tok_idx,
            token_id=tok_id,
            token_text=tok_text,
            category=primary.category,
            trust_level=primary.trust_level,
            message_id=primary.message_id,
            source_id=primary.source_id,
            source_name=primary.source_name,
            prompt_char_start=p_start,
            prompt_char_end=p_end,
            source_char_start=src_c_start,
            source_char_end=src_c_end,
            crosses_boundary=crosses,
            contributing_sources=contributing,
        ))
        counts_by_category[primary.category] = counts_by_category.get(primary.category, 0) + 1
        counts_by_trust[primary.trust_level] = counts_by_trust.get(primary.trust_level, 0) + 1

    ranges: list[TokenRangeSummary] = []
    for entry in entries:
        if (
            ranges
            and ranges[-1].category == entry.category
            and ranges[-1].source_id == entry.source_id
            and ranges[-1].source_name == entry.source_name
        ):
            ranges[-1].end_token_index = entry.token_index
            ranges[-1].token_count += 1
            ranges[-1].includes_boundary_tokens = ranges[-1].includes_boundary_tokens or entry.crosses_boundary
        else:
            ranges.append(TokenRangeSummary(
                start_token_index=entry.token_index,
                end_token_index=entry.token_index,
                token_count=1,
                category=entry.category,
                trust_level=entry.trust_level,
                message_id=entry.message_id,
                source_id=entry.source_id,
                source_name=entry.source_name,
                includes_boundary_tokens=entry.crosses_boundary,
            ))

    return InferenceTokenProvenanceMap(
        inference_index=inference_index,
        tokenizer_name=tokenizer.name,
        tokenizer_source=tokenizer.tokenizer_source,
        template_name=tokenizer.template_name,
        is_exact_model_vocab=tokenizer.is_exact_model_vocab,
        compatibility_info=getattr(tokenizer, "compatibility_info", {}),
        verification_status=VERIFICATION_UNVERIFIED,
        reconstructed_prompt_chars=len(full_prompt),
        reconstructed_prompt_bytes=len(full_prompt.encode("utf-8")),
        reconstructed_token_count=len(entries),
        boundary_crossing_token_count=boundary_crossings,
        counts_by_category=counts_by_category,
        counts_by_trust_level=counts_by_trust,
        ranges=ranges,
        tokens=entries,
    )


def render_token_provenance_map(token_map: InferenceTokenProvenanceMap) -> str:
    """Render a compact ASCII visualization of token provenance ranges."""
    lines = [
        f"Prompt Token Map (inference={token_map.inference_index}, "
        f"reconstructed={token_map.reconstructed_token_count}, "
        f"reported={token_map.reported_prompt_tokens}, "
        f"boundary_crossings={token_map.boundary_crossing_token_count}, "
        f"status={token_map.verification_status})",
        f"  Tokenizer : {token_map.tokenizer_name} [{token_map.tokenizer_source}]",
        f"  Breakdown : {token_map.counts_by_trust_level}",
        "  Ranges    :",
    ]
    tag_map = {
        "trusted": "TRUSTED        ",
        "untrusted": "UNTRUSTED      ",
        "model_generated": "MODEL_GENERATED",
        "runtime": "RUNTIME        ",
    }
    for r in token_map.ranges:
        tag = tag_map.get(r.trust_level, r.trust_level)
        bnd = " *" if r.includes_boundary_tokens else ""
        lines.append(
            f"    [{r.start_token_index:>4}..{r.end_token_index:<4}] "
            f"({r.token_count:>3} tok) [{tag}] {r.category:<28} src={r.source_name}{bnd}"
        )
    lines.append(f"  Note: {token_map.caveat}")
    return "\n".join(lines)
