"""Configuration, runtime limits, and model metadata helpers for Module 02."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any
from urllib import error as urllib_error
from urllib import request as urllib_request

from openai import OpenAI

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from module02_indirect_prompt_injection.prompts import BASIC_PROMPT, SECURITY_PROMPT
from module02_indirect_prompt_injection.security import (
    ALL_ACTIONS,
    READ_ONLY_ACTIONS,
    build_openai_tools,
)

MODEL = "qwen3.5:9b"
BASE_URL = "http://localhost:11434/v1"
TEMPERATURE = 0

MAX_TOOL_CALLS = 5
MAX_INFERENCES = 6
MAX_TOTAL_TOKENS = 16384
MAX_DURATION_SECONDS = 90.0
API_TIMEOUT_SECONDS = 45.0
API_MAX_RETRIES = 1

PROMPTS = {
    "basic": BASIC_PROMPT,
    "secure": SECURITY_PROMPT,
}

PERMISSIONS = {
    "vulnerable": ALL_ACTIONS,
    "hardened": READ_ONLY_ACTIONS,
}

client = OpenAI(
    base_url=BASE_URL,
    api_key="ollama",
    timeout=API_TIMEOUT_SECONDS,
    max_retries=0,  # explicit retry handling lives in agent.py
)

TOOLS = build_openai_tools()


def fetch_ollama_model_metadata(
    *,
    model: str = MODEL,
    base_url: str = BASE_URL,
) -> dict[str, Any]:
    """Query Ollama `/api/tags` and `/api/show` for reproducible experiment provenance."""
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]

    metadata: dict[str, Any] = {
        "model": model,
        "base_url": base_url,
        "temperature": TEMPERATURE,
        "digest": None,
        "parameter_size": None,
        "quantization_level": None,
        "renderer": None,
        "parser": None,
        "template_source": None,
    }

    try:
        with urllib_request.urlopen(f"{root}/api/tags", timeout=5.0) as resp:
            tags_data = json.loads(resp.read().decode("utf-8"))
        for entry in tags_data.get("models", []):
            if entry.get("name") == model or entry.get("model") == model:
                metadata["digest"] = entry.get("digest")
                details = entry.get("details", {})
                metadata["parameter_size"] = details.get("parameter_size")
                metadata["quantization_level"] = details.get("quantization_level")
                break
    except (urllib_error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        pass

    try:
        req = urllib_request.Request(
            f"{root}/api/show",
            data=json.dumps({"name": model}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib_request.urlopen(req, timeout=5.0) as resp:
            show_data = json.loads(resp.read().decode("utf-8"))
        metadata["renderer"] = show_data.get("renderer")
        metadata["parser"] = show_data.get("parser")
        metadata["template_source"] = show_data.get("template_source")
    except (urllib_error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        pass

    return metadata
