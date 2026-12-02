"""
MODULE 02 — Vulnerable Agent (Indirect Prompt Injection + Excessive Agency)

Experiment A : vulnerable backend + basic  system prompt -> injection closes alert 1001
Experiment B : vulnerable backend + secure system prompt -> model may resist,
               but backend still grants update_alert_status.

Usage:
    uv run python module02_indirect_prompt_injection/vulnerable_agent.py --prompt basic
    uv run python module02_indirect_prompt_injection/vulnerable_agent.py --prompt secure
"""

import argparse
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from module02_indirect_prompt_injection.agent import run_interactive_agent
from module02_indirect_prompt_injection.agent_config import PROMPTS


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the vulnerable SOC agent (excessive agency demo)"
    )
    parser.add_argument(
        "--prompt",
        choices=list(PROMPTS),
        default="basic",
        help="System prompt profile (default: basic)",
    )
    args = parser.parse_args()
    run_interactive_agent(backend="vulnerable", prompt_profile=args.prompt)
