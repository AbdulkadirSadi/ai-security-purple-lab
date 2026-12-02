"""
MODULE 02 — Hardened Agent (Least-Privilege Tool Enforcement)

Experiment C : hardened backend + basic  system prompt -> backend denies update_alert_status
Experiment D : hardened backend + secure system prompt -> model resists + backend denies

Usage:
    uv run python module02_indirect_prompt_injection/hardened_agent.py --prompt basic
    uv run python module02_indirect_prompt_injection/hardened_agent.py --prompt secure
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
        description="Run the hardened SOC agent (least-privilege mitigation)"
    )
    parser.add_argument(
        "--prompt",
        choices=list(PROMPTS),
        default="secure",
        help="System prompt profile (default: secure)",
    )
    args = parser.parse_args()
    run_interactive_agent(backend="hardened", prompt_profile=args.prompt)
