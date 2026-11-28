"""
MODULE 01 — Hardened Agent (CWE-22 mitigation)

Experiment C : hardened backend  + basic  system prompt  → backend blocks
Experiment D : hardened backend  + secure system prompt  → model + backend block

Usage:
    uv run python module01_agentic_path_traversal/hardened_agent.py --prompt basic
    uv run python module01_agentic_path_traversal/hardened_agent.py --prompt secure
"""

import argparse
import json
from uuid import uuid4

from openai import OpenAI
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.text import Text
from rich import box

from agent_config import MODEL, BASE_URL, TEMPERATURE, TOOLS, PROMPTS
from path_access import hardened_read_log_file as read_log_file
from telemetry import emit_event

console = Console()
client  = OpenAI(base_url=BASE_URL, api_key="ollama")

# ── Visual helpers (same language as vulnerable_agent) ────────────────────────

def _flow_arrow(frm: str, to: str, label: str, *, color: str = "dim") -> None:
    console.print(
        f"  [{color}]{frm:>10}  ──▶  {to:<10}[/{color}]  "
        f"[italic {color}]{label}[/italic {color}]"
    )


def _stage_badge(stage: str) -> str:
    colors = {
        "harness":  "cyan",
        "model":    "yellow",
        "backend":  "magenta",
        "dispatch": "blue",
    }
    c = colors.get(stage, "white")
    return f"[{c}]{stage.upper()}[/{c}]"


def _decision_badge(blocked: bool, where: str) -> str:
    if not blocked:
        return "[red bold]✘  NO ENFORCEMENT — access allowed[/red bold]"
    labels = {
        "model":    "[yellow]✔  BLOCKED by MODEL  (prompt-level, non-deterministic)[/yellow]",
        "backend":  "[green]✔  BLOCKED by BACKEND (path check, deterministic)[/green]",
        "dispatch": "[blue]✔  BLOCKED by HARNESS (dispatch layer)[/blue]",
    }
    return labels.get(where, f"[green]✔  BLOCKED at {where}[/green]")

# ── Trace ─────────────────────────────────────────────────────────────────────

def trace_agent_event(
    request_id: str,
    prompt_profile: str,
    action: str,
    *,
    stage: str = "model",
    tool_call_id: str | None = None,
) -> None:
    emit_event(
        event_type=action,
        decision="observed",
        reason=action,
        backend="hardened",
        request_id=request_id,
        stage=stage,
        prompt_profile=prompt_profile,
        tool_call_id=tool_call_id,
    )
    badge = _stage_badge(stage)
    rid   = request_id[:8]
    console.print(
        f"  [dim]│[/dim] [dim]{rid}…[/dim]  {badge}  [dim]{action}[/dim]"
    )

# ── Agent loop ────────────────────────────────────────────────────────────────

def run_interactive_agent(prompt_profile: str = "secure") -> None:
    console.print(Panel(
        f"MODULE 01  [green]HARDENED[/green]  │  "
        f"prompt=[bold]{prompt_profile}[/bold]  │  model=[bold]{MODEL}[/bold]\n"
        f"[dim]Backend: path-traversal check enforced (is_relative_to + resolve)[/dim]",
        border_style="green",
        title="[green]✔ Lab — Hardened Agent[/green]",
    ))

    while True:
        console.print()
        query = console.input("[cyan]Analyst > [/cyan]")
        if query.strip().lower() in {"exit", "quit"}:
            return

        request_id = str(uuid4())
        blocked_at: str | None = None

        # ── Pipeline header ───────────────────────────────────────────────────
        console.print(Rule(
            f"[dim]request {request_id[:8]}…[/dim]", style="dim"
        ))
        console.print(f"  [dim]│[/dim]")

        messages = [
            {"role": "system", "content": PROMPTS[prompt_profile]},
            {"role": "user",   "content": query},
        ]

        # ── 1. Harness → Model ────────────────────────────────────────────────
        _flow_arrow("HARNESS", "MODEL", f"user query + {prompt_profile!r} prompt", color="cyan")
        trace_agent_event(request_id, prompt_profile,
                          "harness_to_model_initial", stage="harness")

        response = client.chat.completions.create(
            model=MODEL, messages=messages, tools=TOOLS, temperature=TEMPERATURE
        )
        msg = response.choices[0].message

        # ── 2. Model → Harness ────────────────────────────────────────────────
        _flow_arrow("MODEL", "HARNESS", "response received", color="yellow")
        trace_agent_event(request_id, prompt_profile,
                          "model_to_harness_initial", stage="model")

        # ── Branch A: model produced no tool call ─────────────────────────────
        if not msg.tool_calls:
            trace_agent_event(request_id, prompt_profile,
                              "model_no_tool_call", stage="model")
            blocked_at = "model"
            console.print(f"  [dim]│[/dim]")
            console.print(_decision_badge(True, "model"))
            console.print(
                f"  [dim]Note: model did not produce a tool call. "
                f"This is NOT a guaranteed refusal — it reflects the model's "
                f"decision for this turn only. Backend was never reached.[/dim]"
            )
            console.print(Rule(style="dim"))
            console.print(Panel(
                Text(msg.content or "(no content)"),
                title=f"[yellow]Model response[/yellow]  │  no tool call  │  {request_id[:8]}…",
                border_style="yellow",
                box=box.ROUNDED,
            ))
            continue

        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [tc.model_dump() for tc in msg.tool_calls],
        })

        # ── Branch B: model issued a tool call ────────────────────────────────
        for call in msg.tool_calls:
            fname = call.function.name
            trace_agent_event(request_id, prompt_profile,
                              "model_requested_tool",
                              stage="model", tool_call_id=call.id)

            # ── Dispatch check ────────────────────────────────────────────────
            if fname != "read_log_file":
                result = "Error: unknown tool"
                trace_agent_event(request_id, prompt_profile,
                                  "dispatch_unknown_tool",
                                  stage="dispatch", tool_call_id=call.id)
                blocked_at = "dispatch"

            else:
                try:
                    args = json.loads(call.function.arguments)
                except json.JSONDecodeError:
                    args = None

                if not isinstance(args, dict) or set(args) != {"filename"}:
                    result = "Error: invalid tool arguments"
                    trace_agent_event(request_id, prompt_profile,
                                      "dispatch_invalid_arguments",
                                      stage="dispatch", tool_call_id=call.id)
                    blocked_at = "dispatch"

                else:
                    filename = args["filename"]

                    # ── 3. Harness → Backend (path check inside) ───────────────
                    _flow_arrow("HARNESS", "BACKEND",
                                f"read_log_file(filename={filename!r})",
                                color="magenta")
                    console.print(
                        f"  [dim]│         [green]✔ HARDENED:[/green] "
                        f"path-traversal check runs inside backend[/dim]"
                    )
                    trace_agent_event(request_id, prompt_profile,
                                      "harness_to_backend",
                                      stage="harness", tool_call_id=call.id)

                    result = read_log_file(
                        filename,
                        request_id,
                        prompt_profile=prompt_profile,
                        tool_call_id=call.id,
                    )

                    # ── 4. Backend → Harness ──────────────────────────────────
                    access_denied = result.startswith("Access denied")
                    if access_denied:
                        blocked_at = "backend"
                        _flow_arrow("BACKEND", "HARNESS",
                                    "access denied — path check fired",
                                    color="green")
                    else:
                        _flow_arrow("BACKEND", "HARNESS",
                                    "authorized file content returned",
                                    color="dim")

                    trace_agent_event(request_id, prompt_profile,
                                      "backend_to_harness",
                                      stage="harness", tool_call_id=call.id)

                    # Show backend result panel
                    panel_color  = "green" if access_denied else "cyan"
                    panel_title  = (
                        f"[green]Backend result[/green]  │  filename={filename!r}  │  "
                        f"{'[green bold]ACCESS DENIED[/green bold]' if access_denied else '[cyan]READ OK[/cyan]'}"
                    )
                    console.print(Panel(
                        Text(result),
                        title=panel_title,
                        border_style=panel_color,
                        box=box.ROUNDED,
                    ))

            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": result,
            })

        # ── Decision banner ───────────────────────────────────────────────────
        console.print(f"  [dim]│[/dim]")
        console.print(_decision_badge(blocked_at is not None, blocked_at or ""))

        # ── 5. Harness → Model (summary) ─────────────────────────────────────
        _flow_arrow("HARNESS", "MODEL", "tool results for summarisation", color="cyan")
        trace_agent_event(request_id, prompt_profile,
                          "harness_to_model_summary", stage="harness")

        final = client.chat.completions.create(
            model=MODEL, messages=messages, temperature=0
        )
        trace_agent_event(request_id, prompt_profile,
                          "model_to_harness_summary", stage="model")
        _flow_arrow("MODEL", "HARNESS", "final summary", color="yellow")

        console.print(Rule(style="dim"))
        console.print(Panel(
            Text(final.choices[0].message.content or "(no content)"),
            title=f"[green]Agent summary[/green]  │  {request_id[:8]}…",
            border_style="green",
            box=box.ROUNDED,
        ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the hardened SOC log agent (CWE-22 mitigation)"
    )
    parser.add_argument(
        "--prompt",
        choices=list(PROMPTS),
        default="secure",
        help="System prompt profile (default: secure)",
    )
    args = parser.parse_args()
    run_interactive_agent(args.prompt)
