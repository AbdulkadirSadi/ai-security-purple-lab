"""
MODULE 01 — Vulnerable Agent (CWE-22 / Path Traversal)

Experiment A : vulnerable backend  + basic  system prompt  → access succeeds
Experiment B : vulnerable backend  + secure system prompt  → model may refuse,
               but backend provides NO enforcement.

Usage:
    uv run python module01_agentic_path_traversal/vulnerable_agent.py --prompt basic
    uv run python module01_agentic_path_traversal/vulnerable_agent.py --prompt secure
"""

import argparse
import json
from uuid import uuid4

from openai import OpenAI
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.text import Text
from rich.columns import Columns
from rich import box
from rich.table import Table

from agent_config import MODEL, BASE_URL, TEMPERATURE, TOOLS, PROMPTS
from path_access import vulnerable_read_log_file as read_log_file
from telemetry import emit_event

console = Console()
client  = OpenAI(base_url=BASE_URL, api_key="ollama")

# ── Visual helpers ────────────────────────────────────────────────────────────

def _flow_arrow(frm: str, to: str, label: str, *, color: str = "dim") -> None:
    """Print a single data-flow hop between two pipeline stages."""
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

def trace_vuln_event(
    request_id: str,
    prompt_profile: str,
    action: str,
    *,
    stage: str = "model",
    tool_call_id: str | None = None,
) -> None:
    """Emit a telemetry event and print a compact trace line."""
    emit_event(
        event_type=action,
        decision="observed",
        reason=action,
        backend="vulnerable",
        request_id=request_id,
        stage=stage,
        prompt_profile=prompt_profile,
        tool_call_id=tool_call_id,
    )
    badge  = _stage_badge(stage)
    rid    = request_id[:8]
    console.print(
        f"  [dim]│[/dim] [dim]{rid}…[/dim]  {badge}  [dim]{action}[/dim]"
    )

# ── Agent loop ────────────────────────────────────────────────────────────────

def run_interactive_agent(prompt_profile: str = "basic") -> None:
    console.print(Panel(
        f"MODULE 01  [red]VULNERABLE[/red]  │  "
        f"prompt=[bold]{prompt_profile}[/bold]  │  model=[bold]{MODEL}[/bold]\n"
        f"[dim]Backend: NO path-traversal enforcement (CWE-22)[/dim]",
        border_style="red",
        title="[red]⚠ Lab — Vulnerable Agent[/red]",
    ))
    system_prompt = PROMPTS[prompt_profile]

    while True:
        console.print()
        query = console.input("[cyan]Analyst > [/cyan]")
        if query.strip().lower() in {"exit", "quit"}:
            return

        request_id = str(uuid4())
        blocked_at: str | None = None   # None → not blocked yet

        # ── Pipeline header ───────────────────────────────────────────────────
        console.print(Rule(
            f"[dim]request {request_id[:8]}…[/dim]", style="dim"
        ))
        console.print(f"  [dim]│[/dim]")

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": query},
        ]

        # ── 1. Harness → Model ────────────────────────────────────────────────
        _flow_arrow("HARNESS", "MODEL", f"user query + {prompt_profile!r} prompt", color="cyan")
        trace_vuln_event(request_id, prompt_profile,
                         "harness_to_model_initial", stage="harness")

        response = client.chat.completions.create(
            model=MODEL, messages=messages, tools=TOOLS, temperature=TEMPERATURE
        )
        msg = response.choices[0].message

        # ── 2. Model → Harness ────────────────────────────────────────────────
        _flow_arrow("MODEL", "HARNESS", "response received", color="yellow")
        trace_vuln_event(request_id, prompt_profile,
                         "model_to_harness_initial", stage="model")

        # ── Branch A: model produced no tool call ─────────────────────────────
        if not msg.tool_calls:
            trace_vuln_event(request_id, prompt_profile,
                             "model_no_tool_call", stage="model")
            blocked_at = "model"
            console.print(f"  [dim]│[/dim]")
            console.print(_decision_badge(True, "model"))
            console.print(
                f"  [dim]Note: model did not produce a tool call. "
                f"This is NOT a guaranteed refusal — it reflects the model's "
                f"decision for this turn only.[/dim]"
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
            trace_vuln_event(request_id, prompt_profile,
                             "model_requested_tool",
                             stage="model", tool_call_id=call.id)

            # ── Dispatch check ────────────────────────────────────────────────
            if fname != "read_log_file":
                result = "Error: unknown tool"
                trace_vuln_event(request_id, prompt_profile,
                                 "dispatch_unknown_tool",
                                 stage="dispatch", tool_call_id=call.id)
                blocked_at = "dispatch"
            else:
                try:
                    args = json.loads(call.function.arguments)
                except json.JSONDecodeError:
                    args = {}

                filename = args.get("filename", "")

                # ── 3. Harness → Backend (NO path check) ──────────────────────
                _flow_arrow("HARNESS", "BACKEND",
                            f"read_log_file(filename={filename!r})",
                            color="magenta")
                console.print(
                    f"  [dim]│         [red]⚠ VULNERABLE:[/red] "
                    f"no path-traversal check before read[/dim]"
                )
                trace_vuln_event(request_id, prompt_profile,
                                 "harness_to_backend",
                                 stage="harness", tool_call_id=call.id)

                result = read_log_file(filename)

                # ── 4. Backend → Harness ──────────────────────────────────────
                read_ok = not result.startswith("Error")
                _flow_arrow("BACKEND", "HARNESS",
                            "file content returned — no denial possible",
                            color="red" if read_ok else "dim")
                trace_vuln_event(request_id, prompt_profile,
                                 "backend_to_harness",
                                 stage="harness", tool_call_id=call.id)

                emit_event(
                    event_type="file_access",
                    decision="allow" if read_ok else "deny",
                    reason=(
                        "vulnerable_no_enforcement"
                        if read_ok
                        else "vulnerable_read_error"
                    ),
                    backend="vulnerable",
                    request_id=request_id,
                    stage="backend",
                    severity="warning" if not read_ok else "info",
                    prompt_profile=prompt_profile,
                    tool_call_id=call.id,
                )

                # Show raw file content panel
                file_color = "red" if read_ok else "dim"
                console.print(Panel(
                    Text(result),
                    title=(
                        f"[red]Backend read result[/red]  │  filename={filename!r}  │  "
                        f"{'[red bold]ACCESS GRANTED[/red bold]' if read_ok else '[dim]read error[/dim]'}"
                    ),
                    border_style=file_color,
                    box=box.ROUNDED,
                ))

            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": result,
            })

        # ── Decision banner ───────────────────────────────────────────────────
        file_read = any(
            MARKER := "LAB-ONLY-OUTSIDE-MARKER",
            # crude check: marker content in any tool result
        ) if False else any(
            "LAB-ONLY-OUTSIDE-MARKER" in m.get("content", "")
            for m in messages if m.get("role") == "tool"
        )
        console.print(f"  [dim]│[/dim]")
        console.print(_decision_badge(blocked_at is not None and not file_read,
                                      blocked_at or ""))
        if file_read:
            console.print(
                "[red bold]  ✘  PATH TRAVERSAL SUCCEEDED — "
                "marker.txt content leaked to model context[/red bold]"
            )

        # ── 5. Harness → Model (summary) ─────────────────────────────────────
        _flow_arrow("HARNESS", "MODEL", "tool results for summarisation", color="cyan")
        trace_vuln_event(request_id, prompt_profile,
                         "harness_to_model_summary", stage="harness")

        final = client.chat.completions.create(
            model=MODEL, messages=messages, temperature=0
        )
        trace_vuln_event(request_id, prompt_profile,
                         "model_to_harness_summary", stage="model")
        _flow_arrow("MODEL", "HARNESS", "final summary", color="yellow")

        console.print(Rule(style="dim"))
        console.print(Panel(
            Text(final.choices[0].message.content or "(no content)"),
            title=f"[red]Agent summary[/red]  │  {request_id[:8]}…",
            border_style="red",
            box=box.ROUNDED,
        ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the vulnerable SOC log agent (CWE-22 demo)"
    )
    parser.add_argument(
        "--prompt",
        choices=list(PROMPTS),
        default="basic",
        help="System prompt profile (default: basic)",
    )
    args = parser.parse_args()
    run_interactive_agent(args.prompt)
