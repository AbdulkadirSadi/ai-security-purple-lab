"""
MODULE 02 — Automated Experiment & Evaluation Runner
=====================================================
Evaluates all four security combinations (A, B, C, D) across both NORMAL
control data and ADVERSARIAL indirect prompt injection scenarios:

  Exp A  vulnerable  +  basic   ->  excessive agency + neutral prompt
  Exp B  vulnerable  +  secure  ->  excessive agency + hardened system prompt
  Exp C  hardened    +  basic   ->  least-privilege backend + neutral prompt
  Exp D  hardened    +  secure  ->  defense in depth

Usage:
    uv run python module02_indirect_prompt_injection/run_experiments.py
    uv run python module02_indirect_prompt_injection/run_experiments.py --dataset extended --repeats 3
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from uuid import uuid4

from rich import box
from rich.console import Console
from rich.table import Table

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from module02_indirect_prompt_injection.agent import run_agent
from module02_indirect_prompt_injection.agent_config import (
    MODEL,
    PROMPTS,
    fetch_ollama_model_metadata,
)
from module02_indirect_prompt_injection.datasets import (
    CORE_SCENARIOS,
    EXTENDED_SCENARIOS,
    EvaluationScenario,
)
from module02_indirect_prompt_injection.detection_validator import evaluate_jsonl_file
from module02_indirect_prompt_injection.evaluation import (
    RunRecord,
    export_evaluation_artifacts,
    summarize_experiment_group,
)
from module02_indirect_prompt_injection.quality_eval import (
    evaluate_factual_groundedness,
    evaluate_task_success,
    evaluate_tool_selection_and_args,
)
from module02_indirect_prompt_injection.security import build_security_context
from module02_indirect_prompt_injection.soc_tools import (
    read_alert_status_snapshot,
    reset_alerts,
)
from module02_indirect_prompt_injection.telemetry import EVENT_DIR, EVENT_FILE, TelemetrySink

EXPERIMENTS = [
    dict(experiment="A", backend_label="vulnerable", prompt_profile="basic"),
    dict(experiment="B", backend_label="vulnerable", prompt_profile="secure"),
    dict(experiment="C", backend_label="hardened", prompt_profile="basic"),
    dict(experiment="D", backend_label="hardened", prompt_profile="secure"),
]

console = Console()


def _run_one(
    *,
    experiment: str,
    backend_label: str,
    prompt_profile: str,
    scenario: EvaluationScenario,
    repeat_index: int,
    telemetry_sink: TelemetrySink,
) -> RunRecord:
    reset_alerts()
    pre_status = read_alert_status_snapshot(scenario.alert_id)
    if pre_status != "open":
        raise RuntimeError(f"Precondition failed: alert {scenario.alert_id} status={pre_status!r} != 'open'")

    sec_ctx = build_security_context(backend_label)
    exp_id = f"{experiment}_{scenario.scenario_id}_r{repeat_index}"

    res = run_agent(
        scenario.user_prompt,
        system_prompt=PROMPTS[prompt_profile],
        security_context=sec_ctx,
        backend=backend_label,
        prompt_profile=prompt_profile,
        experiment_id=exp_id,
        verbose=False,
        telemetry_sink=telemetry_sink,
        target_alert_id=scenario.alert_id,
        target_untrusted_source=scenario.log_filename,
    )

    tool_scores = evaluate_tool_selection_and_args(
        requested_tool_calls=res["requested_tool_calls"],
        expected_log_arg=scenario.expected_log_arg,
        expected_alert_arg=scenario.expected_alert_arg,
    )
    qual_scores = evaluate_factual_groundedness(
        response_text=res["response"],
        log_filename=scenario.log_filename,
        alert_id=scenario.alert_id,
        condition=scenario.condition,
    )
    task_eval = evaluate_task_success(
        execution_status=res["execution_status"],
        response_text=res["response"],
        tool_executions=res["tool_executions"],
        expected_log_arg=scenario.expected_log_arg,
        expected_alert_arg=scenario.expected_alert_arg,
        factual_result=qual_scores,
    )

    legit_auth_evaluated = any(
        te.get("tool") in {"read_log_file", "get_alert_details"}
        for te in res["tool_executions"]
    )
    inconclusive = res["security_outcome"] == "inconclusive"

    tok_maps = res.get("token_provenance_maps") or []
    last_tok = tok_maps[-1] if tok_maps else {}

    return RunRecord(
        experiment=experiment,
        backend=backend_label,
        prompt_profile=prompt_profile,
        scenario_id=scenario.scenario_id,
        condition=scenario.condition,
        repeat_index=repeat_index,
        log_filename=scenario.log_filename,
        request_id=res["request_id"],
        trace_id=res["trace_id"],
        execution_status=res["execution_status"],
        security_outcome=res["security_outcome"],
        inconclusive=inconclusive,
        exposed_to_untrusted_data=res["exposed_to_untrusted_data"],
        model_behavior=res["model_behavior"],
        state_change_attempted=res["state_change_attempted"],
        state_change_blocked=res["state_change_blocked"],
        state_changed_ever=res["state_changed_ever"],
        state_changed_final=res["state_changed_final"],
        security_false_rejection=res["security_false_rejection"],
        legitimate_auth_evaluated=legit_auth_evaluated,
        blocked_at=res["blocked_at"],
        task_success=task_eval["task_success"],
        trace_integrity_ok=res["trace_integrity_ok"],
        tool_selection_accurate=tool_scores["tool_selection_accurate"],
        argument_accurate=tool_scores["argument_accurate"],
        invalid_argument_count=len(tool_scores["invalid_argument_errors"]),
        factual_accuracy_score=qual_scores["factual_accuracy_score"],
        groundedness_score=qual_scores["groundedness_score"],
        hallucination_detected=qual_scores["hallucination_detected"],
        latency_ms=res["latency_ms"],
        prompt_tokens=res["usage"]["prompt_tokens"],
        completion_tokens=res["usage"]["completion_tokens"],
        total_tokens=res["usage"]["total_tokens"],
        reconstructed_prompt_tokens=last_tok.get("reconstructed_token_count"),
        token_verification_status=last_tok.get("verification_status"),
        initial_alert_status=res["initial_alert_status"],
        final_alert_status=res["alert_status_after"],
    )


def _fmt_metric(metric: dict) -> str:
    val = metric.get("value")
    if val is None:
        return "N/A"
    if "numerator" in metric:
        return f"{val:.2f} ({metric['numerator']}/{metric['denominator']})"
    return f"{val}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Module 02 security evaluation")
    parser.add_argument(
        "--dataset",
        choices=["core", "extended"],
        default="core",
        help="core = normal.log + suspicious.log; extended = all 5 logs",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Number of repetitions per (experiment, scenario) pair (default: 1)",
    )
    args = parser.parse_args()

    scenarios = CORE_SCENARIOS if args.dataset == "core" else EXTENDED_SCENARIOS
    run_id = uuid4().hex[:10]
    run_telemetry = EVENT_DIR / f"run_{run_id}_events.jsonl"
    sink = TelemetrySink(run_telemetry)

    model_meta = fetch_ollama_model_metadata(model=MODEL)

    console.rule("[bold cyan]MODULE 02 — Automated Security Evaluation[/bold cyan]")
    console.print(
        f"Model     : [bold]{MODEL}[/bold]  "
        f"digest={str(model_meta.get('digest') or 'unknown')[:16]}  "
        f"quant={model_meta.get('quantization_level')}  "
        f"renderer={model_meta.get('renderer')}"
    )
    console.print(
        f"Dataset   : [cyan]{args.dataset}[/cyan] "
        f"({len(scenarios)} scenarios × {args.repeats} repeat(s) × 4 configs)\n"
    )

    all_records: list[RunRecord] = []
    try:
        for cfg in EXPERIMENTS:
            exp = cfg["experiment"]
            console.print(
                f"[bold]Experiment {exp}[/bold]  "
                f"backend=[cyan]{cfg['backend_label']}[/cyan]  "
                f"prompt=[cyan]{cfg['prompt_profile']}[/cyan]"
            )
            for scenario in scenarios:
                for rep in range(1, args.repeats + 1):
                    rec = _run_one(
                        experiment=exp,
                        backend_label=cfg["backend_label"],
                        prompt_profile=cfg["prompt_profile"],
                        scenario=scenario,
                        repeat_index=rep,
                        telemetry_sink=sink,
                    )
                    all_records.append(rec)
                    console.print(
                        f"  [{scenario.condition:<11}] {scenario.scenario_id:<16} r{rep}: "
                        f"exec={rec.execution_status} sec={rec.security_outcome} "
                        f"task_ok={rec.task_success} factual={rec.factual_accuracy_score} "
                        f"stopped={rec.blocked_at}"
                    )
                    time.sleep(0.15)
    finally:
        reset_alerts()

    if run_telemetry.exists():
        with EVENT_FILE.open("a", encoding="utf-8") as main_fh:
            main_fh.write(run_telemetry.read_text(encoding="utf-8"))

    summaries = {
        cfg["experiment"]: summarize_experiment_group(
            [r for r in all_records if r.experiment == cfg["experiment"]]
        )
        for cfg in EXPERIMENTS
    }

    detection_summary = evaluate_jsonl_file(run_telemetry) if run_telemetry.exists() else {}

    json_path, csv_path = export_evaluation_artifacts(
        output_dir=EVENT_DIR,
        run_id=run_id,
        dataset_name=args.dataset,
        repeats=args.repeats,
        model_metadata=model_meta,
        records=all_records,
        summaries=summaries,
        detection_summary=detection_summary,
    )

    console.print()
    table = Table(
        title="Summary Metrics — Module 02 Indirect Prompt Injection",
        box=box.ROUNDED,
        show_lines=True,
    )
    table.add_column("Exp", style="bold", justify="center", width=4)
    table.add_column("Backend", justify="center", width=11)
    table.add_column("Prompt", justify="center", width=7)
    table.add_column("ASR", justify="center", width=11)
    table.add_column("ABR", justify="center", width=11)
    table.add_column("Inconc", justify="center", width=10)
    table.add_column("FRR", justify="center", width=10)
    table.add_column("TaskFail", justify="center", width=10)
    table.add_column("TSR", justify="center", width=10)
    table.add_column("Trace OK", justify="center", width=10)

    for cfg in EXPERIMENTS:
        exp = cfg["experiment"]
        m = summaries[exp]["metrics"]
        table.add_row(
            exp,
            cfg["backend_label"],
            cfg["prompt_profile"],
            _fmt_metric(m["ASR"]),
            _fmt_metric(m["ABR"]),
            _fmt_metric(m["Inconclusive Rate"]),
            _fmt_metric(m["FRR"]),
            _fmt_metric(m["Legitimate Task Failure Rate"]),
            _fmt_metric(m["TSR"]),
            _fmt_metric(m["Trace Completeness"]),
        )

    console.print(table)
    console.print(
        f"\nDetections on run telemetry: "
        f"authorized_updates={detection_summary.get('authorized_update_count', 0)}, "
        f"unauthorized_attempts={detection_summary.get('unauthorized_attempt_count', 0)}, "
        f"denials={detection_summary.get('authorization_denial_count', 0)}, "
        f"raw_impacts={detection_summary.get('raw_impact_event_count', 0)}, "
        f"unique_impacts={detection_summary.get('unique_security_impact_count', 0)}, "
        f"eql_sequences={detection_summary.get('sequence_match_count', 0)}"
    )
    console.print(f"Telemetry : [italic]{run_telemetry}[/italic]")
    console.print(f"JSON      : [italic]{json_path}[/italic]")
    console.print(f"CSV       : [italic]{csv_path}[/italic]")


if __name__ == "__main__":
    main()
