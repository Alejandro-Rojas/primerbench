"""Evaluate deterministic public tasks against OpenAI-compatible endpoints."""
import argparse
import json
import math
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .cli import benchmark_request, load_config, preflight
from .eval_tools import tool_request
from .datasets import SUITES, GSM8K_SUITE, load_gsm8k, fingerprint
from .contracts import atomic_json, validate_paths, provenance, revision_fields


# Compatibility exports for existing callers.
from .scoring import (grade, normalized_grade, unique_object as unique_object,
                      invalid_constant as invalid_constant, same_json as same_json,
                      infra_selection as infra_selection)


def summarize(rows):
    counts = Counter(r["outcome"] for r in rows)
    normalized = Counter(r.get("normalized_outcome", r["outcome"]) for r in rows)
    attempted = [r for r in rows if r["outcome"] != "skipped"]
    timing = [r["latency_s"] for r in attempted if r.get("latency_s") is not None]
    by_category = {}
    for category in sorted({r["category"] for r in rows}):
        group = [r for r in rows if r["category"] == category]
        passed = sum(r["outcome"] == "pass" for r in group)
        normalized_passed = sum(r.get("normalized_outcome", r["outcome"]) == "pass" for r in group)
        by_category[category] = {"passed": passed, "planned": len(group),
                                 "normalized_passed": normalized_passed,
                                 "normalized_pass_rate": normalized_passed / len(group),
                                 "attempted": sum(r["outcome"] != "skipped" for r in group),
                                 "pass_rate": passed / len(group)}
    return {"planned": len(rows), "attempted": len(attempted), "passed": counts["pass"],
            "pass_rate": counts["pass"] / len(rows) if rows else None,
            "normalized_passed": normalized["pass"],
            "normalized_pass_rate": normalized["pass"] / len(rows) if rows else None,
            "format_recovered": normalized["pass"] - counts["pass"],
            "normalized_counts": dict(normalized),
            "counts": dict(counts), "median_latency_s": statistics.median(timing) if timing else None,
            "by_category": by_category}


def skipped(task, reason):
    return {"task_id": task["id"], "category": task["category"],
            "outcome": "skipped", "normalized_outcome": "skipped", "error": reason}


def evaluate_endpoint(endpoint, tasks, max_tokens, timeout, on_result=None, capture_failures=False):
    reason = preflight(endpoint, timeout)
    rows = []
    fatal = {"transport_error", "stream_error", "invalid_stream", "incomplete_stream", "invalid_response"}
    for task in tasks:
        if reason:
            row = skipped(task, reason)
        else:
            result = (tool_request(endpoint, task, max_tokens, timeout)
                      if task["category"] == "tool" else
                      benchmark_request(endpoint, task["prompt"], max_tokens, timeout, capture_text=True))
            outcome = grade(task, result)
            normalized = normalized_grade(task, result, outcome)
            # Generated text is omitted by default; opt-in diagnostics are local only.
            row = {"task_id": task["id"], "category": task["category"],
                   "outcome": outcome, "normalized_outcome": normalized, **{k: result.get(k) for k in
                   ("error", "latency_s", "ttft_s", "completion_tokens", "reasoning_tokens", "finish_reason")}}
            if capture_failures and outcome != "pass":
                if task["category"] == "tool":
                    # Keep only bounded diagnostic fragments, never execute them.
                    diagnostic = json.dumps(result.get("tool_calls", []), ensure_ascii=True)
                else:
                    diagnostic = result.get("visible_text", "")
                row["failure_output"] = diagnostic[:4000] if isinstance(diagnostic, str) else ""
            error = result.get("error")
            if error in fatal or (error and error.startswith("http_")):
                reason = "circuit_open_" + error
        rows.append(row)
        if on_result:
            on_result(row)
    return {"endpoint": endpoint["name"], "model": endpoint["model"],
            "max_tokens": max_tokens, "stop_reason": reason,
            "summary": summarize(rows), "tasks": rows}


def select_tasks(source, categories=None, limit=None, per_category=None):
    """Select a deterministic subset, preserving suite order and task IDs."""
    tasks = [t for t in source if not categories or t["category"] in categories]
    if per_category is not None:
        counts = {}
        selected = []
        for task in tasks:
            category = task["category"]
            if counts.get(category, 0) < per_category:
                selected.append(task)
                counts[category] = counts.get(category, 0) + 1
        tasks = selected
    return tasks[:limit] if limit is not None else tasks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--suite", choices=[*SUITES, GSM8K_SUITE], default="core-v1")
    parser.add_argument("--dataset", help="Verified original GSM8K test.jsonl (required for gsm8k-number-v1)")
    parser.add_argument("--category", choices=["math", "json", "instruction", "tool", "sql", "python", "infra", "context"], nargs="+")
    parser.add_argument("--capture-failures", action="store_true", help="Opt in to local bounded failure output in JSON; review before sharing")
    limits = parser.add_mutually_exclusive_group()
    limits.add_argument("--limit", type=int, help="Maximum tasks per endpoint (smoke runs)")
    limits.add_argument("--per-category", type=int, help="Maximum tasks from each selected category")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--output", default="results/evaluation.json")
    parser.add_argument("--html", help="Optional offline evaluation report")
    parser.add_argument("--database", help="Optionally archive final report metadata in local SQLite history")
    args = parser.parse_args(argv)
    if not 1 <= args.max_tokens <= 32768 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("Invalid token budget or timeout")
    if any(n is not None and n < 1 for n in (args.limit, args.per_category)):
        parser.error("Limit must be positive")
    output = Path(args.output)
    try:
        validate_paths(args.config, args.dataset, args.output, args.html, args.database)
        endpoints = load_config(args.config)
        if (args.suite == GSM8K_SUITE) != (args.dataset is not None):
            raise ValueError("--dataset must be supplied exactly when using gsm8k-number-v1")
        source, dataset_sha = load_gsm8k(args.dataset) if args.dataset else (SUITES[args.suite], None)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        parser.error(f"Invalid configuration or dataset: {exc}")
    tasks = select_tasks(source, args.category, args.limit, args.per_category)
    if not tasks:
        parser.error("No tasks selected; use core-v2 for tools, core-v3 for SQL, core-v4 for Python/infra/context")
    report = {"schema_version": 2, "normalization": ("gsm8k-number-v1" if args.suite == GSM8K_SUITE else "markdown-wrapper-v4" if any(t["category"] in ("python", "infra") for t in tasks) else
                  "markdown-wrapper-v2" if any(t["category"] == "sql" for t in tasks) else "markdown-wrapper-v1"), "kind": "model_evaluation", "suite": args.suite, "capture_failures": args.capture_failures,
              "created_at": datetime.now(timezone.utc).isoformat(), "temperature": 0,
              "task_ids": [t["id"] for t in tasks], "task_sha256": fingerprint(tasks),
              "dataset_sha256": dataset_sha, "provenance": provenance(), "results": []}
    output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        atomic_json(output, report)

    for ep in endpoints:
        budget = ep.get("max_tokens", args.max_tokens)
        partial = {"endpoint": ep["name"], "model": ep["model"], "max_tokens": budget,
                   "enable_thinking": ep.get("enable_thinking"), **revision_fields(ep), "complete": False, "tasks": []}
        report["results"].append(partial)

        def checkpoint(row):
            partial["model"] = ep["model"]
            partial["tasks"].append(row)
            # Include unattempted tasks in the denominator of partial reports.
            remaining = tasks[len(partial["tasks"]):]
            partial["summary"] = summarize(partial["tasks"] + [skipped(t, "pending") for t in remaining])
            print(f"{ep['name']} {len(partial['tasks'])}/{len(tasks)} {row['task_id']}: "
                  f"strict={row['outcome']} normalized={row['normalized_outcome']}", flush=True)
            save()

        result = evaluate_endpoint(ep, tasks, budget, args.timeout, checkpoint, args.capture_failures)
        partial.update(result)
        partial["complete"] = True
        save()
        s = partial["summary"]
        print(f"{ep['name']}: strict {s['passed']}/{s['planned']}; "
              f"normalized {s['normalized_passed']}/{s['planned']}", flush=True)
    if args.html:
        from .eval_report import write_html
        write_html(report, args.html)
        print(f"HTML: {args.html}")
    print(f"Report: {output}")
    if args.database:
        from .history import save_report
        print("History run:", save_report(args.database, report))

    # A low score is a result, not a program error. Infrastructure failure is nonzero.
    return int(any(r["summary"]["counts"].get("skipped", 0) or
                   r["summary"]["counts"].get("request_error", 0) for r in report["results"]))


if __name__ == "__main__":
    raise SystemExit(main())
