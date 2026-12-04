"""Evaluate deterministic public tasks against OpenAI-compatible endpoints."""
import argparse
import json
import math
import re
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .cli import benchmark_request, load_config, preflight
from .eval_tasks import TASKS
from .eval_expanded import EXPANDED_TASKS
from .eval_tools import tool_request
from .eval_sql import SQL_TASKS, grade_sql
from .eval_advanced import EXTRA_TASKS, grade_python


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def invalid_constant(value):
    raise ValueError("invalid JSON constant")


def same_json(actual, expected):
    # Python considers True == 1, so check types at every level.
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            same_json(actual[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            same_json(a, b) for a, b in zip(actual, expected))
    return actual == expected


def grade(task, response):
    if not response.get("ok"):
        return "request_error"
    if response.get("truncated"):
        return "truncated"
    if task["category"] == "tool":
        calls = response.get("tool_calls") or []
        if not calls:
            return "missing_tool_call"
        if len(calls) != 1:
            return "incorrect_tool_count"
        if response.get("finish_reason") != "tool_calls":
            return "non_natural_stop"
        try:
            call = calls[0]
            if call["type"] != "function":
                return "format_error"
            function = call["function"]
            if function["name"] != task["expected"]["name"]:
                return "incorrect_tool"
            arguments = json.loads(function["arguments"], object_pairs_hook=unique_object,
                                   parse_constant=invalid_constant)
            return "pass" if same_json(arguments, task["expected"]["arguments"]) else "incorrect_arguments"
        except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
            return "format_error"
    if not response.get("natural_stop"):
        return "non_natural_stop"
    text = response.get("visible_text", "").strip()
    if task["category"] == "sql":
        return grade_sql(task, text)
    if task["category"] == "python":
        return grade_python(task, text)
    expected = task["expected"]
    if task["category"] == "math":
        if not re.fullmatch(r"-?(0|[1-9][0-9]*)", text, flags=re.ASCII):
            return "format_error"
        # Compare strings, avoiding Python's integer conversion length limit.
        return "pass" if text == str(expected) else "incorrect"
    if task["category"] == "json":
        try:
            value = json.loads(text, object_pairs_hook=unique_object,
                               parse_constant=invalid_constant)
        except (ValueError, RecursionError):
            return "format_error"
        try:
            return "pass" if same_json(value, expected) else "incorrect"
        except RecursionError:
            return "format_error"
    if task["category"] in ("instruction", "infra", "context"):
        return "pass" if text == expected else "incorrect"
    raise ValueError("Unknown task category")


def infra_selection(task, text):
    """Extract only an explicit leading choice; do not grade its explanation."""
    # Require the answer header to be a whole first paragraph. Never search
    # the explanation for letters or match against the expected answer.
    first = re.split(r"\r?\n[ \t]*\r?\n", text, maxsplit=1)[0].strip()
    if "\n" in first or "\r" in first:
        return None
    if first.startswith("**") and first.endswith("**"):
        first = first[2:-2].strip()
    else:
        first = re.sub(r"^\*\*([ABC]\.)\*\*[ \t]+", r"\1 ", first)
    if re.fullmatch(r"[ABC]", first):
        return first
    match = re.fullmatch(r"([ABC])\.[ \t]+(.+)", first)
    if match and task.get("options", {}).get(match[1]) == match[2]:
        return match[1]
    return None


def normalized_grade(task, response, strict_outcome=None):
    """Apply versioned, narrow format recovery without fixing wrong answers."""
    strict = grade(task, response) if strict_outcome is None else strict_outcome
    if task["category"] == "infra" and strict == "incorrect":
        selection = infra_selection(task, response.get("visible_text", "").strip())
        if selection is None:
            return strict
        return grade(task, {**response, "visible_text": selection})
    if strict != "format_error":
        return strict
    text = response.get("visible_text", "").strip()
    if task["category"] == "math":
        match = re.fullmatch(r"\*\*(-?(?:0|[1-9][0-9]*))\*\*", text, flags=re.ASCII)
    elif task["category"] == "python":
        match = re.fullmatch(r"\x60{3}(?:python|py)?[ \t]*\r?\n(.+?)\r?\n\x60{3}", text,
                             flags=re.DOTALL | re.IGNORECASE)
        if match is None:
            match = re.fullmatch(r"\x60([^\x60\r\n]+)\x60", text)
    elif task["category"] == "sql":
        match = re.fullmatch(r"\x60{3}(?:sql)?[ \t]*\r?\n(.+?)\r?\n\x60{3}", text,
                             flags=re.DOTALL | re.IGNORECASE)
    elif task["category"] == "json":
        match = re.fullmatch(r"\x60{3}(?:json)?[ \t]*\r?\n(.+?)\r?\n\x60{3}", text,
                             flags=re.DOTALL | re.IGNORECASE)
    else:
        return strict
    if match is None:
        return strict
    return grade(task, {**response, "visible_text": match.group(1)})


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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--suite", choices=["core-v1", "core-v2", "core-v3", "core-v4"], default="core-v1")
    parser.add_argument("--category", choices=["math", "json", "instruction", "tool", "sql", "python", "infra", "context"], nargs="+")
    parser.add_argument("--capture-failures", action="store_true", help="Opt in to local bounded failure output in JSON; review before sharing")
    parser.add_argument("--limit", type=int, help="Maximum tasks per endpoint (smoke runs)")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--output", default="results/evaluation.json")
    parser.add_argument("--html", help="Optional offline evaluation report")
    parser.add_argument("--database", help="Optionally archive final report metadata in local SQLite history")
    args = parser.parse_args(argv)
    if not 1 <= args.max_tokens <= 32768 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("Invalid token budget or timeout")
    if args.limit is not None and args.limit < 1:
        parser.error("Limit must be positive")
    output = Path(args.output)
    if output.resolve() == Path(args.config).resolve() or (args.html and
            Path(args.html).resolve() in (output.resolve(), Path(args.config).resolve())):
        parser.error("Config and output paths must be distinct")
    if args.database and Path(args.database).resolve() in {output.resolve(), Path(args.config).resolve(),
            *([Path(args.html).resolve()] if args.html else [])}:
        parser.error("Database path must be distinct from config and reports")
    try:
        endpoints = load_config(args.config)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        parser.error(f"Invalid configuration: {exc}")
    source = {"core-v1": TASKS, "core-v2": EXPANDED_TASKS,
              "core-v3": EXPANDED_TASKS + SQL_TASKS,
              "core-v4": EXPANDED_TASKS + SQL_TASKS + EXTRA_TASKS}[args.suite]
    tasks = [t for t in source if not args.category or t["category"] in args.category]
    if not tasks:
        parser.error("No tasks selected; use core-v2 for tools, core-v3 for SQL, core-v4 for Python/infra/context")
    if args.limit:
        tasks = tasks[:args.limit]
    report = {"schema_version": 2, "normalization": ("markdown-wrapper-v4" if any(t["category"] in ("python", "infra") for t in tasks) else
                  "markdown-wrapper-v2" if any(t["category"] == "sql" for t in tasks) else "markdown-wrapper-v1"), "kind": "model_evaluation", "suite": args.suite, "capture_failures": args.capture_failures,
              "created_at": datetime.now(timezone.utc).isoformat(), "temperature": 0,
              "task_ids": [t["id"] for t in tasks], "results": []}
    output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        tmp = output.with_suffix(output.suffix + ".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        tmp.replace(output)

    for ep in endpoints:
        budget = ep.get("max_tokens", args.max_tokens)
        partial = {"endpoint": ep["name"], "model": ep["model"], "max_tokens": budget,
                   "enable_thinking": ep.get("enable_thinking"), "complete": False, "tasks": []}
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
