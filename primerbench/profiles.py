"""Read-only model inventory and opt-in benchmark profiles."""
import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

from .client import discover_models
from .config import load_config
from .contracts import atomic_json, validate_paths

# (measured performance requests, warmups, evaluation tasks per category)
PROFILES = {"smoke": (2, 0, 1), "quick": (5, 1, 5),
            "standard": (20, 2, None)}


def inspect_endpoint(endpoint, timeout):
    models, error = discover_models(endpoint, timeout)
    configured = endpoint["model"]
    selected = None
    if error is None:
        if configured == "auto":
            if len(models) == 1:
                selected = models[0]
            else:
                error = "model_selection_required"
        elif configured in models:
            selected = configured
        else:
            error = "model_mismatch"
    return {"endpoint": endpoint["name"], "configured_model": configured,
            "available_models": models, "selected_model": selected, "error": error}


def _load(parser, args):
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("Timeout must be positive and finite")
    try:
        return load_config(args.config)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        parser.error("Invalid configuration; check endpoint fields and API key environment")


def discovery_main(argv=None):
    parser = argparse.ArgumentParser(description="List models on configured endpoints (no inference)")
    parser.add_argument("--config", required=True)
    parser.add_argument("--timeout", type=float, default=10)
    args = parser.parse_args(argv)
    endpoints = _load(parser, args)
    rows = [inspect_endpoint(ep, args.timeout) for ep in endpoints]
    print(json.dumps({"endpoints": rows}, indent=2))
    return int(any(row["error"] for row in rows))


def profile_main(argv=None):
    from .cli import main as benchmark_main
    from .evaluate import main as evaluate_main

    parser = argparse.ArgumentParser(description="Run a bounded performance and core-v4 evaluation profile")
    parser.add_argument("--config", required=True)
    parser.add_argument("--profile", required=True, choices=PROFILES)
    parser.add_argument("--output-dir", default="results",
                        help="Parent directory for a new private run directory")
    parser.add_argument("--database", help="Optional shared experiment history")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--engine-metrics", action="store_true")
    args = parser.parse_args(argv)
    endpoints = _load(parser, args)
    if not 1 <= args.max_tokens <= 32768:
        parser.error("Invalid token budget")
    try:
        validate_paths(args.config, args.database)
    except ValueError as exc:
        parser.error(str(exc))
    rows = [inspect_endpoint(ep, args.timeout) for ep in endpoints]
    if any(row["error"] for row in rows):
        print(json.dumps({"endpoints": rows}, indent=2), file=sys.stderr)
        return 1
    # Pin IDs for both stages. Each runner independently validates its pinned ID.
    pinned = [{**ep, "model": row["selected_model"]} for ep, row in zip(endpoints, rows)]
    requests, warmups, per_category = PROFILES[args.profile]
    parent = Path(args.output_dir)
    parent.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=args.profile + "-", dir=parent))
    print(f"Profile outputs: {run}", flush=True)
    atomic_json(run / "discovery.json", {"endpoints": rows})
    # The temporary private config includes connection details; never archive it.
    with tempfile.TemporaryDirectory(prefix="primerbench-profile-") as tmp:
        config = Path(tmp) / "config.json"
        atomic_json(config, {"endpoints": pinned})
        common = ["--config", str(config), "--timeout", str(args.timeout),
                  "--max-tokens", str(args.max_tokens)]
        if args.database:
            common += ["--database", args.database]
        benchmark_args = common + ["--requests", str(requests), "--warmup", str(warmups),
                                  "--concurrency", "1", "--output", str(run / "benchmark.json"),
                                  "--html", str(run / "benchmark.html")]
        if args.engine_metrics:
            benchmark_args.append("--engine-metrics")
        code = benchmark_main(benchmark_args)
        if code:
            print("Performance stage failed; skipping evaluation.", file=sys.stderr)
            return code
        eval_args = common + ["--suite", "core-v4", "--output", str(run / "evaluation.json"),
                              "--html", str(run / "evaluation.html")]
        if per_category is not None:
            eval_args += ["--per-category", str(per_category)]
        return evaluate_main(eval_args)
