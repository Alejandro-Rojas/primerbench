"""Benchmark OpenAI-compatible streaming chat endpoints using Python stdlib."""
import argparse
import concurrent.futures as cf
import json
import math
import sys
import time
import threading
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

# Compatibility exports for existing callers and tests.
from .client import NoRedirect as NoRedirect, sse_events as sse_events, benchmark_request, preflight
from .config import load_config
from .metrics import percentile as percentile, summary


def run_case(endpoint, prompt, requests, concurrency, max_tokens, timeout, warmup, engine_metrics=False, *, progress=None):
    stop_reason = None
    def notify(message):
        if progress is not None:
            progress(message)
    label = f"{endpoint['name']} c={concurrency}"
    for i in range(warmup):
        notify(f"{label}: warmup {i+1}/{warmup}")
        sample = benchmark_request(endpoint, prompt, max_tokens, timeout)
        if not sample['ok']:
            stop_reason = 'warmup_' + sample['error']
            break
    before = None
    if engine_metrics and not stop_reason:
        from .engine_metrics import snapshot, compare
        notify(f"{label}: collecting before metrics")
        before = snapshot(endpoint)
    start = time.perf_counter()
    samples = []
    fatal = {'http_503', 'http_429', 'http_500', 'stream_error', 'transport_error',
             'incomplete_stream', 'invalid_stream', 'no_visible_output'}
    if not stop_reason:
        with cf.ThreadPoolExecutor(max_workers=concurrency) as pool:
            # Bounded batches: at most one batch already in flight after a failure.
            for offset in range(0, requests, concurrency):
                size = min(concurrency, requests-offset)
                notify(f"{label}: starting requests {offset+1}–{offset+size}/{requests}")
                futures = [pool.submit(benchmark_request, endpoint, prompt, max_tokens, timeout)
                           for _ in range(size)]
                positions = {f: i for i, f in enumerate(futures)}
                batch = [None] * size
                completed = offset
                for future in cf.as_completed(futures):
                    sample = future.result()
                    batch[positions[future]] = sample
                    completed += 1
                    elapsed_now = time.perf_counter() - start
                    eta = elapsed_now * (requests-completed) / completed
                    status = ("truncated" if sample.get("truncated") else "ok") if sample["ok"] else sample.get("error") or "failed"
                    latency = sample.get("latency_s")
                    latency_text = f"{latency:.2f}s" if latency is not None else "—"
                    rate = sample.get("output_tokens_per_request_second")
                    rate_text = f"{rate:.1f} tok/s" if rate is not None else "— tok/s"
                    notify(f"{label}: {completed}/{requests} done | {status} | "
                           f"{latency_text} | {rate_text} | elapsed {elapsed_now:.1f}s | rough ETA {eta:.1f}s")
                samples.extend(batch)
                errors = [x['error'] for x in batch if x['error'] in fatal]
                if errors:
                    stop_reason = errors[0]
                    break
    elapsed = time.perf_counter() - start
    case = {'endpoint': endpoint['name'], 'model': endpoint['model'], 'concurrency': concurrency,
            'planned_requests': requests, 'skipped_requests': requests-len(samples),
            'max_tokens': max_tokens, 'enable_thinking': endpoint.get('enable_thinking'),
            'stop_reason': stop_reason, 'summary': summary(samples, elapsed), 'samples': samples}
    if before is not None:
        notify(f"{label}: collecting after metrics")
        case['engine_metrics'] = compare(before, snapshot(endpoint))
    return case


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--requests', type=int, default=10)
    parser.add_argument('--concurrency', type=int, nargs='+', default=[1])
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--max-tokens', type=int, default=128)
    parser.add_argument('--timeout', type=float, default=120)
    parser.add_argument('--prompt', default='Explain the difference between a process and a thread in 100 words.')
    parser.add_argument('--output', default='results/report.json')
    parser.add_argument('--html', help='Optional local HTML summary')
    parser.add_argument('--engine-metrics', action='store_true', help='Capture optional native engine metrics per measured case')
    parser.add_argument('--parallel-endpoints', type=int, default=1, help='Maximum simultaneous independent endpoints (default 1)')
    parser.add_argument('--quiet-progress', action='store_true', help='Suppress live progress messages (keep case summaries)')
    parser.add_argument("--database", help="Optionally archive final report metadata in local SQLite history")
    args = parser.parse_args(argv)
    if not 1 <= args.requests <= 10000 or not all(1 <= c <= min(args.requests, 128) for c in args.concurrency) or not 0 <= args.warmup <= 100 or not 1 <= args.max_tokens <= 32768 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('Invalid requests, concurrency, warmup, max-tokens or timeout')
    try:
        endpoints = load_config(args.config)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        parser.error(f'Invalid configuration: {exc}')
    if not 1 <= args.parallel_endpoints <= 8:
        parser.error("--parallel-endpoints must be between 1 and 8")
    if args.parallel_endpoints > 1:
        origins = [(urlsplit(e["base_url"]).scheme.lower(), urlsplit(e["base_url"]).hostname,
                    urlsplit(e["base_url"]).port or (443 if urlsplit(e["base_url"]).scheme == "https" else 80))
                   for e in endpoints]
        if len(set(origins)) != len(origins):
            parser.error("Parallel mode requires distinct server origins; use sequential mode for model settings comparisons")
    from hashlib import sha256
    report = {'schema_version': 2, 'created_at': datetime.now(timezone.utc).isoformat(),
              'settings': {'requests': args.requests, 'warmup': args.warmup, 'max_tokens': args.max_tokens,
                           'timeout_s': args.timeout, 'temperature': 0,
                           'parallel_endpoints': args.parallel_endpoints,
                           'prompt_sha256': sha256(args.prompt.encode()).hexdigest()}, 'cases': []}
    report['preflight'] = []
    report['skipped_cases'] = []
    output = Path(args.output)
    if output.resolve() == Path(args.config).resolve() or (args.html and
            Path(args.html).resolve() in (output.resolve(), Path(args.config).resolve())):
        parser.error("Config and output paths must be distinct")
    if args.database and Path(args.database).resolve() in {output.resolve(), Path(args.config).resolve(),
            *([Path(args.html).resolve()] if args.html else [])}:
        parser.error("Database path must be distinct from config and reports")
    output.parent.mkdir(parents=True, exist_ok=True)
    def save():
        tmp = output.with_suffix(output.suffix + '.tmp')
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        tmp.replace(output)
    lock = threading.Lock()
    def progress(message):
        if not args.quiet_progress:
            with lock:
                print(message, file=sys.stderr, flush=True)
    def record(section, item):
        with lock:
            report[section].append(item)
            save()
    def run_endpoint(index, ep):
        progress(f"Endpoint {index}/{len(endpoints)}: {ep['name']} — health/model preflight")
        cap = ep.get('max_concurrency', 1)
        budget = ep.get('max_tokens', args.max_tokens)
        reason = preflight(ep, args.timeout)
        if reason is None:
            progress(f"{ep['name']}: smoke request")
            smoke = benchmark_request(ep, args.prompt, budget, args.timeout)
            reason = smoke['error']
        record('preflight', {'endpoint': ep['name'], 'model': ep['model'],
                             'error': reason, 'max_concurrency': cap, 'max_tokens': budget})
        for concurrency in sorted(set(args.concurrency)):
            if reason or concurrency > cap:
                why = reason or 'concurrency_cap'
                record('skipped_cases', {'endpoint': ep['name'], 'concurrency': concurrency,
                                         'reason': why, 'planned_requests': args.requests})
                with lock:
                    print(f"{ep['name']} c={concurrency}: skipped ({why})", flush=True)
                continue
            case = run_case(ep, args.prompt, args.requests, concurrency, budget, args.timeout, args.warmup, args.engine_metrics,
                            progress=None if args.quiet_progress else progress)
            record('cases', case)
            s = case['summary']
            with lock:
                print(f"{ep['name']} c={concurrency}: {s['successes']}/{s['attempts']} visible; "
                  f"natural={s['natural_stops']}, truncated={s['truncated']}; "
                  f"TTFT={s['ttft_s']['median']} s; req/s={s['requests_per_second']:.3f}; "
                  f"errors={s['error_counts']}; skipped={case['skipped_requests']}", flush=True)
            if case['stop_reason']:
                reason = 'circuit_open_' + case['stop_reason']
    if args.parallel_endpoints == 1:
        for index, ep in enumerate(endpoints, 1):
            run_endpoint(index, ep)
    else:
        progress("Parallel endpoints enabled; shared hardware or network can affect measurements")
        with cf.ThreadPoolExecutor(max_workers=min(args.parallel_endpoints, len(endpoints))) as pool:
            futures = [pool.submit(run_endpoint, index, ep) for index, ep in enumerate(endpoints, 1)]
            for future in cf.as_completed(futures):
                future.result()
    order = {ep['name']: i for i, ep in enumerate(endpoints)}
    for section in ('preflight', 'cases', 'skipped_cases'):
        report[section].sort(key=lambda r: (order[r['endpoint']], r.get('concurrency', 0)))
    save()
    if args.html:
        from .report import write_html
        write_html([report], args.html)
        print(f"HTML: {args.html}")
    print(f'Report: {output}')
    if args.database:
        from .history import save_report
        print("History run:", save_report(args.database, report))

    return int(bool(report['skipped_cases']) or any(c['summary']['failures'] or c['stop_reason'] or
               c['summary']['natural_stops'] != c['summary']['attempts'] for c in report['cases']))
