"""Benchmark OpenAI-compatible streaming chat endpoints using Python stdlib."""
import argparse
from collections import Counter
import concurrent.futures as cf
import json
import math
import os
import statistics
import sys
import time
import threading
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, build_opener, HTTPRedirectHandler


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # Never forward bearer credentials to a redirected endpoint.


def sse_events(response):
    """Yield SSE data payloads, combining multiple data lines per event."""
    data = []
    for raw in response:
        line = raw.decode('utf-8').rstrip('\r\n')
        if not line:
            if data:
                yield '\n'.join(data)
                data = []
        elif line.startswith('data:'):
            value = line[5:]
            data.append(value[1:] if value.startswith(' ') else value)
    if data:
        yield '\n'.join(data)


def benchmark_request(endpoint, prompt, max_tokens, timeout, *, capture_text=False):
    payload = {'model': endpoint['model'], 'messages': [{'role': 'user', 'content': prompt}],
               'stream': True, 'max_tokens': max_tokens, 'temperature': 0}
    if endpoint.get('include_usage', True):
        payload['stream_options'] = {'include_usage': True}
    if 'enable_thinking' in endpoint:
        payload['chat_template_kwargs'] = {'enable_thinking': endpoint['enable_thinking']}
    headers = {'Content-Type': 'application/json', 'Accept': 'text/event-stream'}
    if endpoint.get('api_key_env'):
        key = os.environ.get(endpoint['api_key_env'])
        if not key:
            raise ValueError('Missing configured API key environment variable')
        headers['Authorization'] = 'Bearer ' + key
    req = Request(endpoint['base_url'].rstrip('/') + '/chat/completions',
                  data=json.dumps(payload).encode(), headers=headers, method='POST')
    start = time.perf_counter()
    first = None
    visible_parts = []
    visible_chars = 0
    first_reasoning = None
    reasoning_tokens = None
    stream_completed = False
    tokens = None
    prompt_tokens = None
    finish = None
    done = False
    error = None
    try:
        with build_opener(NoRedirect()).open(req, timeout=timeout) as response:
            for data in sse_events(response):
                if data == '[DONE]':
                    done = True
                    break
                chunk = json.loads(data)
                if not isinstance(chunk, dict) or 'error' in chunk:
                    error = 'stream_error'
                    break
                usage = chunk.get('usage') or {}
                if isinstance(usage.get('completion_tokens'), int):
                    tokens = usage['completion_tokens']
                if isinstance(usage.get('prompt_tokens'), int):
                    prompt_tokens = usage['prompt_tokens']
                details = usage.get('completion_tokens_details') or {}
                count = details.get('reasoning_tokens', usage.get('reasoning_tokens'))
                if type(count) is int and count >= 0:
                    reasoning_tokens = count
                for choice in chunk.get('choices', []):
                    delta = choice.get('delta') or {}
                    if (delta.get('reasoning_content') or delta.get('reasoning')) and first_reasoning is None:
                        first_reasoning = time.perf_counter()
                    content = delta.get('content')
                    if content:
                        if not isinstance(content, str):
                            raise ValueError('Invalid visible content')
                        if first is None:
                            first = time.perf_counter()
                        if capture_text:
                            visible_chars += len(content)
                            if visible_chars > 1_000_000:
                                raise ValueError('Evaluation output too large')
                            visible_parts.append(content)
                    if choice.get('finish_reason') is not None:
                        finish = choice['finish_reason']
        if not error and not (done or finish is not None):
            error = 'incomplete_stream'
        stream_completed = error is None
        if not error and finish == 'content_filter':
            error = 'content_filtered'
        if not error and first is None:
            error = 'no_visible_output'
    except HTTPError as exc:
        error = f'http_{exc.code}'
        exc.close()
    except (URLError, OSError, TimeoutError):
        error = 'transport_error'
    except (ValueError, TypeError, AttributeError, KeyError):
        error = 'invalid_stream'
    end = time.perf_counter()
    duration = end - start
    if reasoning_tokens is not None and (tokens is None or reasoning_tokens > tokens):
        reasoning_tokens = None
    generated = [t for t in (first, first_reasoning) if t is not None]
    result = {'ok': error is None, 'error': error, 'latency_s': duration,
            'stream_completed': stream_completed,
            'natural_stop': error is None and finish == 'stop',
            'truncated': stream_completed and finish == 'length',
            'first_reasoning_s': first_reasoning - start if first_reasoning is not None else None,
            'first_generated_s': min(generated) - start if generated else None,
            'reasoning_tokens': reasoning_tokens,
            'non_reasoning_tokens': tokens - reasoning_tokens if reasoning_tokens is not None else None,
            'ttft_s': first - start if first is not None else None,
            'completion_tokens': tokens, 'prompt_tokens': prompt_tokens,
            'finish_reason': finish,
            'output_tokens_per_request_second': tokens / duration if error is None and tokens is not None and duration > 0 else None}
    if capture_text:
        result['visible_text'] = ''.join(visible_parts)
    return result


def percentile(values, p):
    values = sorted(v for v in values if v is not None)
    return values[max(0, math.ceil(p * len(values)) - 1)] if values else None


def summary(samples, elapsed):
    ok = [s for s in samples if s['ok']]
    def stats(name, population=ok):
        values = [s[name] for s in population if s.get(name) is not None]
        return {'n': len(values), 'median': statistics.median(values) if values else None,
                'p95': percentile(values, .95)}
    known = [s['completion_tokens'] for s in ok if s['completion_tokens'] is not None]
    streamed = [s for s in samples if s.get('stream_completed')]
    natural = sum(bool(s.get('natural_stop')) for s in samples)
    return {'attempts': len(samples), 'successes': len(ok), 'failures': len(samples)-len(ok),
            'stream_completions': len(streamed), 'natural_stops': natural,
            'natural_stop_rate': natural/len(samples) if samples else None,
            'truncated': sum(bool(s.get('truncated')) for s in samples),
            'error_counts': dict(Counter(s['error'] for s in samples if s.get('error'))),
            'finish_reason_counts': dict(Counter(s['finish_reason'] or 'unknown' for s in samples)),
            'first_reasoning_s': stats('first_reasoning_s', streamed),
            'first_generated_s': stats('first_generated_s', streamed),
            'reasoning_tokens': stats('reasoning_tokens', streamed),
            'non_reasoning_tokens': stats('non_reasoning_tokens', streamed),
            'success_rate': len(ok)/len(samples) if samples else None,
            'wall_time_s': elapsed, 'requests_per_second': len(ok)/elapsed if elapsed > 0 else None,
            'latency_s': stats('latency_s'), 'ttft_s': stats('ttft_s'),
            'output_tokens_per_request_second': stats('output_tokens_per_request_second'),
            'aggregate_output_tokens_per_second': sum(known)/elapsed if ok and len(known)==len(ok) and elapsed > 0 else None}


def preflight(endpoint, timeout):
    """Check advertised model and optional root health; do not save raw responses."""
    headers = {}
    if endpoint.get('api_key_env'):
        headers['Authorization'] = 'Bearer ' + os.environ[endpoint['api_key_env']]
    base = endpoint['base_url'].rstrip('/')
    url = urlsplit(base)
    root = f'{url.scheme}://{url.netloc}'
    opener = build_opener(NoRedirect())
    def get(target):
        return opener.open(Request(target, headers=headers), timeout=min(timeout, 10))
    try:
        try:
            with get(root + '/health') as response:
                if response.status != 200:
                    return 'health_unavailable'
        except HTTPError as exc:
            code = exc.code
            exc.close()
            if code not in (404, 405, 501):
                return f'health_http_{code}'
        with get(base + '/models') as response:
            models = [m['id'] for m in json.load(response)['data']]
        if endpoint['model'] == 'auto':
            if len(models) != 1 or not isinstance(models[0], str):
                return 'model_selection_required'
            endpoint['model'] = models[0]
        elif endpoint['model'] not in models:
            return 'model_mismatch'
    except HTTPError as exc:
        code = exc.code
        exc.close()
        return f'discovery_http_{code}'
    except (URLError, OSError, TimeoutError):
        return 'preflight_transport_error'
    except (ValueError, TypeError, KeyError, AttributeError):
        return 'invalid_model_discovery'
    return None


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


def load_config(path):
    config = json.loads(Path(path).read_text())
    endpoints = config['endpoints']
    if not isinstance(endpoints, list) or not endpoints:
        raise ValueError('At least one endpoint is required')
    names = set()
    for ep in endpoints:
        for key in ('name', 'model', 'base_url'):
            if not isinstance(ep.get(key), str) or not ep[key].strip():
                raise ValueError(f'Endpoint {key} is required')
        url = urlsplit(ep['base_url'])
        if url.scheme not in ('http', 'https') or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ValueError('Use HTTP(S) base URLs without embedded credentials, query or fragment')
        if ep['name'] in names:
            raise ValueError('Endpoint names must be unique')
        names.add(ep['name'])
        for key, low, high in (('max_concurrency', 1, 128), ('max_tokens', 1, 32768)):
            if key in ep and (type(ep[key]) is not int or not low <= ep[key] <= high):
                raise ValueError(f'Invalid endpoint {key}')
        if 'enable_thinking' in ep and type(ep['enable_thinking']) is not bool:
            raise ValueError('enable_thinking must be boolean')
        if ep.get('api_key_env') and not os.environ.get(ep['api_key_env']):
            raise ValueError(f"API key environment variable missing for {ep['name']}")
    return endpoints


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
