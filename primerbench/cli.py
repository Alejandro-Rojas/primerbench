"""Benchmark OpenAI-compatible streaming chat endpoints using Python stdlib."""
import argparse
import concurrent.futures as cf
import json
import math
import os
import statistics
import sys
import time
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


def benchmark_request(endpoint, prompt, max_tokens, timeout):
    payload = {'model': endpoint['model'], 'messages': [{'role': 'user', 'content': prompt}],
               'stream': True, 'max_tokens': max_tokens, 'temperature': 0}
    if endpoint.get('include_usage', True):
        payload['stream_options'] = {'include_usage': True}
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
                for choice in chunk.get('choices', []):
                    delta = choice.get('delta') or {}
                    if delta.get('content') and first is None:
                        first = time.perf_counter()
                    if choice.get('finish_reason') is not None:
                        finish = choice['finish_reason']
        if not error and not (done or finish is not None):
            error = 'incomplete_stream'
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
    return {'ok': error is None, 'error': error, 'latency_s': duration,
            'ttft_s': first - start if first is not None else None,
            'completion_tokens': tokens, 'prompt_tokens': prompt_tokens,
            'finish_reason': finish,
            'output_tokens_per_request_second': tokens / duration if error is None and tokens is not None and duration > 0 else None}


def percentile(values, p):
    values = sorted(v for v in values if v is not None)
    return values[max(0, math.ceil(p * len(values)) - 1)] if values else None


def summary(samples, elapsed):
    ok = [s for s in samples if s['ok']]
    def stats(name):
        values = [s[name] for s in ok if s[name] is not None]
        return {'n': len(values), 'median': statistics.median(values) if values else None,
                'p95': percentile(values, .95)}
    known = [s['completion_tokens'] for s in ok if s['completion_tokens'] is not None]
    return {'attempts': len(samples), 'successes': len(ok), 'failures': len(samples)-len(ok),
            'success_rate': len(ok)/len(samples) if samples else None,
            'wall_time_s': elapsed, 'requests_per_second': len(ok)/elapsed if elapsed > 0 else None,
            'latency_s': stats('latency_s'), 'ttft_s': stats('ttft_s'),
            'output_tokens_per_request_second': stats('output_tokens_per_request_second'),
            'aggregate_output_tokens_per_second': sum(known)/elapsed if ok and len(known)==len(ok) and elapsed > 0 else None}


def run_case(endpoint, prompt, requests, concurrency, max_tokens, timeout, warmup):
    for _ in range(warmup):
        benchmark_request(endpoint, prompt, max_tokens, timeout)
    start = time.perf_counter()
    with cf.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(benchmark_request, endpoint, prompt, max_tokens, timeout) for _ in range(requests)]
        samples = [f.result() for f in futures]
    elapsed = time.perf_counter() - start
    return {'endpoint': endpoint['name'], 'model': endpoint['model'], 'concurrency': concurrency,
            'summary': summary(samples, elapsed), 'samples': samples}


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
        if ep.get('api_key_env') and not os.environ.get(ep['api_key_env']):
            raise ValueError(f"API key environment variable missing for {ep['name']}")
    return endpoints


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--requests', type=int, default=10)
    parser.add_argument('--concurrency', type=int, nargs='+', default=[1, 2, 4])
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--max-tokens', type=int, default=128)
    parser.add_argument('--timeout', type=float, default=120)
    parser.add_argument('--prompt', default='Explain the difference between a process and a thread in 100 words.')
    parser.add_argument('--output', default='results/report.json')
    args = parser.parse_args(argv)
    if not 1 <= args.requests <= 10000 or not all(1 <= c <= min(args.requests, 128) for c in args.concurrency) or not 0 <= args.warmup <= 100 or not 1 <= args.max_tokens <= 32768 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('Invalid requests, concurrency, warmup, max-tokens or timeout')
    try:
        endpoints = load_config(args.config)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        parser.error(f'Invalid configuration: {exc}')
    from hashlib import sha256
    report = {'schema_version': 1, 'created_at': datetime.now(timezone.utc).isoformat(),
              'settings': {'requests': args.requests, 'warmup': args.warmup, 'max_tokens': args.max_tokens,
                           'timeout_s': args.timeout, 'temperature': 0,
                           'prompt_sha256': sha256(args.prompt.encode()).hexdigest()}, 'cases': []}
    for ep in endpoints:
        for concurrency in args.concurrency:
            case = run_case(ep, args.prompt, args.requests, concurrency, args.max_tokens, args.timeout, args.warmup)
            report['cases'].append(case)
            s = case['summary']
            print(f"{ep['name']} c={concurrency}: {s['successes']}/{s['attempts']} succeeded; TTFT median={s['ttft_s']['median']} s; req/s={s['requests_per_second']:.3f}", flush=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(f'Report: {output}')
    return int(any(c['summary']['failures'] for c in report['cases']))
