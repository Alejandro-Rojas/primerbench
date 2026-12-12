"""Shared OpenAI-compatible inference transport and endpoint discovery."""
import json
import os
import time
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


def _discovery_get(endpoint, timeout):
    headers = {}
    if endpoint.get('api_key_env'):
        headers['Authorization'] = 'Bearer ' + os.environ[endpoint['api_key_env']]
    opener = build_opener(NoRedirect())

    def get(target):
        return opener.open(Request(target, headers=headers), timeout=min(timeout, 10))
    return get


def discover_models(endpoint, timeout):
    """List advertised IDs using a read-only request; return (IDs, error)."""
    try:
        get = _discovery_get(endpoint, timeout)
        with get(endpoint['base_url'].rstrip('/') + '/models') as response:
            data = json.load(response)['data']
        if not isinstance(data, list):
            raise ValueError('Invalid model list')
        models = [m['id'] for m in data]
        if any(not isinstance(m, str) or not m.strip() for m in models):
            raise ValueError('Invalid model ID')
        return list(dict.fromkeys(models)), None
    except HTTPError as exc:
        code = exc.code
        exc.close()
        return [], f'discovery_http_{code}'
    except (URLError, OSError, TimeoutError):
        return [], 'preflight_transport_error'
    except (ValueError, TypeError, KeyError, AttributeError):
        return [], 'invalid_model_discovery'


def preflight(endpoint, timeout):
    """Check advertised model and optional root health; do not save raw responses."""
    try:
        get = _discovery_get(endpoint, timeout)
        url = urlsplit(endpoint['base_url'])
        root = f'{url.scheme}://{url.netloc}'
        try:
            with get(root + '/health') as response:
                if response.status != 200:
                    return 'health_unavailable'
        except HTTPError as exc:
            code = exc.code
            exc.close()
            if code not in (404, 405, 501):
                return f'health_http_{code}'
    except (URLError, OSError, TimeoutError):
        return 'preflight_transport_error'
    except (ValueError, TypeError, KeyError, AttributeError):
        return 'invalid_model_discovery'
    models, error = discover_models(endpoint, timeout)
    if error:
        return error
    if endpoint['model'] == 'auto':
        if len(models) != 1:
            return 'model_selection_required'
        endpoint['model'] = models[0]
    elif endpoint['model'] not in models:
        return 'model_mismatch'
    return None
