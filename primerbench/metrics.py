"""Pure benchmark statistics; preserve historical metric definitions."""
from collections import Counter
import math
import statistics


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


