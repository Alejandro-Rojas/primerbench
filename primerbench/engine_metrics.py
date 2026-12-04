"""Optional HTTP-only NInfer and SGLang metrics snapshots. No SSH or exporter required."""
import math
import os
import re
from hashlib import sha256
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener
from .cli import NoRedirect

GAUGES = ("engine_ready", "server_start_time_seconds", "max_concurrency",
          "max_context_tokens", "spec_decode_draft_window", "requests_running",
          "requests_waiting")
COUNTERS = ("prompt_tokens_total", "prompt_tokens_cached_total",
            "generation_tokens_total", "decode_tokens_total",
            "spec_decode_rounds_total", "spec_decode_draft_tokens_total",
            "spec_decode_accepted_tokens_total", "spec_decode_fallback_steps_total")
NAMES = {"ninfer_" + k: k for k in GAUGES + COUNTERS}


def parse(text):
    """Read only known, unlabeled scalar NInfer series. No raw labels retained."""
    values = {}
    duplicates = set()
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 2 or parts[0] not in NAMES:
            continue
        name = NAMES[parts[0]]
        if name in values:
            duplicates.add(name)
            continue
        try:
            val = float(parts[1])
            if math.isfinite(val) and val >= 0:
                values[name] = val
        except ValueError:
            continue
    for name in duplicates:
        values.pop(name, None)
    return values



# Keep SGLang's scheduler gauges distinct from NInfer counter-derived ratios.
SGLANG_COUNTERS = ("prompt_tokens_total", "generation_tokens_total",
                   "cached_tokens_total")
SGLANG_GAUGES = ("num_running_reqs", "num_queue_reqs", "token_usage",
                 "num_used_tokens", "cache_hit_rate", "gen_throughput")
SGLANG_NAMES = set(SGLANG_COUNTERS + SGLANG_GAUGES)
# Full metric name, optional Prometheus label block, numeric value, optional timestamp.
# Quoted labels can contain spaces, escaped quotes, and closing braces.
SGLANG_LINE = re.compile(
    r'^sglang:([a-zA-Z_][a-zA-Z_0-9]*)(\{(?:[^"}]|"(?:\\.|[^"\\])*")*\})?'
    r'\s+(\S+)(?:\s+[0-9]+)?\s*
    from urllib.parse import urlsplit
    u = urlsplit(endpoint["base_url"])
    url = f"{u.scheme}://{u.netloc}/metrics"
    headers = {"Accept": "text/plain"}
    if endpoint.get("api_key_env"):
        key = os.environ.get(endpoint["api_key_env"])
        if not key:
            return {"error": "missing_api_key", "values": {}}
        headers["Authorization"] = "Bearer " + key
    at = datetime.now(timezone.utc).isoformat()
    try:
        with build_opener(NoRedirect()).open(Request(url, headers=headers), timeout=timeout) as response:
            raw = response.read(2_000_001)
        if len(raw) > 2_000_000:
            return {"at": at, "error": "metrics_too_large", "values": {}}
        body = raw.decode("utf-8")
        values = parse(body)
        if values:
            return {"at": at, "backend": "ninfer", "error": None, "values": values}
        values, series, ambiguous = parse_sglang(body)
        if series or ambiguous:
            return {"at": at, "backend": "sglang", "values": values,
                    "series": series, "ambiguous": ambiguous,
                    "error": None if values else "no_unambiguous_metrics"}
        return {"at": at, "error": "no_supported_metrics", "values": {}}
    except HTTPError as exc:
        code = exc.code
        exc.close()
        error = f"metrics_http_{code}"
    except (URLError, OSError, TimeoutError, ValueError):
        error = "metrics_unavailable"
    return {"at": at, "error": error, "values": {}}


def compare(before, after):
    a, b = before["values"], after["values"]
    result = {"before": before, "after": after, "deltas": {},
              "cache_ratio": None, "draft_acceptance_ratio": None, "status": "unavailable"}
    if before.get("error") or after.get("error"):
        return result
    if before.get("backend") == "sglang" or after.get("backend") == "sglang":
        return compare_sglang(before, after, result)
    if ("server_start_time_seconds" not in a or "server_start_time_seconds" not in b):
        result["status"] = "server_epoch_unknown"
        return result
    if a["server_start_time_seconds"] != b["server_start_time_seconds"]:
        result["status"] = "server_restarted"
        return result
    if any(b[k] < a[k] for k in COUNTERS if k in a and k in b):
        result["status"] = "counter_reset"
        return result
    d = {k: b[k] - a[k] for k in COUNTERS if k in a and k in b}
    result["deltas"] = d
    result["status"] = "ok" if d else "no_counter_pairs"
    for label, numerator, denominator in (
        ("cache_ratio", "prompt_tokens_cached_total", "prompt_tokens_total"),
        ("draft_acceptance_ratio", "spec_decode_accepted_tokens_total", "spec_decode_draft_tokens_total")
    ):
        n, den = d.get(numerator), d.get(denominator)
        if n is not None and den is not None and den > 0 and 0 <= n <= den:
            result[label] = n / den
    return result
)


def parse_sglang(text):
    """Conservative single-series adapter; never silently sum ranks or label groups."""
    values, series, ambiguous = {}, {}, set()
    for line in text.splitlines():
        match = SGLANG_LINE.fullmatch(line)
        if not match:
            continue
        name, labels, raw = match.groups()
        if name not in SGLANG_NAMES:
            continue
        if name in series:
            ambiguous.add(name)
            continue
        series[name] = sha256((labels or "").encode()).hexdigest()
        try:
            value = float(raw)
        except ValueError:
            continue
        if math.isfinite(value) and value >= 0 and (
                name not in ("cache_hit_rate", "token_usage") or value <= 1):
            values[name] = value
    for name in ambiguous:
        values.pop(name, None)
        series.pop(name, None)
    return values, series, sorted(ambiguous)


def compare_sglang(before, after, result):
    """Compare matching series; multiprocess exports may lack a reliable epoch."""
    a, b = before["values"], after["values"]
    if before.get("backend") != "sglang" or after.get("backend") != "sglang":
        result["status"] = "backend_changed"
        return result
    sa, sb = before.get("series", {}), after.get("series", {})
    common = [k for k in SGLANG_COUNTERS if k in a and k in b
              and k in sa and k in sb and sa[k] == sb[k]]
    if any(b[k] < a[k] for k in common):
        result["status"] = "counter_reset"
        return result
    result["deltas"] = {k: b[k] - a[k] for k in common}
    # No server lifecycle identity is assumed from Python process metrics.
    result["status"] = "monotonic_epoch_unverified" if common else "no_counter_pairs"
    return result


def snapshot(endpoint, timeout=5):
    from urllib.parse import urlsplit
    u = urlsplit(endpoint["base_url"])
    url = f"{u.scheme}://{u.netloc}/metrics"
    headers = {"Accept": "text/plain"}
    if endpoint.get("api_key_env"):
        key = os.environ.get(endpoint["api_key_env"])
        if not key:
            return {"error": "missing_api_key", "values": {}}
        headers["Authorization"] = "Bearer " + key
    at = datetime.now(timezone.utc).isoformat()
    try:
        with build_opener(NoRedirect()).open(Request(url, headers=headers), timeout=timeout) as response:
            raw = response.read(2_000_001)
        if len(raw) > 2_000_000:
            return {"at": at, "error": "metrics_too_large", "values": {}}
        values = parse(raw.decode("utf-8"))
        return {"at": at, "error": None if values else "no_supported_metrics", "values": values}
    except HTTPError as exc:
        code = exc.code
        exc.close()
        error = f"metrics_http_{code}"
    except (URLError, OSError, TimeoutError, ValueError):
        error = "metrics_unavailable"
    return {"at": at, "error": error, "values": {}}


def compare(before, after):
    a, b = before["values"], after["values"]
    result = {"before": before, "after": after, "deltas": {},
              "cache_ratio": None, "draft_acceptance_ratio": None, "status": "unavailable"}
    if before.get("error") or after.get("error"):
        return result
    if ("server_start_time_seconds" not in a or "server_start_time_seconds" not in b):
        result["status"] = "server_epoch_unknown"
        return result
    if a["server_start_time_seconds"] != b["server_start_time_seconds"]:
        result["status"] = "server_restarted"
        return result
    if any(b[k] < a[k] for k in COUNTERS if k in a and k in b):
        result["status"] = "counter_reset"
        return result
    d = {k: b[k] - a[k] for k in COUNTERS if k in a and k in b}
    result["deltas"] = d
    result["status"] = "ok" if d else "no_counter_pairs"
    for label, numerator, denominator in (
        ("cache_ratio", "prompt_tokens_cached_total", "prompt_tokens_total"),
        ("draft_acceptance_ratio", "spec_decode_accepted_tokens_total", "spec_decode_draft_tokens_total")
    ):
        n, den = d.get(numerator), d.get(denominator)
        if n is not None and den is not None and den > 0 and 0 <= n <= den:
            result[label] = n / den
    return result
