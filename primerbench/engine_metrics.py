"""Optional HTTP-only NInfer metrics snapshots. No SSH or exporter required."""
import math
import os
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
