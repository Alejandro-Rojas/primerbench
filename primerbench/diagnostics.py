"""Additive evaluation diagnostics; never alter strict or normalized grades."""
from collections import Counter


def failure_kind(row, max_tokens=None):
    """Classify observed failure metadata, including historical evaluation rows."""
    outcome = row.get("outcome")
    if outcome in ("pass", "pending", None):
        return None
    if outcome == "skipped":
        return "skipped"
    if row.get("normalized_outcome") == "pass":
        return "formatting_recovered"
    error = row.get("error")
    if row.get("finish_reason") == "length":
        total = row.get("completion_tokens")
        reasoning = row.get("reasoning_tokens")
        if (error == "no_visible_output" and row.get("ttft_s") is None
                and type(total) is int and total > 0
                and type(reasoning) is int and reasoning == total
                and type(max_tokens) is int and total >= max_tokens):
            return "reasoning_budget_exhausted"
        if error == "no_visible_output":
            return "token_limit_no_visible_answer"
        if outcome == "truncated" or (outcome == "request_error" and not error):
            return "token_limit_truncation"
    if outcome == "request_error":
        if error == "no_visible_output":
            return "no_visible_answer"
        if error == "content_filtered":
            return "content_filtered"
        if error == "transport_error" or (isinstance(error, str) and error.startswith("http_")):
            return "transport_or_http_error"
        if error in ("stream_error", "invalid_stream", "incomplete_stream", "invalid_response", "response_error"):
            return "protocol_error"
        return "other_request_error"
    if outcome == "format_error":
        return "format_error"
    if outcome == "incorrect":
        return "incorrect_answer"
    return outcome


def failure_counts(rows, max_tokens=None):
    return dict(Counter(kind for row in rows
                        if (kind := failure_kind(row, max_tokens)) is not None))
