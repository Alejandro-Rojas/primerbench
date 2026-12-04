"""Deterministic grading and versioned format normalization."""
import json
from decimal import Decimal, InvalidOperation
import re
from .eval_sql import grade_sql
from .eval_advanced import grade_python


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
    if task.get("grading") == "decimal-v1":
        if len(text) > 128 or not re.fullmatch(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?", text, flags=re.ASCII):
            return "format_error"
        try:
            return "pass" if Decimal(text) == Decimal(task["expected"]) else "incorrect"
        except InvalidOperation:
            return "format_error"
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
    if task.get("grading") == "decimal-v1":
        match = re.fullmatch(r"\*\*(-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?)\*\*", text, flags=re.ASCII)
    elif task["category"] == "math":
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


