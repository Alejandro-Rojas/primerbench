"""Native OpenAI-style tool selection evaluation; never execute a tool."""
import json
import os
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener
from .client import NoRedirect


def tool_request(endpoint, task, max_tokens, timeout):
    payload = {"model": endpoint["model"],
               "messages": [{"role": "user", "content": task["prompt"]}],
               "tools": task["tools"], "tool_choice": "auto",
               "stream": False, "temperature": 0, "max_tokens": max_tokens}
    if "enable_thinking" in endpoint:
        payload["chat_template_kwargs"] = {"enable_thinking": endpoint["enable_thinking"]}
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if endpoint.get("api_key_env"):
        headers["Authorization"] = "Bearer " + os.environ[endpoint["api_key_env"]]
    start = time.perf_counter()
    result = {"ok": False, "error": None, "truncated": False, "finish_reason": None,
              "tool_calls": [], "visible_text": "", "ttft_s": None}
    try:
        req = Request(endpoint["base_url"].rstrip("/") + "/chat/completions",
                      data=json.dumps(payload).encode(), headers=headers, method="POST")
        with build_opener(NoRedirect()).open(req, timeout=timeout) as response:
            raw = response.read(2_000_001)
        if len(raw) > 2_000_000:
            raise ValueError("Response too large")
        data = json.loads(raw)
        if not isinstance(data, dict) or "error" in data:
            result["error"] = "response_error"
        else:
            choices = data["choices"]
            if len(choices) != 1:
                raise ValueError("Expected one choice")
            choice = choices[0]
            msg = choice["message"]
            calls = msg.get("tool_calls") or []
            if not isinstance(calls, list):
                raise ValueError("Invalid tool_calls")
            result.update(ok=True, tool_calls=calls, finish_reason=choice.get("finish_reason"),
                          truncated=choice.get("finish_reason") == "length",
                          visible_text=msg.get("content") or "")
            if choice.get("finish_reason") == "content_filter":
                result.update(ok=False, error="content_filtered")
            usage = data.get("usage") or {}
            for key in ("completion_tokens", "prompt_tokens"):
                value = usage.get(key)
                result[key] = value if type(value) is int and value >= 0 else None
            details = usage.get("completion_tokens_details") or {}
            reasoning = details.get("reasoning_tokens", usage.get("reasoning_tokens"))
            total = result["completion_tokens"]
            result["reasoning_tokens"] = reasoning if type(reasoning) is int and total is not None and 0 <= reasoning <= total else None
    except HTTPError as exc:
        result.update(ok=False, error=f"http_{exc.code}")
        exc.close()
    except (URLError, OSError, TimeoutError):
        result.update(ok=False, error="transport_error")
    except (ValueError, TypeError, AttributeError, KeyError, RecursionError):
        result.update(ok=False, error="invalid_response")
    result["latency_s"] = time.perf_counter() - start
    return result
