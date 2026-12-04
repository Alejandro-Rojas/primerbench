import io
import json
import tempfile
import unittest
from pathlib import Path
from collections import Counter
from unittest.mock import patch, MagicMock

from primerbench.eval_tasks import TASKS
from primerbench.eval_expanded import EXPANDED_TASKS
from primerbench.evaluate import grade, evaluate_endpoint, main
from primerbench.eval_tools import tool_request


def response(task, **overrides):
    expected = task["expected"]
    calls = [{"type":"function", "function":{"name":expected["name"],
              "arguments":json.dumps(expected["arguments"])}}]
    return {"ok":True, "truncated":False, "finish_reason":"tool_calls",
            "tool_calls":calls, "latency_s":0.1, **overrides}


class ExpandedTests(unittest.TestCase):
    def test_suite_counts_and_reference_answers(self):
        self.assertEqual(EXPANDED_TASKS[:15], TASKS)
        self.assertEqual(len({t["id"] for t in EXPANDED_TASKS}),80)
        self.assertEqual(Counter(t["category"] for t in EXPANDED_TASKS),
                         {"math":20,"json":20,"instruction":20,"tool":20})
        for t in EXPANDED_TASKS:
            if t["category"] == "tool":
                r = response(t)
            else:
                r = {"ok":True,"natural_stop":True,"truncated":False,
                     "visible_text":json.dumps(t["expected"]) if t["category"]=="json" else str(t["expected"])}
            self.assertEqual(grade(t,r),"pass",t["id"])

    def test_tool_failures(self):
        t = next(t for t in EXPANDED_TASKS if t["category"]=="tool")
        self.assertEqual(grade(t,response(t,tool_calls=[])),"missing_tool_call")
        r = response(t)
        r["tool_calls"] *= 2
        self.assertEqual(grade(t,r),"incorrect_tool_count")
        r = response(t)
        r["tool_calls"][0]["function"]["name"] = "wrong"
        self.assertEqual(grade(t,r),"incorrect_tool")
        r = response(t)
        r["tool_calls"][0]["function"]["arguments"] = '{"service":123}'
        self.assertEqual(grade(t,r),"incorrect_arguments")
        r["tool_calls"][0]["function"]["arguments"] = '{"service":"trino","service":"trino"}'
        self.assertEqual(grade(t,r),"format_error")
        self.assertEqual(grade(t,response(t,truncated=True)),"truncated")
        self.assertEqual(grade(t,response(t,finish_reason="stop")),"non_natural_stop")

    def test_native_request(self):
        t = next(t for t in EXPANDED_TASKS if t["category"]=="tool")
        calls = response(t)["tool_calls"]
        mock = MagicMock()
        mock.open.return_value.__enter__.return_value.read.return_value = json.dumps({
            "choices":[{"finish_reason":"tool_calls","message":{"tool_calls":calls}}],
            "usage":{"completion_tokens":42,"completion_tokens_details":{"reasoning_tokens":10}}
        }).encode()
        with patch("primerbench.eval_tools.build_opener",return_value=mock):
            r = tool_request({"model":"mock","base_url":"http://localhost/v1"},t,2048,5)
        payload = json.loads(mock.open.call_args.args[0].data)
        self.assertFalse(payload["stream"])
        self.assertEqual(payload["tools"], t["tools"])
        self.assertNotIn("expected",payload)
        self.assertEqual(r["reasoning_tokens"],10)
        self.assertEqual(grade(t,r),"pass")

    def test_diagnostics_opt_in(self):
        ep = {"name":"mock","model":"mock"}
        r = {"ok":True,"natural_stop":True,"visible_text":"not the answer","latency_s":.1}
        with patch("primerbench.evaluate.preflight",return_value=None), patch(
                "primerbench.evaluate.benchmark_request",return_value=r):
            a = evaluate_endpoint(ep,TASKS[:1],2048,5)
            b = evaluate_endpoint(ep,TASKS[:1],2048,5,capture_failures=True)
        self.assertNotIn("failure_output",a["tasks"][0])
        self.assertEqual(b["tasks"][0]["failure_output"],"not the answer")

    def test_tool_dispatch(self):
        t = next(t for t in EXPANDED_TASKS if t["category"]=="tool")
        with patch("primerbench.evaluate.preflight",return_value=None), patch(
                "primerbench.evaluate.tool_request",return_value=response(t)) as req, patch(
                "primerbench.evaluate.benchmark_request") as bench:
            r = evaluate_endpoint({"name":"mock","model":"mock"},[t],2048,5)
        req.assert_called_once()
        bench.assert_not_called()
        self.assertEqual(r["summary"]["passed"],1)
