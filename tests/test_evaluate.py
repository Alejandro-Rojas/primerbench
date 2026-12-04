import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from primerbench.eval_tasks import TASKS
from primerbench.evaluate import grade, evaluate_endpoint, summarize, main
from primerbench.eval_report import write_html


def response(text, **overrides):
    return {"ok": True, "natural_stop": True, "truncated": False,
            "visible_text": text, "latency_s": 0.1, **overrides}


class EvaluationTests(unittest.TestCase):
    def test_suite(self):
        self.assertEqual(len(TASKS), 15)
        self.assertEqual(len({t["id"] for t in TASKS}), 15)
        for task in TASKS:
            text = json.dumps(task["expected"]) if task["category"] == "json" else str(task["expected"])
            self.assertEqual(grade(task, response(text)), "pass", task["id"])

    def test_strict_math(self):
        task = {"category": "math", "expected": 42}
        self.assertEqual(grade(task, response("42")), "pass")
        self.assertEqual(grade(task, response("41")), "incorrect")
        self.assertEqual(grade(task, response("Answer: 42")), "format_error")

    def test_strict_json(self):
        task = {"category": "json", "expected": {"n": 1, "ok": True}}
        self.assertEqual(grade(task, response('{"ok":true,"n":1}')), "pass")
        self.assertEqual(grade(task, response('{"n":true,"ok":1}')), "incorrect")
        self.assertEqual(grade(task, response('{"n":1,"n":1,"ok":true}')), "format_error")
        self.assertEqual(grade(task, response('{"n":NaN,"ok":true}')), "format_error")
        self.assertEqual(grade(task, response('{"n":1,"ok":true,"extra":0}')), "incorrect")

    def test_truncation_not_pass(self):
        self.assertEqual(grade(TASKS[0], response("869", truncated=True)), "truncated")
        self.assertEqual(grade(TASKS[0], response("869", natural_stop=False)), "non_natural_stop")
        self.assertEqual(grade(TASKS[0], response("869", ok=False)), "request_error")

    def test_circuit_breaker(self):
        endpoint = {"name": "test", "model": "mock"}
        with patch("primerbench.evaluate.preflight", return_value=None), patch(
                "primerbench.evaluate.benchmark_request",
                return_value=response("", ok=False, error="http_503")) as request:
            result = evaluate_endpoint(endpoint, TASKS[:3], 2048, 5)
        self.assertEqual(request.call_count, 1)
        self.assertEqual(result["summary"]["counts"], {"request_error": 1, "skipped": 2})
        self.assertEqual(result["summary"]["attempted"], 1)

    def test_preflight_failure(self):
        with patch("primerbench.evaluate.preflight", return_value="health_http_503"), patch(
                "primerbench.evaluate.benchmark_request") as request:
            result = evaluate_endpoint({"name": "test", "model": "mock"}, TASKS[:3], 2048, 5)
        request.assert_not_called()
        self.assertEqual(result["summary"]["counts"], {"skipped": 3})

    def test_denominator(self):
        s = summarize([{"category": "math", "outcome": "pass"},
                       {"category": "math", "outcome": "skipped"}])
        self.assertEqual(s["pass_rate"], .5)

    def test_cli_report_no_generated_text(self):
        with tempfile.TemporaryDirectory() as d:
            config, out, page = [Path(d)/p for p in ("config.json", "out.json", "out.html")]
            config.write_text(json.dumps({"endpoints": [{"name": "<mock>", "model": "test",
                              "base_url": "http://localhost:1234/v1"}]}))
            with patch("primerbench.evaluate.preflight", return_value=None), patch(
                    "primerbench.evaluate.benchmark_request",
                    return_value=response("private-generated-text")):
                code = main(["--config", str(config), "--limit", "1", "--output", str(out),
                             "--html", str(page)])
            self.assertEqual(code, 0)
            self.assertNotIn("private-generated-text", out.read_text())
            self.assertNotIn("localhost", out.read_text())
            self.assertIn("&lt;mock&gt;", page.read_text())
            self.assertIn("0/1", page.read_text())


if __name__ == "__main__":
    unittest.main()
