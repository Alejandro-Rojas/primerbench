import unittest
from unittest.mock import patch
from primerbench.evaluate import grade, normalized_grade, summarize, evaluate_endpoint
from primerbench.cli import run_case


def response(text, **overrides):
    return {"ok": True, "natural_stop": True, "truncated": False,
            "visible_text": text, "latency_s": .1, **overrides}


class NormalizedScoreTests(unittest.TestCase):
    def test_bold_math(self):
        task = {"category": "math", "expected": 371}
        self.assertEqual(grade(task, response("**371**")), "format_error")
        self.assertEqual(normalized_grade(task, response("**371**")), "pass")
        self.assertEqual(normalized_grade(task, response("**372**")), "incorrect")
        self.assertEqual(normalized_grade(task, response("Answer: **371**")), "format_error")

    def test_json_wrapper(self):
        task = {"category": "json", "expected": {"n": 1}}
        fence = chr(96) * 3
        wrapped = lambda text: fence + "json\n" + text + "\n" + fence
        self.assertEqual(grade(task, response(wrapped('{"n":1}'))), "format_error")
        self.assertEqual(normalized_grade(task, response(wrapped('{"n":1}'))), "pass")
        self.assertEqual(normalized_grade(task, response(wrapped('{"n":true}'))), "incorrect")
        self.assertEqual(normalized_grade(task, response(wrapped('{"n":1,"n":1}'))), "format_error")
        self.assertEqual(normalized_grade(task, response(wrapped('{"n":1}') + " extra")), "format_error")

    def test_never_recover_truncated_or_transport_failure(self):
        task = {"category": "math", "expected": 371}
        self.assertEqual(normalized_grade(task, response("**371**", truncated=True)), "truncated")
        self.assertEqual(normalized_grade(task, response("**371**", ok=False)), "request_error")

    def test_both_denominators_and_privacy(self):
        task = {"id": "math-x", "category": "math", "expected": 371, "prompt": "synthetic"}
        with patch("primerbench.evaluate.preflight", return_value=None), patch(
                "primerbench.evaluate.benchmark_request", return_value=response("**371**")):
            r = evaluate_endpoint({"name": "mock", "model": "mock"}, [task], 2048, 5)
        row = r["tasks"][0]
        self.assertEqual(row["outcome"], "format_error")
        self.assertEqual(row["normalized_outcome"], "pass")
        self.assertNotIn("failure_output", row)
        s = summarize([row, {"category": "math", "outcome": "skipped", "normalized_outcome": "skipped"}])
        self.assertEqual(s["pass_rate"], 0)
        self.assertEqual(s["normalized_pass_rate"], .5)
        self.assertEqual(s["format_recovered"], 1)
        self.assertEqual(s["by_category"]["math"]["normalized_pass_rate"], .5)


class LiveProgressTests(unittest.TestCase):
    def test_progress_and_circuit_breaker(self):
        messages = []
        sample = {"ok": True, "error": None, "completion_tokens": 10,
                  "finish_reason": "stop", "latency_s": .2,
                  "output_tokens_per_request_second": 50}
        failed = {**sample, "ok": False, "error": "http_503"}
        with patch("primerbench.cli.benchmark_request", side_effect=[sample, sample, failed]) as req:
            case = run_case({"name": "mock", "model": "mock"}, "test", 4, 1, 20, 5, 1,
                            progress=messages.append)
        self.assertEqual(req.call_count, 3)
        self.assertEqual(case["skipped_requests"], 2)
        self.assertTrue(any("warmup 1/1" in m for m in messages))
        self.assertTrue(any("1/4 done" in m and "50.0 tok/s" in m for m in messages))
        self.assertTrue(any("2/4 done" in m and "http_503" in m for m in messages))
        self.assertFalse(any("3/4 done" in m for m in messages))


if __name__ == "__main__":
    unittest.main()
