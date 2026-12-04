import unittest
from unittest.mock import patch
from primerbench.engine_metrics import parse, compare
from primerbench.cli import run_case
from primerbench.report import engine_html


def snap(**values):
    return {"values": {"server_start_time_seconds": 100, **values}, "error": None}


class EngineMetricsTests(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse("# HELP ninfer_engine_ready status\nninfer_engine_ready 1\n"
                               "ninfer_prompt_tokens_total 100\nninfer_decode_tokens_total NaN\n"
                               'ninfer_model_info{model_name="secret"} 1\nother 5\n'),
                         {"engine_ready": 1, "prompt_tokens_total": 100})

    def test_delta(self):
        result = compare(snap(prompt_tokens_total=100, prompt_tokens_cached_total=50,
                              spec_decode_draft_tokens_total=10, spec_decode_accepted_tokens_total=5),
                         snap(prompt_tokens_total=120, prompt_tokens_cached_total=65,
                              spec_decode_draft_tokens_total=30, spec_decode_accepted_tokens_total=20))
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["cache_ratio"], .75)
        self.assertEqual(result["draft_acceptance_ratio"], .75)

    def test_resets_and_missing_epoch(self):
        self.assertEqual(compare(snap(), snap(server_start_time_seconds=101))["status"], "server_restarted")
        self.assertEqual(compare(snap(decode_tokens_total=100), snap(decode_tokens_total=10))["status"],
                         "counter_reset")
        self.assertEqual(compare(snap(), {"values": {}, "error": None})["status"], "server_epoch_unknown")

    def test_unavailable_and_zero_denominator(self):
        self.assertEqual(compare(snap(), {"values": {}, "error": "metrics_http_404"})["status"], "unavailable")
        result = compare(snap(prompt_tokens_total=100), snap(prompt_tokens_total=100))
        self.assertIsNone(result["cache_ratio"])

    def test_dashboard(self):
        m = compare(snap(generation_tokens_total=100), snap(generation_tokens_total=140))
        page = engine_html([{"cases": [{"endpoint": "<unsafe>", "concurrency": 1, "engine_metrics": m}]}])
        self.assertIn("&lt;unsafe&gt;", page)
        self.assertIn("<td>40</td>", page)

    def test_case_warmup_excluded(self):
        calls = []
        def request(*args):
            calls.append("request")
            return {"ok": True, "error": None, "completion_tokens": 10, "finish_reason": "stop"}
        def capture(*args):
            calls.append("snapshot")
            return snap(generation_tokens_total=calls.count("request") * 10)
        with patch("primerbench.cli.benchmark_request", side_effect=request), patch(
                "primerbench.engine_metrics.snapshot", side_effect=capture):
            case = run_case({"name": "mock", "model": "model"}, "test", 2, 1, 20, 5, 1, True)
        self.assertEqual(calls, ["request", "snapshot", "request", "request", "snapshot"])
        self.assertEqual(case["engine_metrics"]["deltas"]["generation_tokens_total"], 20)


if __name__ == "__main__":
    unittest.main()
