import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from primerbench.report import finish_counts, normalize, write_html
from primerbench.telemetry import collect_gpus, collect, numeric, sample


def historical():
    return {"created_at": "2026-12-04T00:00:00+00:00", "settings": {"max_tokens": 2048},
            "cases": [{"endpoint": "<script>alert(1)</script>", "model": "mock", "concurrency": 1,
                       "summary": {"attempts": 2, "successes": 2, "ttft_s": {"median": 1},
                                   "latency_s": {"median": 2, "p95": 3},
                                   "requests_per_second": .5, "aggregate_output_tokens_per_second": 12},
                       "samples": [{"ok": True, "finish_reason": "stop"},
                                   {"ok": True, "finish_reason": "length"}]}]}


class DashboardTests(unittest.TestCase):
    def test_legacy_finish_counts(self):
        case = historical()["cases"][0]
        self.assertEqual(finish_counts(case), (1, 1))
        case["samples"] = []
        self.assertEqual(finish_counts(case), (None, None))

    def test_normalize_missing_reasoning(self):
        rows, skipped = normalize([historical()])
        self.assertEqual(rows[0]["natural"], 1)
        self.assertEqual(rows[0]["truncated"], 1)
        self.assertIsNone(rows[0]["reasoning"])
        self.assertEqual(skipped, [])

    def test_dashboard_escapes_and_shows_telemetry(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "report.html"
            telemetry = {"host_label": "lab", "samples": [{"gpus": [
                {"index": 0, "name": "GPU", "utilization_pct": 80}]}]}
            write_html([historical()], out, [telemetry])
            raw = out.read_text()
            self.assertNotIn("<script>alert(1)</script>", raw)
            self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", raw)
            self.assertIn("Natural stops: 1", raw)
            self.assertIn("Truncated: 1", raw)
            self.assertIn("80.0", raw)
            self.assertIn('id="workload"', raw)


class TelemetryTests(unittest.TestCase):
    def test_parse(self):
        self.assertIsNone(numeric("N/A"))
        self.assertIsNone(numeric("nan"))
        self.assertEqual(numeric("42.5"), 42.5)
        with patch("primerbench.telemetry.query", return_value=[
            ["0", "GPU", "80", "1000", "32000", "N/A", "50"]
        ]):
            gpu = collect_gpus()[0]
            self.assertEqual(gpu["utilization_pct"], 80)
            self.assertIsNone(gpu["power_w"])

    def test_unsupported_field_fallback(self):
        failure = subprocess.CalledProcessError(1, ["nvidia-smi"])
        with patch("primerbench.telemetry.query", side_effect=[
            failure, [["0", "GPU"]], [["0", "80"]], failure,
            [["0", "32000"]], failure, [["0", "50"]]
        ]):
            gpu = collect_gpus()[0]
            self.assertEqual(gpu["utilization_pct"], 80)
            self.assertIsNone(gpu["memory_used_mib"])
            self.assertEqual(gpu["memory_total_mib"], 32000)

    def test_missing_command(self):
        with patch("primerbench.telemetry.collect_gpus", side_effect=FileNotFoundError):
            self.assertEqual(sample()["error"], "nvidia_smi_not_found")

    def test_checkpoint(self):
        with tempfile.TemporaryDirectory() as d, patch(
            "primerbench.telemetry.sample",
            return_value={"at": "test", "gpus": [], "error": "nvidia_smi_not_found"}
        ):
            out = Path(d) / "telemetry.json"
            result = collect("lab", 10, 1, out)
            self.assertEqual(len(result["samples"]), 1)
            self.assertEqual(json.loads(out.read_text()), result)
            self.assertIsNotNone(result["ended_at"])


if __name__ == "__main__":
    unittest.main()
