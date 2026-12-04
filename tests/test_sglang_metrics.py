import unittest
from unittest.mock import MagicMock, patch

from primerbench.engine_metrics import parse_sglang, compare, snapshot
from primerbench.report import engine_html


def fixture(prompt=100, generated=200, cache=0.4, model="inkling"):
    labels = '{model_name="' + model + '"}'
    return "\n".join(f"sglang:{key}{labels} {value}" for key, value in {
        "prompt_tokens_total": prompt, "generation_tokens_total": generated,
        "num_running_reqs": 0, "num_queue_reqs": 0, "token_usage": .25,
        "cache_hit_rate": cache, "gen_throughput": 45.5,
    }.items())


def snap(body):
    values, series, ambiguous = parse_sglang(body)
    return {"backend": "sglang", "values": values, "series": series,
            "ambiguous": ambiguous, "error": None}


class SGLangMetricsTests(unittest.TestCase):
    def test_labels_and_scientific_notation(self):
        values, series, ambiguous = parse_sglang(
            'sglang:generation_tokens_total{model_name="example model"} 1.2e3\n'
            'sglang:token_usage{model_name="example model"} 0.5\n'
            'sglang:cache_hit_rate 1.2\n'
            'sglang:num_running_reqs NaN\n'
            'sglang:unknown_metric 99\n')
        self.assertEqual(values, {"generation_tokens_total": 1200, "token_usage": .5})
        self.assertEqual(ambiguous, [])
        self.assertNotIn("example model", str(series))

    def test_ambiguous_series_not_summed(self):
        values, series, ambiguous = parse_sglang(
            'sglang:generation_tokens_total{rank="0"} 10\n'
            'sglang:generation_tokens_total{rank="1"} 10\n'
            'sglang:num_queue_reqs 2\n')
        self.assertEqual(values, {"num_queue_reqs": 2})
        self.assertNotIn("generation_tokens_total", series)
        self.assertEqual(ambiguous, ["generation_tokens_total"])


    def test_streaming_counters_exclude_nonstreaming(self):
        def sample(p, g):
            return '\n'.join([
                'sglang:prompt_tokens_total{engine_type="unified",is_streaming="false",model_name="inkling-2-mini"} 10069',
                f'sglang:prompt_tokens_total{{engine_type="unified",is_streaming="true",model_name="inkling-2-mini"}} {p}',
                'sglang:generation_tokens_total{engine_type="unified",is_streaming="false",model_name="inkling-2-mini"} 2699',
                f'sglang:generation_tokens_total{{engine_type="unified",is_streaming="true",model_name="inkling-2-mini"}} {g}',
                'sglang:cached_tokens_total{cache_source="device",engine_type="unified",model_name="inkling-2-mini"} 8832'
            ])
        before = snap(sample(3264, 32301))
        after = snap(sample(3284, 34349))
        self.assertEqual(before["ambiguous"], [])
        self.assertEqual(before["values"]["generation_tokens_total"], 32301)
        self.assertEqual(compare(before, after)["deltas"],
                         {"prompt_tokens_total": 20, "generation_tokens_total": 2048, "cached_tokens_total": 0})

    def test_monotonic_without_epoch(self):
        r = compare(snap(fixture()), snap(fixture(120, 240, .8)))
        self.assertEqual(r["status"], "monotonic_epoch_unverified")
        self.assertEqual(r["deltas"], {"prompt_tokens_total": 20, "generation_tokens_total": 40})
        self.assertIsNone(r["cache_ratio"])
        self.assertIsNone(r["draft_acceptance_ratio"])

    def test_counter_reset_and_label_change(self):
        self.assertEqual(compare(snap(fixture()), snap(fixture(120, 1)))["status"], "counter_reset")
        r = compare(snap(fixture()), snap(fixture(120, 240, model="other")))
        self.assertEqual(r["status"], "no_counter_pairs")
        self.assertEqual(r["deltas"], {})

    def test_live_snapshot_adapter_dispatch(self):
        opener = MagicMock()
        opener.open.return_value.__enter__.return_value.read.return_value = fixture().encode()
        with patch("primerbench.engine_metrics.build_opener", return_value=opener):
            r = snapshot({"base_url": "http://localhost:8000/v1"})
        self.assertEqual(r["backend"], "sglang")
        self.assertEqual(r["values"]["generation_tokens_total"], 200)
        self.assertIsNone(r["error"])
        self.assertEqual(opener.open.call_args.args[0].full_url, "http://localhost:8000/metrics")

    def test_dashboard(self):
        m = compare(snap(fixture()), snap(fixture(120, 240, .8)))
        page = engine_html([{"cases": [{"endpoint":"gb10", "concurrency":1, "engine_metrics":m}]}])
        self.assertIn("<td>sglang</td>", page)
        self.assertIn("<td>40</td>", page)
        self.assertIn("40.0% → 80.0%", page)
        self.assertIn("monotonic_epoch_unverified", page)
        self.assertIn("token pool usage", page)


if __name__ == "__main__":
    unittest.main()
