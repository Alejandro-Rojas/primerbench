import contextlib
import io
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from primerbench.cli import main
from primerbench.client import discover_models
from primerbench.datasets import SUITES
from primerbench.evaluate import select_tasks
from primerbench.profiles import inspect_endpoint, profile_main


class DiscoveryProfileTests(unittest.TestCase):
    endpoint = {"name": "mock", "model": "auto", "base_url": "http://localhost:8000/v1"}

    def test_read_only_discovery_and_validation(self):
        for data, expected in [
            ([{"id": "m"}, {"id": "m"}], (["m"], None)),
            ([{"id": "m"}, {"id": "n"}], (["m", "n"], None)),
            ([{"id": ""}], ([], "invalid_model_discovery")),
            ([{"id": 1}], ([], "invalid_model_discovery")),
            ({"id": "m"}, ([], "invalid_model_discovery")),
        ]:
            with self.subTest(data=data), patch("primerbench.client.build_opener") as factory:
                opener = factory.return_value
                opener.open.return_value.__enter__.return_value = io.BytesIO(
                    json.dumps({"data": data}).encode())
                self.assertEqual(discover_models(self.endpoint, 3), expected)
                request = opener.open.call_args.args[0]
                self.assertEqual(request.get_method(), "GET")
                self.assertEqual(request.full_url, self.endpoint["base_url"] + "/models")
                self.assertEqual(opener.open.call_count, 1)

    def test_discovery_http_error(self):
        failure = HTTPError("http://localhost", 401, "Unauthorized", {}, io.BytesIO())
        with patch("primerbench.client.build_opener") as factory:
            factory.return_value.open.side_effect = failure
            self.assertEqual(discover_models(self.endpoint, 3), ([], "discovery_http_401"))

    def test_selection(self):
        for models, configured, chosen, error in [
            (["m"], "auto", "m", None),
            ([], "auto", None, "model_selection_required"),
            (["m", "n"], "auto", None, "model_selection_required"),
            (["m", "n"], "n", "n", None),
            (["m"], "old", None, "model_mismatch"),
        ]:
            with patch("primerbench.profiles.discover_models", return_value=(models, None)):
                row = inspect_endpoint({**self.endpoint, "model": configured}, 3)
                self.assertEqual(row["selected_model"], chosen)
                self.assertEqual(row["error"], error)
                self.assertEqual(row["available_models"], models)

    def test_category_counts(self):
        for n, total in [(1, 8), (5, 40), (None, 160)]:
            tasks = select_tasks(SUITES["core-v4"], per_category=n)
            counts = Counter(t["category"] for t in tasks)
            self.assertEqual(len(tasks), total)
            self.assertEqual(len(counts), 8)
            self.assertEqual(set(counts.values()), {n or 20})
            self.assertEqual(len({t["id"] for t in tasks}), total)
        self.assertEqual(len(select_tasks(SUITES["core-v4"], ["sql"], per_category=3)), 3)
        self.assertEqual(len(select_tasks(SUITES["core-v4"], limit=2)), 2)

    def test_discovery_cli_does_not_modify_config(self):
        with tempfile.TemporaryDirectory() as d:
            config = Path(d) / "config.json"
            original = json.dumps({"endpoints": [self.endpoint]})
            config.write_text(original)
            with patch("primerbench.profiles.discover_models", return_value=(["m"], None)), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(main(["discover", "--config", str(config)]), 0)
            row = json.loads(out.getvalue())["endpoints"][0]
            self.assertEqual(row["selected_model"], "m")
            self.assertNotIn("base_url", row)
            self.assertEqual(config.read_text(), original)

    def test_profile_pins_model_and_preserves_outputs(self):
        with tempfile.TemporaryDirectory() as d:
            config = Path(d) / "config.json"
            original = json.dumps({"endpoints": [self.endpoint]})
            config.write_text(original)
            seen = []
            def runner(argv):
                pinned_path = Path(argv[argv.index("--config") + 1])
                self.assertEqual(json.loads(pinned_path.read_text())["endpoints"][0]["model"], "m")
                self.assertNotEqual(pinned_path, config)
                seen.append((argv, pinned_path))
                return 0
            with patch("primerbench.profiles.discover_models", return_value=(["m"], None)), \
                    patch("primerbench.cli.main", side_effect=runner), \
                    patch("primerbench.evaluate.main", side_effect=runner):
                self.assertEqual(profile_main(["--config", str(config), "--profile", "quick",
                                               "--output-dir", d]), 0)
            self.assertEqual(len(seen), 2)
            self.assertEqual(seen[0][0][seen[0][0].index("--requests") + 1], "5")
            self.assertEqual(seen[1][0][seen[1][0].index("--per-category") + 1], "5")
            self.assertEqual(seen[0][1], seen[1][1])
            self.assertFalse(seen[0][1].exists())
            self.assertEqual(config.read_text(), original)
            self.assertEqual(len(list(Path(d).glob("quick-*/discovery.json"))), 1)

    def test_profile_stops_on_performance_failure(self):
        with tempfile.TemporaryDirectory() as d:
            config = Path(d) / "config.json"
            config.write_text(json.dumps({"endpoints": [self.endpoint]}))
            with patch("primerbench.profiles.discover_models", return_value=(["m"], None)), \
                    patch("primerbench.cli.main", return_value=1), \
                    patch("primerbench.evaluate.main") as evaluate:
                self.assertEqual(profile_main(["--config", str(config), "--profile", "smoke",
                                               "--output-dir", d]), 1)
                evaluate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
