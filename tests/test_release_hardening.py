import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from primerbench.cli import benchmark_request, load_config, summary
from primerbench.client import benchmark_request as client_request
from primerbench.config import load_config as config_load
from primerbench.metrics import summary as metric_summary
from primerbench.contracts import atomic_json, validate_paths, provenance
from primerbench.datasets import SUITES, load_gsm8k, fingerprint
from primerbench.evaluate import grade, normalized_grade
from primerbench.compare import compare_reports
from primerbench.history import clean_report


class ReleaseTests(unittest.TestCase):
    def test_compatibility_exports(self):
        self.assertIs(benchmark_request, client_request)
        self.assertIs(load_config, config_load)
        self.assertIs(summary, metric_summary)
        self.assertEqual([len(SUITES[k]) for k in SUITES], [15,80,100,160])

    def test_atomic_private_reports_and_paths(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"report.json"
            atomic_json(p,{"answer":42})
            with self.assertRaises(ValueError):
                atomic_json(p,{"invalid":float("nan")})
            self.assertEqual(json.loads(p.read_text()),{"answer":42})
            self.assertEqual(list(Path(d).glob("*.tmp")),[])
            with self.assertRaises(ValueError):
                validate_paths(p,p.resolve())
            self.assertIn("primerbench_version",provenance())

    def test_dataset_adapter(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"test.jsonl"
            raw=(json.dumps({"question":"What is 7.5 times 2?","answer":"Reasoning.\n#### 15.0"})+"\n").encode()*1319
            p.write_bytes(raw)
            with self.assertRaises(ValueError):
                load_gsm8k(p)
            with patch("primerbench.datasets.GSM8K_TEST_SHA256",hashlib.sha256(raw).hexdigest()):
                tasks,digest=load_gsm8k(p)
            self.assertEqual(len(tasks),1319)
            self.assertNotIn("Reasoning.",tasks[0]["prompt"])
            self.assertEqual(digest,hashlib.sha256(raw).hexdigest())
            self.assertEqual(tasks[0]["id"],"math-gsm8k-0001")
            def response(s):
                return {"ok":True,"natural_stop":True,"visible_text":s}
            self.assertEqual(grade(tasks[0],response("15")),"pass")
            self.assertEqual(grade(tasks[0],response("15.5")),"incorrect")
            self.assertEqual(normalized_grade(tasks[0],response("**15.0**")),"pass")
            self.assertEqual(grade(tasks[0],response("NaN")),"format_error")

    def test_fingerprints_and_history(self):
        self.assertEqual(fingerprint({"a":1,"b":2}),fingerprint({"b":2,"a":1}))
        self.assertNotEqual(fingerprint([1,2]),fingerprint([2,1]))
        r={"kind":"model_evaluation","created_at":"2026-01-01T00:00:00Z",
           "suite":"core-v4","task_ids":["math-01"],"task_sha256":"a","temperature":0,"results":[]}
        with self.assertRaises(ValueError):
            compare_reports(r,{**r,"task_sha256":"b"})
        self.assertEqual(clean_report(r)["task_sha256"],"a")
