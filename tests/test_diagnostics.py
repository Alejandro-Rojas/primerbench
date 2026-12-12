import json
import tempfile
import threading
import unittest
from pathlib import Path
from http.server import ThreadingHTTPServer
from urllib.request import urlopen, Request
from urllib.error import HTTPError

from primerbench.diagnostics import failure_kind, failure_counts
from primerbench.eval_report import write_html
from primerbench.history import save_report
from primerbench.web import handler


def row(**overrides):
    return {"task_id": "math-01", "category": "math", "outcome": "request_error",
            "normalized_outcome": "request_error", "error": "no_visible_output",
            "ttft_s": None, "completion_tokens": 2048, "reasoning_tokens": 2048,
            "finish_reason": "length", **overrides}


def report():
    return {"kind": "model_evaluation", "suite": "core-v1",
            "created_at": "2026-12-04T03:00:00Z", "task_ids": ["math-01"],
            "results": [{"endpoint": "mock", "model": "test", "max_tokens": 2048,
                         "complete": True, "tasks": [row()],
                         "summary": {"pass_rate": 0, "normalized_pass_rate": 0, "passed": 0,
                                     "planned": 1, "attempted": 1, "format_recovered": 0,
                                     "median_latency_s": 30, "counts": {"request_error": 1},
                                     "by_category": {"math": {"passed": 0, "planned": 1}}}}]}


class DiagnosticTests(unittest.TestCase):
    def test_budget_evidence(self):
        self.assertEqual(failure_kind(row(), 2048), "reasoning_budget_exhausted")
        self.assertEqual(failure_kind(row(), 4096), "token_limit_no_visible_answer")
        self.assertEqual(failure_kind(row(reasoning_tokens=None), 2048), "token_limit_no_visible_answer")
        self.assertEqual(failure_kind(row(finish_reason="stop"), 2048), "no_visible_answer")
        self.assertEqual(failure_kind(row(ttft_s=0.1), 2048), "token_limit_no_visible_answer")

    def test_other_outcomes(self):
        self.assertEqual(failure_kind(row(outcome="incorrect", error=None, finish_reason="stop")), "incorrect_answer")
        self.assertEqual(failure_kind(row(outcome="format_error", normalized_outcome="pass")), "formatting_recovered")
        self.assertEqual(failure_kind(row(outcome="truncated", error=None)), "token_limit_truncation")
        self.assertEqual(failure_kind(row(error="http_503")), "transport_or_http_error")
        self.assertEqual(failure_kind(row(error="invalid_stream")), "protocol_error")
        self.assertIsNone(failure_kind(row(outcome="pass")))
        self.assertEqual(failure_counts([row(),row(),row(outcome="pass")],2048),
                         {"reasoning_budget_exhausted":2})

    def test_historical_html_and_no_mutation(self):
        r=report()
        before=json.dumps(r)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"report.html"
            write_html(r,p)
            self.assertIn("reasoning_budget_exhausted",p.read_text())
        self.assertEqual(before,json.dumps(r))

    def test_live_loopback_api(self):
        with tempfile.TemporaryDirectory() as d:
            db=Path(d)/"history.sqlite"
            r=report()
            run=save_report(db,r)
            server=ThreadingHTTPServer(("127.0.0.1",0),handler(db,0))
            port=server.server_port
            server.RequestHandlerClass=handler(db,port)
            thread=threading.Thread(target=server.serve_forever,daemon=True)
            thread.start()
            base=f"http://127.0.0.1:{port}"
            try:
                with urlopen(base+"/",timeout=5) as response:
                    self.assertIn(b"PrimerBench",response.read())
                    csp=response.headers["Content-Security-Policy"]
                    self.assertNotIn("unsafe-inline",csp)
                    self.assertIn("script-src 'sha256-",csp)
                    self.assertIn("style-src 'sha256-",csp)
                    self.assertEqual(response.headers["Referrer-Policy"],"no-referrer")
                    self.assertEqual(response.headers["X-Frame-Options"],"DENY")
                with urlopen(base+"/api/runs",timeout=5) as response:
                    self.assertEqual(json.load(response)[0]["id"],run)
                with urlopen(base+"/api/runs/"+run,timeout=5) as response:
                    data=json.load(response)
                self.assertEqual(data["results"][0]["failure_diagnostics"],{"reasoning_budget_exhausted":1})
                self.assertEqual(data["results"][0]["summary"]["counts"],{"request_error":1})
                with self.assertRaises(HTTPError) as error:
                    urlopen(Request(base+"/api/runs",headers={"Host":"example.invalid"}),timeout=5)
                self.assertEqual(error.exception.code,403)
                error.exception.close()
                with self.assertRaises(HTTPError) as error:
                    urlopen(Request(base+"/api/runs",headers={"Origin":"https://example.invalid"}),timeout=5)
                self.assertEqual(error.exception.code,403)
                error.exception.close()
                with self.assertRaises(HTTPError) as error:
                    urlopen(base+"/api/runs/extra/"+run,timeout=5)
                self.assertEqual(error.exception.code,400)
                error.exception.close()
            finally:
                server.shutdown()
                thread.join(timeout=5)
                server.server_close()
