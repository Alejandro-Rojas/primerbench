import io
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from primerbench.cli import benchmark_request, load_config, main, run_case, sse_events, summary


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == '/health':
            body = {'status': 'ok'}
        elif self.path == '/v1/models':
            body = {'data': [{'id': 'ok'}]}
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        model = data['model']
        if model == 'error':
            self.send_error(503)
            return
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.end_headers()
        if model == 'bad':
            self.wfile.write(b'data: not-json\n\n')
            return
        chunks = [{'choices': [{'delta': {'role': 'assistant'}}]},
                  {'choices': [{'delta': {'reasoning_content': 'hidden'}}]},
                  {'choices': [{'delta': {'content': 'Hello'}}]}]
        if model == 'reasoning-only':
            chunks = chunks[:2]
        if model != 'truncated':
            chunks.append({'choices': [{'delta': {}, 'finish_reason': 'length' if model in ('length', 'reasoning-only') else 'stop'}]})
            if model != 'no-usage':
                chunks.append({'choices': [], 'usage': {'completion_tokens': 4, 'prompt_tokens': 8, 'completion_tokens_details': {'reasoning_tokens': 2}}})
        for chunk in chunks:
            self.wfile.write(('data: ' + json.dumps(chunk) + '\n\n').encode())
        if model != 'truncated':
            self.wfile.write(b'data: [DONE]\n\n')


class BenchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.ep = {'name': 'mock', 'base_url': f'http://127.0.0.1:{cls.server.server_port}/v1', 'model': 'ok'}

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join()
        cls.server.server_close()

    def request(self, model):
        return benchmark_request({**self.ep, 'model': model}, 'prompt', 10, 3)

    def test_stream(self):
        r = self.request('ok')
        self.assertTrue(r['ok'])
        self.assertEqual(r['completion_tokens'], 4)
        self.assertGreaterEqual(r['latency_s'], r['ttft_s'])

    def test_opt_in_visible_capture(self):
        normal = self.request('ok')
        self.assertNotIn('visible_text', normal)
        captured = benchmark_request(self.ep, 'prompt', 10, 3, capture_text=True)
        self.assertEqual(captured['visible_text'], 'Hello')
        self.assertNotIn('hidden', captured['visible_text'])

    def test_no_usage(self):
        r = self.request('no-usage')
        self.assertTrue(r['ok'])
        self.assertIsNone(r['output_tokens_per_request_second'])
        self.assertIsNone(summary([r], 1)['aggregate_output_tokens_per_second'])

    def test_failure(self):
        self.assertEqual(self.request('error')['error'], 'http_503')
        self.assertEqual(self.request('bad')['error'], 'invalid_stream')
        self.assertEqual(self.request('truncated')['error'], 'incomplete_stream')

    def test_sse(self):
        self.assertEqual(list(sse_events(io.BytesIO(b': ping\ndata: one\ndata: two\n\ndata: [DONE]\n\n'))), ['one\ntwo', '[DONE]'])

    def test_concurrency(self):
        r = run_case(self.ep, 'prompt', 6, 3, 10, 3, 1)
        self.assertEqual(r['summary']['successes'], 6)
        self.assertEqual(len(r['samples']), 6)
        self.assertGreater(r['summary']['aggregate_output_tokens_per_second'], 0)

    def test_cli_redaction(self):
        with tempfile.TemporaryDirectory() as d:
            config, report = Path(d)/'config.json', Path(d)/'report.json'
            config.write_text(json.dumps({'endpoints': [{**self.ep, 'max_concurrency': 2}]}))
            self.assertEqual(main(['--config', str(config), '--requests', '2', '--concurrency', '1', '2', '--warmup', '0', '--prompt', 'private sample', '--output', str(report)]), 0)
            raw = report.read_text()
            self.assertNotIn(self.ep['base_url'], raw)
            self.assertNotIn('private sample', raw)
            self.assertEqual(len(json.loads(raw)['cases']), 2)

    def test_config_rejects_credentials(self):
        with tempfile.TemporaryDirectory() as d:
            config = Path(d)/'config.json'
            config.write_text(json.dumps({'endpoints': [{**self.ep, 'base_url': 'http://user:secret@localhost/v1'}]}))
            with self.assertRaises(ValueError):
                load_config(config)

    def test_reasoning_and_finish(self):
        r = self.request('length')
        self.assertTrue(r['ok'])
        self.assertTrue(r['truncated'])
        self.assertFalse(r['natural_stop'])
        self.assertEqual(r['reasoning_tokens'], 2)
        self.assertEqual(r['non_reasoning_tokens'], 2)
        self.assertLessEqual(r['first_reasoning_s'], r['ttft_s'])
        r = self.request('reasoning-only')
        self.assertFalse(r['ok'])
        self.assertTrue(r['stream_completed'])
        self.assertTrue(r['truncated'])
        self.assertEqual(r['error'], 'no_visible_output')

    def test_discovery(self):
        from primerbench.cli import preflight
        ep = {**self.ep, 'model': 'auto'}
        self.assertIsNone(preflight(ep, 3))
        self.assertEqual(ep['model'], 'ok')
        self.assertEqual(preflight({**ep, 'model': 'missing'}, 3), 'model_mismatch')

    def test_circuit(self):
        case = run_case({**self.ep, 'model': 'error'}, 'prompt', 10, 2, 10, 3, 0)
        self.assertEqual(case['summary']['attempts'], 2)
        self.assertEqual(case['skipped_requests'], 8)
        self.assertEqual(case['stop_reason'], 'http_503')

    def test_cap_and_html(self):
        with tempfile.TemporaryDirectory() as d:
            config, report, html = (Path(d)/p for p in ('config.json', 'report.json', 'report.html'))
            config.write_text(json.dumps({'endpoints': [{**self.ep, 'model': 'auto'}]}))
            result = main(['--config', str(config), '--requests', '2', '--concurrency', '1', '2',
                           '--warmup', '0', '--output', str(report), '--html', str(html)])
            self.assertEqual(result, 1)
            data = json.loads(report.read_text())
            self.assertEqual(data['skipped_cases'][0]['reason'], 'concurrency_cap')
            self.assertEqual(data['cases'][0]['summary']['natural_stops'], 2)
            self.assertIn('PrimerBench', html.read_text())

    def test_empty_summary(self):
        self.assertIsNone(summary([], 1)['ttft_s']['p95'])


if __name__ == '__main__':
    unittest.main()
