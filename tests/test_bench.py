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
        if model != 'truncated':
            chunks.append({'choices': [{'delta': {}, 'finish_reason': 'stop'}]})
            if model != 'no-usage':
                chunks.append({'choices': [], 'usage': {'completion_tokens': 4, 'prompt_tokens': 8}})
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
            config.write_text(json.dumps({'endpoints': [self.ep]}))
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

    def test_empty_summary(self):
        self.assertIsNone(summary([], 1)['ttft_s']['p95'])


if __name__ == '__main__':
    unittest.main()
