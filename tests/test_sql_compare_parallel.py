import json
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from primerbench.eval_sql import SQL_TASKS, FIXTURES, execute_sql, grade_sql
from primerbench.evaluate import grade, normalized_grade
from primerbench.compare import compare_reports, write_html
from primerbench.cli import main


class SQLTests(unittest.TestCase):
    def test_all_trusted_references(self):
        self.assertEqual(len(SQL_TASKS),20)
        for t in SQL_TASKS:
            self.assertEqual(grade_sql(t,t["reference"]),"pass",t["id"])

    def test_result_and_order(self):
        t=SQL_TASKS[0]
        self.assertEqual(grade_sql(t,"SELECT name FROM clusters ORDER BY name DESC"),"incorrect")
        self.assertEqual(grade_sql(t,"SELECT name FROM clusters ORDER BY name ASC"),"pass")
        self.assertEqual(grade_sql(t,"SELECT 'alpha'"),"incorrect")

    def test_readonly_and_bounds(self):
        for sql in ["SELECT load_extension('x')","SELECT * FROM sqlite_master",
                    "SELECT 1; DROP TABLE queries","WITH x AS (SELECT 1) DELETE FROM queries",
                    "WITH RECURSIVE x(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM x) SELECT n FROM x",
                    "SELECT randomblob(1000000000)"]:
            with self.subTest(sql=sql), self.assertRaises((sqlite3.Error,ValueError)):
                execute_sql(sql,FIXTURES[0])

    def test_multistatement_grade(self):
        task=SQL_TASKS[0]
        self.assertEqual(grade_sql(task,"SELECT 1; DROP TABLE queries"),"sql_error")

    def test_normalization(self):
        task=SQL_TASKS[0]
        r={"ok":True,"natural_stop":True,"visible_text":"\x60\x60\x60sql\n"+task["reference"]+"\n\x60\x60\x60"}
        self.assertEqual(grade(task,r),"format_error")
        self.assertEqual(normalized_grade(task,r),"pass")


def evaluation(score):
    return {"kind":"model_evaluation","suite":"test","task_ids":["a","b"],
            "temperature":0,"normalization":"markdown-wrapper-v2",
            "results":[{"endpoint":"mock","model":"m","max_tokens":512,"complete":True,
                        "summary":{"planned":2,"attempted":2,"pass_rate":score,
                                   "normalized_pass_rate":score,"median_latency_s":1,"counts":{}},
                        "tasks":[{"task_id":"a","outcome":"pass"},
                                 {"task_id":"b","outcome":"pass" if score==1 else "incorrect"}]}]}


class ComparisonTests(unittest.TestCase):
    def test_accuracy_delta(self):
        r=compare_reports(evaluation(.5),evaluation(1))
        c=r["cases"][0]
        self.assertEqual(c["fixed_tasks"],["b"])
        self.assertEqual(c["metrics"][0]["delta"],50)
        self.assertEqual(c["metrics"][0]["direction"],"improved")
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"report.html"
            write_html(r,path)
            self.assertIn("Experiment comparison",path.read_text())

    def test_mismatched_tasks(self):
        b=evaluation(1)
        b["task_ids"]=["a","c"]
        with self.assertRaises(ValueError):
            compare_reports(evaluation(.5),b)

    def test_normalization_versions(self):
        b=evaluation(1)
        b["normalization"]="old"
        r=compare_reports(evaluation(.5),b)
        self.assertNotIn("normalized_accuracy",[m["metric"] for m in r["cases"][0]["metrics"]])

    def test_performance_workload_and_direction(self):
        def perf(rate):
            return {"settings":{"prompt_sha256":"abc","requests":1,"warmup":1,
                                "temperature":0,"timeout_s":120},
                    "cases":[{"endpoint":"mock","model":"m","concurrency":1,"max_tokens":512,
                              "summary":{"failures":0,"truncated":0,"aggregate_output_tokens_per_second":rate,
                                         "ttft_s":{"median":1/rate},"latency_s":{"median":1/rate,"p95":1/rate}}}]}
        a,b=perf(10),perf(20)
        r=compare_reports(a,b)
        self.assertEqual(r["cases"][0]["metrics"][0]["relative_change_pct"],100)
        self.assertEqual(r["cases"][0]["metrics"][2]["direction"],"improved")
        b["settings"]["prompt_sha256"]="different"
        with self.assertRaises(ValueError):
            compare_reports(a,b)


class ParallelTests(unittest.TestCase):
    def test_parallel_workers_and_report(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"config.json"
            out=Path(d)/"out.json"
            eps=[{"name":str(i),"model":"mock","base_url":f"http://localhost:{9000+i}/v1"} for i in range(2)]
            path.write_text(json.dumps({"endpoints":eps}))
            barrier=threading.Barrier(2)
            def preflight(ep,timeout):
                barrier.wait(timeout=5)
                return None
            sample={"ok":True,"error":None,"natural_stop":True,"truncated":False,
                    "stream_completed":True,"finish_reason":"stop","completion_tokens":10,
                    "latency_s":.1,"ttft_s":.01,"output_tokens_per_request_second":100}
            with patch("primerbench.cli.preflight",side_effect=preflight), patch(
                    "primerbench.cli.benchmark_request",return_value=sample):
                code=main(["--config",str(path),"--requests","1","--warmup","0",
                           "--parallel-endpoints","2","--quiet-progress","--output",str(out)])
            self.assertEqual(code,0)
            r=json.loads(out.read_text())
            self.assertEqual(r["settings"]["parallel_endpoints"],2)
            self.assertEqual([x["endpoint"] for x in r["cases"]],["0","1"])

    def test_reject_duplicate_origins(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"config.json"
            p.write_text(json.dumps({"endpoints":[
                {"name":"a","model":"m","base_url":"http://localhost:9000/v1"},
                {"name":"b","model":"m","base_url":"http://localhost:9000/v1"}]}))
            with self.assertRaises(SystemExit):
                main(["--config",str(p),"--parallel-endpoints","2"])
