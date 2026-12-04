import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from primerbench.eval_advanced import PYTHON_TASKS, INFRA_TASKS, CONTEXT_TASKS, grade_python
from primerbench.evaluate import grade, normalized_grade
from primerbench.history import save_report, list_runs, get_run
from primerbench.routing import recommend, main as route_main
from primerbench.web import api_response, PAGE


class AdvancedTests(unittest.TestCase):
    def test_python_reference_expressions(self):
        exprs=["a+b","abs(a-b)","max(a,b)","n%2==0","n%7","n//k","sum(xs)","len(xs)",
               "sorted(xs)","xs[::-1]","xs[:2]","xs[1:]","xs[::2]","s[0] if s else ''","s[::-1]",
               "a+':'+b","max(0,min(n,100))","a<=n<=b","max(xs)-min(xs)",
               "sorted(xs)[0] if xs else None"]
        self.assertEqual(len(PYTHON_TASKS),20)
        for task,expr in zip(PYTHON_TASKS,exprs):
            self.assertEqual(grade_python(task,expr),"pass",task["id"])

    def test_python_restricted(self):
        t=PYTHON_TASKS[0]
        for expr in ["__import__('os')","a.__class__","open('/etc/passwd')","[x for x in [1]]","a**100000","'x'*10000000"]:
            self.assertNotEqual(grade_python(t,expr),"pass")
        self.assertEqual(grade_python(t,"8"),"incorrect")
        self.assertEqual(grade_python(t,"import os"),"format_error")
        r={"ok":True,"natural_stop":True,"visible_text":"\x60\x60\x60python\na+b\n\x60\x60\x60"}
        self.assertEqual(grade(t,r),"format_error")
        self.assertEqual(normalized_grade(t,r),"pass")

    def test_inline_python_normalization(self):
        cases={4:"n % 2 == 0",5:"n % 7",7:"sum(xs)",10:"xs[::-1]",11:"xs[:2]",
               14:'s[0] if s else ""',15:"s[::-1]",16:"a + ':' + b",
               18:"a <= n <= b",19:"max(xs) - min(xs)",
               20:"sorted(xs)[0] if xs else None"}
        for n,expr in cases.items():
            t=PYTHON_TASKS[n-1]
            r={"ok":True,"natural_stop":True,"visible_text":chr(96)+expr+chr(96)}
            self.assertEqual(grade(t,r),"format_error",t["id"])
            self.assertEqual(normalized_grade(t,r),"pass",t["id"])
        t=PYTHON_TASKS[0]
        r={"ok":True,"natural_stop":True,"visible_text":chr(96)+"a-b"+chr(96)}
        self.assertEqual(normalized_grade(t,r),"incorrect")

    def test_infra_explicit_answer_headers(self):
        headers={2:"**C. Inspect node allocatable memory and pod requests.**",
                 3:"**B. Check registry credentials and imagePullSecrets.**",
                 8:"**C.** Find directories containing excessive numbers of files.",
                 12:"**B**",13:"**A**",14:"**C. Check exporter listener and target address.**",
                 15:"**B**",16:"**A**",17:"**C**",19:"**A**"}
        for n,header in headers.items():
            t=INFRA_TASKS[n-1]
            r={"ok":True,"natural_stop":True,"visible_text":header+"\n\nExplanation."}
            self.assertEqual(grade(t,r),"incorrect",t["id"])
            self.assertEqual(normalized_grade(t,r),"pass",t["id"])

    def test_infra_does_not_search_for_correct_option(self):
        t=INFRA_TASKS[1]
        for text in ("**A**\n\nC is mentioned here.",
                     "**A. Inspect node allocatable memory and pod requests.**",
                     "I think C is right.", "**A or C**"):
            r={"ok":True,"natural_stop":True,"visible_text":text}
            self.assertEqual(normalized_grade(t,r),"incorrect")
        r={"ok":True,"natural_stop":True,"truncated":True,"visible_text":"**C**"}
        self.assertEqual(normalized_grade(t,r),"truncated")

    def test_context_and_infra(self):
        self.assertEqual(len(INFRA_TASKS),20)
        self.assertEqual(len(CONTEXT_TASKS),20)
        self.assertGreater(len(CONTEXT_TASKS[0]["prompt"]),10000)
        for task in INFRA_TASKS+CONTEXT_TASKS:
            self.assertEqual(grade(task,{"ok":True,"natural_stop":True,"visible_text":task["expected"]}),"pass")


def report():
    rows=[]
    for name,delay,wrong in [("fast",.1,1),("accurate",.3,0)]:
        tasks=[{"task_id":f"math-{i:02}","category":"math","outcome":"incorrect" if i==1 and wrong else "pass",
                "normalized_outcome":"incorrect" if i==1 and wrong else "pass","latency_s":delay,
                "failure_output":"not retained"} for i in range(1,21)]
        rows.append({"endpoint":name,"model":"m","max_tokens":512,"complete":True,
                     "summary":{"by_category":{"math":{"planned":20,"attempted":20}}},"tasks":tasks,
                     "base_url":"not retained"})
    return {"kind":"model_evaluation","created_at":"2026-01-01T00:00:00Z","suite":"core-v4",
            "task_ids":[t["task_id"] for t in rows[0]["tasks"]],"results":rows}


class HistoryTests(unittest.TestCase):
    def test_storage_dedup_and_privacy(self):
        with tempfile.TemporaryDirectory() as d:
            db=Path(d)/"history.sqlite"
            r=report()
            i=save_report(db,r)
            self.assertEqual(i,save_report(db,r))
            self.assertEqual(len(list_runs(db)),1)
            stored=get_run(db,i)
            self.assertNotIn("not retained",json.dumps(stored))
            self.assertIsNone(get_run(db,"missing"))
            status,runs=api_response(db,"/api/runs")
            self.assertEqual(status,200)
            self.assertEqual(runs[0]["id"],i)
            self.assertEqual(api_response(db,"/api/runs/"+i)[0],200)
            self.assertEqual(api_response(db,"/api/recommend?run="+i+"&category=math")[1]["selected"]["endpoint"],"accurate")

    def test_routing_gate_and_budget(self):
        r=report()
        self.assertEqual(recommend(r,"math")["selected"]["endpoint"],"accurate")
        self.assertEqual(recommend(r,"math",minimum_accuracy=.9)["selected"]["endpoint"],"fast")
        self.assertIsNone(recommend(r,"sql")["selected"])
        r["results"][0]["max_tokens"]=1024
        self.assertIsNone(recommend(r,"math",minimum_accuracy=.9)["selected"])
        r["results"][1]["tasks"][0]["task_id"]="math-99"
        self.assertIsNone(recommend(r,"math")["selected"])

    def test_explicit_dispatch(self):
        with tempfile.TemporaryDirectory() as d:
            db=Path(d)/"history.sqlite"
            i=save_report(db,report())
            ep={"name":"accurate","model":"m","max_tokens":512}
            with patch("primerbench.cli.load_config",return_value=[ep]),patch(
                    "primerbench.cli.preflight",return_value=None),patch(
                    "primerbench.cli.benchmark_request",return_value={"ok":True,"natural_stop":True,"visible_text":"4"}) as request:
                code=route_main(["--db",str(db),"--run",i,"--category","math","--config","mock.json","--prompt","2+2"])
            self.assertEqual(code,0)
            request.assert_called_once_with(ep,"2+2",512,120,capture_text=True)

    def test_api_validation(self):
        with tempfile.TemporaryDirectory() as d:
            db=Path(d)/"history.sqlite"
            with self.assertRaises(ValueError):
                api_response(db,"/api/runs/../../etc/passwd")
            self.assertEqual(api_response(db,"/api/unknown")[0],404)
            with self.assertRaisesRegex(ValueError,"two different experiment runs"):
                api_response(db,"/api/compare?baseline="+"a"*64+"&candidate="+"a"*64)
            self.assertIn("textContent",PAGE)
