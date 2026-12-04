"""Compare saved experiment JSON without mixing incompatible workloads."""
import argparse
import html
import json
import math
from pathlib import Path
from .contracts import atomic_json


def numeric(v):
    return v if type(v) in (int,float) and math.isfinite(v) else None


def difference(name, old, new, higher, percent_points=False):
    a,b = numeric(old),numeric(new)
    delta = b-a if a is not None and b is not None else None
    direction = "unknown" if delta is None else "unchanged" if delta == 0 else (
        "improved" if (delta > 0) == higher else "regressed")
    return {"metric":name,"before":a,"after":b,"delta":delta,
            "unit":"percentage_points" if percent_points else "native",
            "relative_change_pct":100*delta/a if delta is not None and a and not percent_points else None,
            "direction":direction}


def index_unique(rows, key):
    result = {}
    for row in rows:
        k = key(row)
        if k in result:
            raise ValueError("Duplicate experiment case identity")
        result[k] = row
    return result


def compare_reports(baseline, candidate):
    eval_mode = baseline.get("kind") == "model_evaluation"
    if eval_mode != (candidate.get("kind") == "model_evaluation"):
        raise ValueError("Cannot compare evaluation and performance reports")
    warnings = []
    if eval_mode:
        if baseline.get("suite") != candidate.get("suite") or baseline.get("task_ids") != candidate.get("task_ids"):
            raise ValueError("Evaluation suites and ordered task IDs must match")
        for field in ("task_sha256","dataset_sha256"):
            a_hash,b_hash=baseline.get(field),candidate.get(field)
            if a_hash and b_hash and a_hash!=b_hash:
                raise ValueError("Evaluation fingerprint differs: "+field)
            if field=="task_sha256" and not (a_hash and b_hash):
                warnings.append("One or both reports lack task fingerprints; task IDs alone cannot verify identical questions.")
        if baseline.get("temperature") != candidate.get("temperature"):
            raise ValueError("Evaluation temperature differs")
        key = lambda r: (r["endpoint"],)
        left,right = (index_unique(r["results"], key) for r in (baseline,candidate))
    else:
        a,b = baseline.get("settings",{}),candidate.get("settings",{})
        if not a.get("prompt_sha256") or a["prompt_sha256"] != b.get("prompt_sha256"):
            raise ValueError("Performance prompt hashes must match")
        for field in ("requests","warmup","temperature","timeout_s"):
            if a.get(field) != b.get(field):
                raise ValueError("Performance setting differs: "+field)
        if a.get("parallel_endpoints",1) != b.get("parallel_endpoints",1):
            warnings.append("Endpoint execution mode changed; deltas are configuration comparisons, not isolated regressions.")
        key = lambda r: (r["endpoint"],r["concurrency"])
        left,right = (index_unique(r["cases"],key) for r in (baseline,candidate))
    rows = []
    for k in sorted(left.keys() | right.keys()):
        if k not in left or k not in right:
            rows.append({"case":list(k),"status":"unmatched","metrics":[]})
            continue
        a,b = left[k],right[k]
        changes = [field for field in ("model","max_tokens","enable_thinking","model_revision","engine_revision") if a.get(field) != b.get(field)]
        row = {"case":list(k),"status":"configuration_changed" if changes else "matched",
               "changed_fields":changes,"metrics":[]}
        rows.append(row)
        if a.get("max_tokens") != b.get("max_tokens"):
            row["status"]="budget_mismatch"
            continue
        x,y = a["summary"],b["summary"]
        if eval_mode:
            if (not a.get("complete") or not b.get("complete") or
                x["attempted"] != x["planned"] or y["attempted"] != y["planned"] or
                x.get("counts",{}).get("request_error") or y.get("counts",{}).get("request_error")):
                row["status"]="incomplete_or_failed"
                continue
            row["metrics"].append(difference("strict_accuracy",100*x["pass_rate"],100*y["pass_rate"],True,True))
            nx,ny=x.get("normalized_pass_rate"),y.get("normalized_pass_rate")
            # Never fabricate a normalized score for historical strict-only results.
            if baseline.get("normalization")==candidate.get("normalization") and nx is not None and ny is not None:
                row["metrics"].append(difference("normalized_accuracy",100*nx,100*ny,True,True))
            row["metrics"].append(difference("median_latency_s",x.get("median_latency_s"),y.get("median_latency_s"),False))
            prev={t["task_id"]:t["outcome"] for t in a["tasks"]}
            curr={t["task_id"]:t["outcome"] for t in b["tasks"]}
            row["fixed_tasks"]=[t for t in prev if t in curr and prev[t]!="pass" and curr[t]=="pass"]
            row["regressed_tasks"]=[t for t in prev if t in curr and prev[t]=="pass" and curr[t]!="pass"]
        else:
            if (a.get("stop_reason") or b.get("stop_reason") or
                a.get("skipped_requests") or b.get("skipped_requests") or
                x.get("failures") or y.get("failures")):
                row["status"]="incomplete_or_failed"
                continue
            if x.get("truncated") != y.get("truncated"):
                row["status"]="completion_mix_changed"
                continue
            for label,field,higher in [
                ("completion_tok_s","aggregate_output_tokens_per_second",True),
                ("requests_per_s","requests_per_second",True)]:
                row["metrics"].append(difference(label,x.get(field),y.get(field),higher))
            for label,field,stat in [("visible_ttft_s","ttft_s","median"),("p50_latency_s","latency_s","median"),
                                     ("p95_latency_s","latency_s","p95")]:
                row["metrics"].append(difference(label,(x.get(field) or {}).get(stat),(y.get(field) or {}).get(stat),False))
    return {"kind":"experiment_comparison","comparison_type":"evaluation" if eval_mode else "performance",
            "baseline_at":baseline.get("created_at"),"candidate_at":candidate.get("created_at"),
            "warnings":warnings,"cases":rows}


def write_html(report,path):
    esc=lambda x: html.escape(str(x),quote=True)
    def fmt(x):
        return "—" if x is None else f"{x:.3f}"
    parts=["<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
           "<title>PrimerBench experiment comparison</title><style>body{font:15px system-ui;background:#0b1423;color:#e2e8f0;padding:28px}"
           "table{border-collapse:collapse;width:100%}td,th{padding:10px;text-align:left;border-bottom:1px solid #334155}"
           "th{background:#213a54}section{overflow:auto;margin-bottom:24px}h1{color:#7dd3fc}</style>"
           "<h1>Experiment comparison</h1>",
           f"<p>Baseline: {esc(report['baseline_at'])} · Candidate: {esc(report['candidate_at'])}</p>",
           "<p>Observed directional differences only; not statistical significance. Positive latency deltas mean slower responses. Accuracy changes are percentage points.</p>"]
    for w in report["warnings"]:
        parts.append(f"<p>{esc(w)}</p>")
    for case in report["cases"]:
        parts.append(f"<section><h2>{esc(' / '.join(map(str,case['case'])))}</h2><p>{esc(case['status'])} · changed: {esc(', '.join(case.get('changed_fields',[])) or 'none')}</p>")
        if case["metrics"]:
            parts.append("<table><tr><th>Metric</th><th>Before</th><th>After</th><th>Delta</th><th>Relative %</th><th>Direction</th></tr>")
            for m in case["metrics"]:
                parts.append("<tr>"+"".join(f"<td>{esc(v)}</td>" for v in [m["metric"],fmt(m["before"]),fmt(m["after"]),fmt(m["delta"]),fmt(m["relative_change_pct"]),m["direction"]])+"</tr>")
            parts.append("</table>")
        for field in ("fixed_tasks","regressed_tasks"):
            if case.get(field):
                parts.append(f"<p>{esc(field)}: {esc(', '.join(case[field]))}</p>")
        parts.append("</section>")
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text("".join(parts)+"</html>",encoding="utf-8")


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline")
    p.add_argument("candidate")
    p.add_argument("--output",default="results/comparison.json")
    p.add_argument("--html")
    args=p.parse_args(argv)
    inputs={Path(args.baseline).resolve(),Path(args.candidate).resolve()}
    outputs=[Path(args.output).resolve()]+([Path(args.html).resolve()] if args.html else [])
    if any(x in inputs for x in outputs) or len(set(outputs))!=len(outputs):
        p.error("Input and output paths must be distinct")
    try:
        report=compare_reports(json.loads(Path(args.baseline).read_text()),json.loads(Path(args.candidate).read_text()))
    except (OSError,ValueError,KeyError,TypeError) as exc:
        p.error(str(exc))
    path=Path(args.output)
    path.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(path,report)
    if args.html:
        write_html(report,args.html)
    for case in report["cases"]:
        print(" / ".join(map(str,case["case"])),case["status"])
        for m in case["metrics"]:
            print(" ",m["metric"],m["before"],"→",m["after"],m["direction"])
    return 0


if __name__=="__main__":
    raise SystemExit(main())
