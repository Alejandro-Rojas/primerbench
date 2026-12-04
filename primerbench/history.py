"""Local SQLite experiment history; store only allowlisted report metadata."""
import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

DEFAULT_DB = "results/primerbench.sqlite3"
MAX_REPORT_BYTES = 32_000_000


def pick(source, keys):
    return {k:source[k] for k in keys if k in source}


def clean_report(report):
    common=pick(report,("schema_version","created_at","kind","suite","normalization","temperature","task_ids","task_sha256","dataset_sha256","experiment_wall_time_s"))
    if isinstance(report.get("provenance"),dict):
        common["provenance"]=pick(report["provenance"],("primerbench_version","python_version","operating_system","architecture"))
    if report.get("kind")=="model_evaluation":
        common["results"]=[]
        for row in report["results"]:
            item=pick(row,("endpoint","model","max_tokens","enable_thinking","model_revision","engine_revision","complete","stop_reason"))
            item["summary"]=pick(row["summary"],("planned","attempted","passed","pass_rate","normalized_passed",
                "normalized_pass_rate","format_recovered","median_latency_s","counts","normalized_counts","by_category"))
            item["tasks"]=[pick(t,("task_id","category","outcome","normalized_outcome","latency_s","ttft_s",
                "completion_tokens","reasoning_tokens","finish_reason","error")) for t in row["tasks"]]
            common["results"].append(item)
    elif "cases" in report and "settings" in report and report.get("kind")!="experiment_comparison":
        common["kind"]="performance"
        common["settings"]=pick(report["settings"],("requests","warmup","max_tokens","timeout_s","temperature",
            "parallel_endpoints","prompt_sha256","workload"))
        common["cases"]=[]
        for row in report["cases"]:
            item=pick(row,("endpoint","model","concurrency","max_tokens","enable_thinking","planned_requests",
                "skipped_requests","stop_reason","model_revision","engine_revision"))
            item["summary"]=pick(row["summary"],("attempts","successes","failures","natural_stops","truncated",
                "ttft_s","latency_s","first_reasoning_s","reasoning_tokens","requests_per_second",
                "aggregate_output_tokens_per_second","wall_time_s","error_counts"))
            common["cases"].append(item)
        common["skipped_cases"]=[pick(r,("endpoint","concurrency","reason","planned_requests")) for r in report.get("skipped_cases",[])]
    else:
        raise ValueError("Unsupported report; import benchmark or evaluation JSON")
    if not isinstance(common.get("created_at"),str):
        raise ValueError("Missing experiment timestamp")
    return common


def connect(path):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    conn=sqlite3.connect(path,timeout=10)
    conn.execute("CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, kind TEXT NOT NULL, created_at TEXT NOT NULL, report TEXT NOT NULL)")
    conn.execute("CREATE INDEX IF NOT EXISTS runs_created ON runs(created_at)")
    return conn


def save_report(path,report):
    clean=clean_report(report)
    data=json.dumps(clean,sort_keys=True,separators=(",",":"),allow_nan=False)
    if len(data.encode())>MAX_REPORT_BYTES:
        raise ValueError("Report exceeds storage limit")
    run_id=hashlib.sha256(data.encode()).hexdigest()
    with closing(connect(path)) as conn, conn:
        conn.execute("INSERT OR IGNORE INTO runs VALUES (?,?,?,?)",
                     (run_id,clean["kind"],clean["created_at"],data))
    return run_id


def list_runs(path,limit=100):
    with closing(connect(path)) as conn:
        return [{"id":i,"kind":k,"created_at":t,"suite":json.loads(r).get("suite")}
                for i,k,t,r in conn.execute("SELECT id,kind,created_at,report FROM runs ORDER BY created_at DESC,id LIMIT ?",
                                          (min(max(int(limit),1),1000),))]


def get_run(path,run_id):
    with closing(connect(path)) as conn:
        row=conn.execute("SELECT report FROM runs WHERE id=?",(run_id,)).fetchone()
    return json.loads(row[0]) if row else None


def import_file(path,source):
    source=Path(source)
    if source.stat().st_size>MAX_REPORT_BYTES:
        raise ValueError("Report too large")
    return save_report(path,json.loads(source.read_text()))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db",default=DEFAULT_DB)
    subs=parser.add_subparsers(dest="command",required=True)
    imp=subs.add_parser("import")
    imp.add_argument("files",nargs="+")
    ls=subs.add_parser("list")
    ls.add_argument("--limit",type=int,default=100)
    show=subs.add_parser("show")
    show.add_argument("id")
    args=parser.parse_args(argv)
    if args.command=="import":
        failures=0
        for path in args.files:
            try:
                print(import_file(args.db,path),path)
            except (ValueError,TypeError,KeyError,OSError,sqlite3.Error) as exc:
                print("Skipped:",path,str(exc))
                failures+=1
        return int(bool(failures))
    if args.command=="list":
        for run in list_runs(args.db,args.limit):
            print(run["id"],run["created_at"],run["kind"],run["suite"] or "")
    else:
        r=get_run(args.db,args.id)
        if r is None:
            parser.error("Unknown run ID")
        print(json.dumps(r,indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
