"""Recommend a tested endpoint/configuration from one evaluation run.

No automatic classification, external requests, or model dispatch.
"""
import argparse
import json
import math
import statistics
from .history import DEFAULT_DB, get_run


def recommend(report,category,mode="strict",minimum_accuracy=1.0,minimum_tasks=20):
    if report.get("kind")!="model_evaluation":
        raise ValueError("Select an evaluation run")
    if mode not in ("strict","normalized") or not 0<=minimum_accuracy<=1 or minimum_tasks<1:
        raise ValueError("Invalid routing criteria")
    candidates=[]
    excluded=[]
    for result in report["results"]:
        name=result["endpoint"]
        rows=[t for t in result["tasks"] if t["category"]==category]
        summary=result["summary"].get("by_category",{}).get(category,{})
        field="outcome" if mode=="strict" else "normalized_outcome"
        if (not result.get("complete") or len(rows)<minimum_tasks or
            summary.get("planned")!=len(rows) or summary.get("attempted")!=len(rows) or
            any(t.get("outcome") in ("skipped","request_error") or field not in t for t in rows)):
            excluded.append({"endpoint":name,"reason":"insufficient_complete_evidence"})
            continue
        rate=sum(t[field]=="pass" for t in rows)/len(rows)
        lat=[t.get("latency_s") for t in rows]
        if any(type(v) not in (int,float) or not math.isfinite(v) or v<0 for v in lat):
            excluded.append({"endpoint":name,"reason":"missing_latency"})
            continue
        if rate<minimum_accuracy:
            excluded.append({"endpoint":name,"reason":"below_accuracy_floor","accuracy":rate})
            continue
        candidates.append({"endpoint":name,"model":result["model"],"enable_thinking":result.get("enable_thinking"),
                           "max_tokens":result.get("max_tokens"),"accuracy":rate,"tasks":len(rows),
                           "median_latency_s":statistics.median(lat)})
    # Same suite/category and budget required; do not select across unequal budgets.
    budgets={c["max_tokens"] for c in candidates}
    if len(budgets)>1 or (candidates and None in budgets):
        return {"category":category,"mode":mode,"minimum_accuracy":minimum_accuracy,"selected":None,
                "candidates":candidates,"excluded":excluded,"reason":"token_budgets_not_comparable"}
    candidates.sort(key=lambda c:(c["median_latency_s"],-c["accuracy"],c["endpoint"]))
    return {"category":category,"mode":mode,"minimum_accuracy":minimum_accuracy,
            "selected":candidates[0] if candidates else None,"candidates":candidates,"excluded":excluded,
            "reason":"fastest_eligible_tested_configuration" if candidates else "no_eligible_endpoint",
            "limitation":"Synthetic task evidence from one run, not a guarantee on unseen requests."}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db",default=DEFAULT_DB)
    p.add_argument("--run",required=True)
    p.add_argument("--category",required=True,choices=["math","json","instruction","tool","sql","python","infra","context"])
    p.add_argument("--mode",choices=["strict","normalized"],default="strict")
    p.add_argument("--min-accuracy",type=float,default=1.0)
    p.add_argument("--min-tasks",type=int,default=20)
    args=p.parse_args(argv)
    r=get_run(args.db,args.run)
    if r is None:
        p.error("Unknown run ID")
    try:
        result=recommend(r,args.category,args.mode,args.min_accuracy,args.min_tasks)
    except ValueError as exc:
        p.error(str(exc))
    print(json.dumps(result,indent=2,allow_nan=False))
    return int(result["selected"] is None)


if __name__=="__main__":
    raise SystemExit(main())
