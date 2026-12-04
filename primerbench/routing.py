"""Recommend a tested endpoint/configuration from one evaluation run.

No automatic classification. Dispatch is explicit and uses local config only.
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
    expected_ids=[t for t in report["task_ids"] if t.startswith(category+"-")]
    candidates=[]
    excluded=[]
    for result in report["results"]:
        name=result["endpoint"]
        rows=[t for t in result["tasks"] if t["category"]==category]
        summary=result["summary"].get("by_category",{}).get(category,{})
        field="outcome" if mode=="strict" else "normalized_outcome"
        if (not result.get("complete") or len(rows)<minimum_tasks or
            [t["task_id"] for t in rows]!=expected_ids or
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
                           "max_tokens":result.get("max_tokens"),"model_revision":result.get("model_revision"),
                           "engine_revision":result.get("engine_revision"),"accuracy":rate,"tasks":len(rows),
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
    p.add_argument("--config",help="Optional local endpoint config for explicit dispatch")
    p.add_argument("--prompt",help="Optional prompt to send to the selected tested endpoint")
    p.add_argument("--timeout",type=float,default=120)
    args=p.parse_args(argv)
    if (args.config is None)!=(args.prompt is None):
        p.error("--config and --prompt must be provided together for dispatch")
    if not math.isfinite(args.timeout) or args.timeout<=0:
        p.error("Invalid timeout")
    if args.prompt is not None and args.category=="tool":
        p.error("Tool dispatch requires explicit tool schemas; recommendation only")
    r=get_run(args.db,args.run)
    if r is None:
        p.error("Unknown run ID")
    try:
        result=recommend(r,args.category,args.mode,args.min_accuracy,args.min_tasks)
    except ValueError as exc:
        p.error(str(exc))
    if args.prompt is not None and result["selected"] is not None:
        from .cli import load_config, preflight, benchmark_request
        chosen=result["selected"]
        try:
            ep=next((e for e in load_config(args.config) if e["name"]==chosen["endpoint"]),None)
            if ep is None or ep["model"] not in (chosen["model"],"auto") or ep.get("enable_thinking")!=chosen["enable_thinking"]:
                raise ValueError("Local endpoint does not match evaluated model/thinking configuration")
            for field in ("model_revision","engine_revision"):
                if ep.get(field)!=chosen.get(field):
                    raise ValueError("Local endpoint revision differs from evaluation: "+field)
            if ep.get("max_tokens",chosen["max_tokens"])!=chosen["max_tokens"]:
                raise ValueError("Local token budget differs from evaluation")
            reason=preflight(ep,args.timeout)
            if reason or ep["model"]!=chosen["model"]:
                raise ValueError("Selected endpoint failed preflight or resolved to a different model")
            response=benchmark_request(ep,args.prompt,chosen["max_tokens"],args.timeout,capture_text=True)
        except (OSError,ValueError,TypeError,KeyError) as exc:
            p.error(str(exc))
        result["dispatch"]={k:response.get(k) for k in ("ok","error","natural_stop","truncated","visible_text","latency_s")}
        print(json.dumps(result,indent=2,allow_nan=False))
        return int(not response.get("ok") or not response.get("natural_stop"))
    print(json.dumps(result,indent=2,allow_nan=False))
    return int(result["selected"] is None)


if __name__=="__main__":
    raise SystemExit(main())
