"""Portable, offline HTML dashboard for PrimerBench schema 1 and 2."""
import argparse
import hashlib
import html
import json
import math
from datetime import datetime
from pathlib import Path
from statistics import mean

SHORT_PROMPT = "Explain Kubernetes in two sentences."
LONG_PROMPT = ("Write a detailed technical explanation of how Kubernetes schedules pods, "
               "manages networking, handles persistent storage, and recovers from node failures. "
               "Include practical examples and at least 500 words.")
KNOWN_WORKLOADS = {hashlib.sha256(p.encode()).hexdigest(): label for p, label in
                   [(SHORT_PROMPT, "Short output"), (LONG_PROMPT, "Long output")]}


def esc(value):
    return html.escape(str(value), quote=True)


def number(value):
    return value if type(value) in (float, int) and math.isfinite(value) else None


def fmt(value, digits=3):
    value = number(value)
    return "—" if value is None else f"{value:.{digits}f}"


def count(value):
    """Render integral counts consistently, including Prometheus floats."""
    if type(value) is float and math.isfinite(value) and value.is_integer():
        return str(int(value))
    return "—" if value is None else str(value)


def finish_counts(case):
    """Recover only evidence present in complete historical sample lists."""
    s = case["summary"]
    natural, truncated = s.get("natural_stops"), s.get("truncated")
    samples = case.get("samples")
    if isinstance(samples, list) and len(samples) == s["attempts"] and all(
            isinstance(x, dict) and "finish_reason" in x and "ok" in x for x in samples):
        if natural is None:
            natural = sum(x["ok"] is True and x["finish_reason"] == "stop" for x in samples)
        if truncated is None:
            truncated = sum(x["finish_reason"] == "length" and
                            (x["ok"] is True or x.get("error") == "no_visible_output")
                            for x in samples)
    return natural, truncated


def workload(case, report):
    settings = report.get("settings", {})
    digest = settings.get("prompt_sha256") or ""
    budget = case.get("max_tokens", settings.get("max_tokens"))
    label = settings.get("workload") or KNOWN_WORKLOADS.get(digest) or (
        f"Prompt {digest[:10]}" if digest else "Unlabeled workload")
    return f"{label} · max {budget if budget is not None else '?'} tokens" + (
        f" · {digest[:8]}" if digest else "")


def normalize(reports):
    rows, skipped = [], []
    for report in reports:
        for case in report["cases"]:
            s = case["summary"]
            natural, truncated = finish_counts(case)
            rows.append({"run": report.get("created_at", ""), "endpoint": case["endpoint"],
                         "model": case["model"], "workload": workload(case, report),
                         "concurrency": case["concurrency"], "attempts": s["attempts"],
                         "successes": s["successes"], "natural": natural, "truncated": truncated,
                         "ttft": number(s["ttft_s"]["median"]),
                         "p50": number(s["latency_s"]["median"]),
                         "p95": number(s["latency_s"]["p95"]),
                         "reasoning": number(s.get("first_reasoning_s", {}).get("median")),
                         "reasoning_tokens": number(s.get("reasoning_tokens", {}).get("median")),
                         "rps": number(s["requests_per_second"]),
                         "throughput": number(s["aggregate_output_tokens_per_second"]),
                         "stop": case.get("stop_reason") or "—",
                         "skipped": case.get("skipped_requests", 0)})
        for case in report.get("skipped_cases", []):
            skipped.append(f"{case['endpoint']} c={case['concurrency']}: {case['reason']}")
    return rows, skipped


def options(values):
    return '<option value="">All</option>' + "".join(
        f'<option value="{esc(v)}">{esc(v)}</option>' for v in sorted(set(values)))


def telemetry_html(reports):
    if not reports:
        return "<p>No telemetry supplied. Collect on a GPU host and pass --telemetry FILE.</p>"
    blocks = []
    metrics = [("utilization_pct", "GPU utilization", "%"), ("memory_used_mib", "Memory used", "MiB"),
               ("memory_total_mib", "Memory total", "MiB"), ("power_w", "Power", "W"),
               ("temperature_c", "Temperature", "°C")]
    for report in reports:
        groups = {}
        for sample in report.get("samples", []):
            for gpu in sample.get("gpus", []):
                groups.setdefault((gpu["index"], gpu["name"]), []).append(gpu)
        blocks.append(f"<h3>{esc(report.get('host_label', 'GPU host'))}</h3><p>"
                      f"{esc(report.get('started_at', ''))} – {esc(report.get('ended_at') or 'in progress')} UTC; "
                      f"{len(report.get('samples', []))} samples; "
                      f"{sum(bool(x.get('error')) for x in report.get('samples', []))} failed polls.</p>")
        for (index, name), samples in groups.items():
            blocks.append(f"<h4>GPU {esc(index)} · {esc(name)}</h4><div class='table'><table>"
                          "<thead><tr><th>Metric</th><th>Mean</th><th>Peak</th><th>Available samples</th></tr></thead><tbody>")
            for key, label, unit in metrics:
                values = [number(x.get(key)) for x in samples]
                values = [x for x in values if x is not None]
                blocks.append("<tr>" + "".join(f"<td>{esc(x)}</td>" for x in [
                    label + " (" + unit + ")", fmt(mean(values), 1) if values else "—",
                    fmt(max(values), 1) if values else "—", f"{len(values)}/{len(samples)}"]) + "</tr>")
            blocks.append("</tbody></table></div>")
    return "".join(blocks)


def engine_html(reports):
    rows = []
    def pct(x):
        return "—" if number(x) is None else f"{100*x:.1f}%"
    def gauge_pair(before, after, name, formatter=count):
        return f"{formatter(before.get(name))} → {formatter(after.get(name))}"
    for report in reports:
        for case in report["cases"]:
            m = case.get("engine_metrics")
            if m is None:
                continue
            b, a, d = m["before"], m["after"], m["deltas"]
            bv, av = b["values"], a["values"]
            backend = b.get("backend") or a.get("backend")
            if not backend:
                backend = "ninfer (legacy)" if bv or av else "unknown"
            sg = backend == "sglang"
            ambiguous = sorted(set(b.get("ambiguous", []) + a.get("ambiguous", [])))
            cells = [case["endpoint"], workload(case, report), case["concurrency"],
                     backend, m["status"], b.get("error") or a.get("error") or "—",
                     ", ".join(ambiguous) or "—",
                     count(bv.get("max_concurrency")),
                     count(d.get("prompt_tokens_total")),
                     count(d.get("generation_tokens_total")),
                     count(d.get("decode_tokens_total")),
                     count(d.get("cached_tokens_total") if sg else d.get("prompt_tokens_cached_total")),
                     pct(m.get("cache_ratio")), pct(m.get("draft_acceptance_ratio")),
                     count(d.get("spec_decode_fallback_steps_total")),
                     gauge_pair(bv, av, "num_running_reqs" if sg else "requests_running"),
                     gauge_pair(bv, av, "num_queue_reqs" if sg else "requests_waiting"),
                     gauge_pair(bv, av, "cache_hit_rate", pct) if sg else "—",
                     gauge_pair(bv, av, "token_usage", pct) if sg else "—",
                     gauge_pair(bv, av, "gen_throughput", lambda x: fmt(x, 2)) if sg else "—"]
            rows.append("<tr>" + "".join(f"<td>{esc(x)}</td>" for x in cells) + "</tr>")
    if not rows:
        return "<p>No engine snapshots supplied. Run a new benchmark with --engine-metrics.</p>"
    headers = ["Endpoint", "Workload", "Concurrency", "Backend", "Delta status", "Scrape error",
               "Ambiguous metrics", "Configured lanes", "Prompt tokens", "Generation tokens", "Decode tokens",
               "Cached tokens", "NInfer prompt cache ratio", "NInfer draft acceptance", "NInfer fallback steps",
               "Running before → after", "Queued before → after", "SGLang cache hit gauge before → after",
               "SGLang token pool usage before → after", "SGLang throughput gauge before → after (tok/s)"]
    return ("<p>SGLang monotonic counter deltas are provisional: server lifecycle identity is not verified. "
            "SGLang prompt/generation counters exclude explicitly nonstreaming series; cached tokens may cover both modes. "
            "Gauges are scrape-time values, not case averages or peaks. Token accounting differs by backend.</p>"
            "<div class='table'><table><thead><tr>" + "".join(
        f"<th>{esc(h)}</th>" for h in headers) + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>")



def write_html(reports, output, telemetry=None):
    rows, skipped = normalize(reports)
    cards = []
    table = []
    for r in rows:
        attrs = " ".join(f'data-{k}="{esc(r[k])}"' for k in
                         ("workload", "endpoint", "attempts", "successes", "concurrency"))
        name = f"{r['endpoint']} · c={r['concurrency']}"
        cards.append(f'<article class="case" {attrs}><header><strong>{esc(name)}</strong>'
                     f'<span class="muted">{esc(r["workload"])}</span></header>'
                     f'<div class="muted">{esc(r["model"])}</div>'
                     + "".join(
                         f'<div class="metric"><span>{label}</span><strong>{fmt(r[key], digits)} {unit if r[key] is not None else ""}</strong></div>'
                         f'<div class="track"><div class="bar {key}" data-value="{esc(r[key] if r[key] is not None else "")}"></div></div>'
                         for key, label, unit, digits in [
                             ("throughput", "Completion throughput", "tok/s", 2),
                             ("ttft", "First visible output", "s", 3),
                             ("p50", "Median latency", "s", 3)])
                     + f'<div class="footer">Visible: {r["successes"]}/{r["attempts"]} · '
                       f'Natural stops: {count(r["natural"])} · Truncated: {count(r["truncated"])}</div></article>')
        cells = [f'<time datetime="{esc(r["run"])}">{esc(r["run"])}</time>',
                 esc(r["endpoint"]), esc(r["model"]), esc(r["workload"]), esc(r["concurrency"]),
                 f'{r["successes"]}/{r["attempts"]}', count(r["natural"]), count(r["truncated"]),
                 fmt(r["ttft"]), fmt(r["reasoning"]), fmt(r["reasoning_tokens"], 1),
                 fmt(r["p50"]), fmt(r["p95"]), fmt(r["rps"]), fmt(r["throughput"], 2),
                 esc(r["stop"]), esc(r["skipped"])]
        table.append(f'<tr class="case-row" {attrs}>' + "".join(f"<td>{x}</td>" for x in cells) + "</tr>")
    headings = ["Run time", "Endpoint", "Model", "Workload", "Concurrency", "Visible success",
                "Natural stops", "Truncated", "Visible TTFT (s)", "Reasoning onset (s)",
                "Median reasoning tokens", "P50 latency (s)", "P95 latency (s)", "Requests/s",
                "Completion tok/s", "Circuit stop", "Skipped requests"]
    attempts = sum(r["attempts"] for r in rows)
    successes = sum(r["successes"] for r in rows)
    rate = f"{100*successes/attempts:.1f}%" if attempts else "—"
    page = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>PrimerBench dashboard</title>
<style>
:root{color-scheme:dark;--bg:#0b1423;--panel:#142337;--line:#2a4058;--muted:#a9bfd5;--blue:#7dd3fc}
*{box-sizing:border-box}body{font:15px system-ui,sans-serif;background:var(--bg);color:#e2e8f0;margin:0;padding:clamp(14px,3vw,38px)}
main{max-width:1600px;margin:auto}h1{color:var(--blue);font-size:clamp(26px,4vw,42px);margin:0}
h2{margin-top:30px}h3,h4{margin-bottom:8px}p,.muted{color:var(--muted);line-height:1.55}p{max-width:100ch}
.kpis,.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,260px),1fr));gap:14px}
.kpi,.case{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:18px}
.kpi b{display:block;font-size:30px;margin-top:6px}.filters{display:flex;gap:14px;flex-wrap:wrap;margin:20px 0}
label{display:flex;flex-direction:column;gap:5px;color:var(--muted);min-width:160px}
select{max-width:100%;padding:9px;border:1px solid var(--line);border-radius:6px;background:var(--panel);color:#e2e8f0}
header{display:flex;flex-direction:column;gap:5px;margin-bottom:6px}.metric{display:flex;justify-content:space-between;gap:10px;margin:14px 0 5px}
.track{height:9px;background:#263a51;border-radius:5px;overflow:hidden}.bar{height:100%;background:#38bdf8;width:0}
.bar.ttft{background:#a78bfa}.bar.p50{background:#94a3b8}.footer{color:var(--muted);margin-top:18px;font-size:13px}
.table{overflow:auto;border:1px solid var(--line);border-radius:10px}table{border-collapse:collapse;width:100%;background:var(--panel)}
td,th{text-align:left;padding:12px;border-bottom:1px solid var(--line);white-space:nowrap}th{background:#213a54}
[hidden]{display:none!important}a{color:var(--blue)}
</style></head><body><main><p>PRIMERLINX LAB / PERFORMANCE ENGINEERING</p>
<h1>PrimerBench dashboard</h1><p>Completion throughput includes server-reported reasoning tokens. A natural stop is not proof of answer quality. Compare like workloads; model and backend differences affect results.</p>
<div class="kpis">"""
    for label, value, key in [("Endpoints", len({r["endpoint"] for r in rows}), "endpoints"),
                              ("Measured requests", attempts, "attempts"),
                              ("Visible success", rate, "rate")]:
        page += f'<div class="kpi"><span class="muted">{label}</span><b id="{key}">{value}</b></div>'
    page += '</div><div class="filters"><label>Workload<select id="workload">'+options(r["workload"] for r in rows)
    page += '</select></label><label>Endpoint<select id="endpoint">'+options(r["endpoint"] for r in rows)
    page += '</select></label><label>Concurrency<select id="concurrency">'+options(str(r["concurrency"]) for r in rows)
    page += '</select></label></div><h2>Performance comparisons</h2><p>Bars are scaled separately by metric across the selected cases. Lower latency is better; higher throughput is better.</p><div class="cards">'+"".join(cards)+'</div>'
    page += '<h2>Detailed results</h2><div class="table"><table><thead><tr>'+''.join('<th>'+h+'</th>' for h in headings)+'</tr></thead><tbody>'+''.join(table)+'</tbody></table></div>'
    page += '<p>Historical finish counts are recovered when individual sample records support them. Missing timing or token metrics remain unknown.</p><h2>Skipped cases</h2>'
    page += '<ul>'+''.join('<li>'+esc(x)+'</li>' for x in skipped)+'</ul>' if skipped else '<p>No skipped cases recorded.</p>'
    page += '<h2>Inference engine metrics</h2><p>Unfiltered server-wide counter changes during measured case windows. Other clients may contribute. Restarted or reset counters are not compared. These are not physical GPU sensors.</p>'+engine_html(reports)
    page += '<h2>GPU telemetry</h2><p>Separate host sampling windows; these summaries are not automatically attributed to individual inference cases. Unsupported sensors are shown as unknown.</p>'+telemetry_html(telemetry or [])
    page += """</main><script>
const keys=['workload','endpoint','concurrency'];
const cards=[...document.querySelectorAll('.case')];
const rows=[...document.querySelectorAll('.case-row')];
function refresh(){
 const visible=cards.filter(e=>keys.every(k=>!document.getElementById(k).value||document.getElementById(k).value===e.dataset[k]));
 [...cards,...rows].forEach(e=>e.hidden=!keys.every(k=>!document.getElementById(k).value||document.getElementById(k).value===e.dataset[k]));
 const attempts=visible.reduce((a,e)=>a+Number(e.dataset.attempts),0), successes=visible.reduce((a,e)=>a+Number(e.dataset.successes),0);
 document.getElementById('endpoints').textContent=new Set(visible.map(e=>e.dataset.endpoint)).size;
 document.getElementById('attempts').textContent=attempts;
 document.getElementById('rate').textContent=attempts?(100*successes/attempts).toFixed(1)+'%':'—';
 ['throughput','ttft','p50'].forEach(key=>{
 const bars=visible.map(e=>e.querySelector('.bar.'+key));
 const max=Math.max(0,...bars.map(b=>Number(b.dataset.value)||0));
 bars.forEach(b=>b.style.width=(max?Math.max(0,Number(b.dataset.value)||0)/max*100:0)+'%');
 });
}
keys.forEach(k=>document.getElementById(k).addEventListener('change',refresh));
document.querySelectorAll('time').forEach(e=>{const d=new Date(e.dateTime);if(!isNaN(d)){e.title=e.dateTime;e.textContent=d.toLocaleString();}});
refresh();
</script></body></html>"""
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+")
    parser.add_argument("--telemetry", nargs="+", default=[], help="Local GPU telemetry JSON files")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if Path(args.output).resolve() in [Path(p).resolve() for p in args.reports + args.telemetry]:
        parser.error("Output cannot overwrite an input report")
    write_html([json.loads(Path(p).read_text()) for p in args.reports], args.output,
               [json.loads(Path(p).read_text()) for p in args.telemetry])
    print(f"HTML: {args.output}")


if __name__ == "__main__":
    main()
