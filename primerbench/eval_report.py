"""Self-contained, offline evaluation leaderboard. No generated text is included in the HTML."""
import argparse
import html
import json
from pathlib import Path
from .diagnostics import failure_counts, failure_kind


def esc(value):
    return html.escape(str(value), quote=True)


def percent(value):
    return "—" if value is None else f"{100*value:.1f}%"


def write_html(report, output):
    rows = report["results"]
    categories = sorted({c for r in rows for c in r["summary"]["by_category"]})
    tasks = report["task_ids"]
    page = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PrimerBench | Model evaluation</title><style>
:root{color-scheme:dark}*{box-sizing:border-box}body{font:15px system-ui,sans-serif;background:#0b1423;color:#e2e8f0;margin:0;padding:clamp(16px,4vw,42px)}
main{max-width:1400px;margin:auto}h1{color:#7dd3fc;font-size:36px}p{color:#a9bfd5;line-height:1.6;max-width:100ch}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,260px),1fr));gap:16px}
.card{background:#142337;border:1px solid #2a4058;border-radius:12px;padding:20px}
.score{font-size:32px;font-weight:bold;margin:10px 0}.track{background:#263a51;border-radius:6px;height:12px;overflow:hidden}.fill{background:#38bdf8;height:100%}
.table{overflow:auto;border:1px solid #2a4058;border-radius:10px}table{border-collapse:collapse;background:#142337;width:100%}
td,th{padding:11px 14px;white-space:nowrap;text-align:left;border-bottom:1px solid #2a4058}th{background:#213a54}
.pass{color:#86efac}.fail{color:#fbbf24}.skip{color:#a9bfd5}
</style></head><body><main><p>PRIMERLINX LAB / MODEL EVALUATION</p><h1>Model evaluation leaderboard</h1>"""
    page += f"<p>Suite: {esc(report['suite'])} · {len(tasks)} tasks per endpoint · {esc(report['created_at'])}</p>"
    page += f"<p>Normalization policy: {esc(report.get('normalization', 'not recorded'))}</p>"
    page += ("<p>Strict pass rate uses all selected tasks as denominator, including skipped and failed requests. "
             "Normalized scoring uses the recorded versioned policy. It does not repair wrong answers. "
             "Version 4 also permits a single inline-code wrapper for Python and an explicit leading infrastructure choice; accompanying explanations are not scored. "
             "Historical reports without normalized scores show unknown. These diagnostic and public-dataset evaluations are not general intelligence benchmarks. "
             "Compare model settings and token budgets before interpreting rankings.</p><div class='cards'>")
    for r in sorted(rows, key=lambda r: r["summary"]["pass_rate"] or 0, reverse=True):
        s = r["summary"]
        rate = s["pass_rate"]
        width = 100 * rate if rate is not None else 0
        latency = s["median_latency_s"]
        page += (f"<article class='card'><strong>{esc(r['endpoint'])}</strong><p>{esc(r['model'])}</p>"
                 f"<div class='score'>{percent(rate)}</div><div class='track'><div class='fill' style='width:{width:.3f}%'></div></div>"
                 f"<p>Strict: {s['passed']}/{s['planned']} passed · {s['attempted']} attempted<br>"
                 f"Normalized: {percent(s.get('normalized_pass_rate'))}<br>"
                 f"Formatting-only recoveries: {esc(s.get('format_recovered', '—'))}<br>"
                 f"Budget: {esc(r['max_tokens'])} tokens · {'complete' if r.get('complete') else 'partial'}<br>"
                 f"Median attempted latency: {f'{latency:.3f} s' if latency is not None else '—'}</p></article>")
    page += "</div><h2>Category scores (strict / normalized)</h2><div class='table'><table><thead><tr><th>Endpoint</th>"
    page += "".join(f"<th>{esc(c)}</th>" for c in categories) + "<th>Overall</th></tr></thead><tbody>"
    for r in rows:
        s = r["summary"]
        page += f"<tr><td>{esc(r['endpoint'])}</td>"
        for c in categories:
            g = s["by_category"].get(c)
            page += (f"<td>{g['passed']}/{g['planned']} / {g.get('normalized_passed', '—')}"
                     f"{('/' + str(g['planned'])) if 'normalized_passed' in g else ''}</td>") if g else "<td>—</td>"
        page += (f"<td>{s['passed']}/{s['planned']} / {s.get('normalized_passed', '—')}"
                 f"{('/' + str(s['planned'])) if 'normalized_passed' in s else ''}</td></tr>")
    page += "</tbody></table></div><h2>Task outcomes</h2><div class='table'><table><thead><tr><th>Task</th>"
    page += "".join(f"<th>{esc(r['endpoint'])}</th>" for r in rows) + "</tr></thead><tbody>"
    indexes = [{t["task_id"]: t for t in r["tasks"]} for r in rows]
    for task in tasks:
        page += f"<tr><td>{esc(task)}</td>"
        for endpoint, index in zip(rows, indexes):
            row = index.get(task, {})
            outcome = row.get("outcome", "pending")
            normalized = row.get("normalized_outcome")
            cls = "pass" if outcome == "pass" else "skip" if outcome in ("skipped", "pending") else "fail"
            suffix = f" → {esc(normalized)}" if normalized is not None and normalized != outcome else ""
            kind = failure_kind(row, endpoint.get("max_tokens"))
            diagnostic = f" ({esc(kind)})" if kind and kind not in (outcome, "formatting_recovered") else ""
            page += f"<td class='{cls}'>{esc(outcome)}{suffix}{diagnostic}</td>"
        page += "</tr>"
    page += "</tbody></table></div><h2>Outcome counts</h2><div class='table'><table><thead><tr><th>Endpoint</th><th>Outcome</th><th>Count</th></tr></thead><tbody>"
    for r in rows:
        for outcome, count in sorted(r["summary"]["counts"].items()):
            page += f"<tr><td>{esc(r['endpoint'])}</td><td>{esc(outcome)}</td><td>{count}</td></tr>"
    page += "</tbody></table></div><h2>Failure diagnostics</h2><p>Derived from recorded outcomes, token counts and finish reasons. These categories do not change grades. Reasoning-budget exhaustion requires a length stop, no visible answer and reported reasoning tokens equal to the consumed completion budget.</p>"
    page += "<div class='table'><table><thead><tr><th>Endpoint</th><th>Diagnostic</th><th>Count</th></tr></thead><tbody>"
    for r in rows:
        counts = failure_counts(r["tasks"], r.get("max_tokens"))
        for kind, count in sorted(counts.items()):
            page += f"<tr><td>{esc(r['endpoint'])}</td><td>{esc(kind)}</td><td>{count}</td></tr>"
        if not counts:
            page += f"<tr><td>{esc(r['endpoint'])}</td><td>No recorded failures</td><td>0</td></tr>"
    page += "</tbody></table></div><p>This HTML contains task IDs, outcomes and timing/usage metadata. Generated SQL is evaluated only on isolated synthetic SQLite fixtures; Python expressions are interpreted by a bounded AST evaluator, not exec/eval. Other generated text and tool calls are not executed. Optional failure diagnostics may be present in the local JSON report.</p></main></body></html>"
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if Path(args.report).resolve() == Path(args.output).resolve():
        parser.error("Output cannot overwrite input")
    write_html(json.loads(Path(args.report).read_text()), args.output)


if __name__ == "__main__":
    main()
