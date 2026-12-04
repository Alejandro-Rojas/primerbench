"""Offline HTML reports for PrimerBench schema 1 and 2 JSON files."""
import argparse
import html
import json
from pathlib import Path


def fmt(value, digits=3):
    return '—' if value is None else f'{value:.{digits}f}'


def write_html(reports, output):
    rows = []
    skipped = []
    for report in reports:
        for case in report['cases']:
            s = case['summary']
            cells = [report.get('created_at', ''), case['endpoint'], case['model'],
                     str(case['concurrency']), f"{s['successes']}/{s['attempts']}",
                     str(s.get('natural_stops', '—')), str(s.get('truncated', '—')),
                     fmt(s['ttft_s']['median']), fmt(s.get('first_reasoning_s', {}).get('median')),
                     fmt(s['latency_s']['p95']), fmt(s['requests_per_second']),
                     fmt(s['aggregate_output_tokens_per_second'], 2),
                     str(case.get('stop_reason') or '—')]
            rows.append('<tr>' + ''.join('<td>'+html.escape(str(c))+'</td>' for c in cells) + '</tr>')
        for case in report.get('skipped_cases', []):
            skipped.append(html.escape(f"{case['endpoint']} c={case['concurrency']}: {case['reason']}"))
    headings = ['UTC run', 'Endpoint', 'Model', 'Concurrency', 'Visible success', 'Natural stops',
                'Truncated', 'Visible TTFT (s)', 'Reasoning onset (s)', 'P95 latency (s)',
                'Requests/s', 'Completion tok/s', 'Circuit stop']
    page = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PrimerBench performance report</title><style>
body{font:15px system-ui,sans-serif;background:#101a2a;color:#e2e8f0;margin:0;padding:32px}main{max-width:1600px;margin:auto}
h1{color:#7dd3fc}p{line-height:1.6;color:#b8c8da}.table{overflow:auto}table{border-collapse:collapse;width:100%;background:#17263a}
td,th{text-align:left;padding:12px;border-bottom:1px solid #3b526a;white-space:nowrap}th{background:#213a54;color:#dbeafe}
</style><main><h1>PrimerBench | Performance report</h1>
<p>Completion throughput includes server-reported reasoning tokens. A natural stop does not establish answer accuracy. Older reports may lack finish classification.</p>
<div class="table"><table><thead><tr>"""
    page += ''.join('<th>'+h+'</th>' for h in headings) + '</tr></thead><tbody>'+''.join(rows)+'</tbody></table></div>'
    page += '<h2>Skipped cases</h2><ul>'+''.join('<li>'+x+'</li>' for x in skipped)+'</ul></main></html>'
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reports', nargs='+')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if Path(args.output).resolve() in [Path(p).resolve() for p in args.reports]:
        parser.error('Output cannot overwrite an input report')
    write_html([json.loads(Path(p).read_text()) for p in args.reports], args.output)
    print(f'HTML: {args.output}')


if __name__ == '__main__':
    main()
