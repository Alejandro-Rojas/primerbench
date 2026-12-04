"""Read-only local HTTP API and experiment dashboard. Bind to loopback only."""
import argparse
import base64
import hashlib
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit,parse_qs
from .history import DEFAULT_DB,list_runs,get_run
from .compare import compare_reports
from .routing import recommend
from .diagnostics import failure_counts

PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>PrimerBench | Experiment lab</title>
<style>
:root{color-scheme:dark}body{font:15px system-ui;background:#0b1423;color:#e2e8f0;margin:0;padding:clamp(14px,4vw,36px)}
main{max-width:1450px;margin:auto}h1{color:#7dd3fc;font-size:36px;margin:8px 0}p{color:#a9bfd5;line-height:1.6}
section{background:#142337;border:1px solid #2a4058;border-radius:12px;padding:20px;margin:18px 0;overflow:auto}
.controls{display:flex;gap:12px;flex-wrap:wrap;align-items:end}label{display:grid;gap:6px;color:#a9bfd5}
select,input,button{padding:10px;background:#0b1423;color:#e2e8f0;border:1px solid #48647d;border-radius:6px;max-width:100%}
button{cursor:pointer;background:#164e63}table{border-collapse:collapse;width:100%;margin-top:12px}
td,th{text-align:left;padding:10px;border-bottom:1px solid #2a4058;white-space:nowrap}th{background:#213a54}
 .overview{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:12px;margin:16px 0}.stat{border:1px solid #2a4058;border-radius:8px;padding:14px}.stat strong{display:block;font-size:26px;color:#7dd3fc}.stat span{color:#a9bfd5}.controls select{max-width:min(440px,74vw)}button:disabled{opacity:.5;cursor:not-allowed}button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid #7dd3fc;outline-offset:2px}pre{white-space:pre-wrap;overflow-wrap:anywhere}#status{min-height:20px;color:#fbbf24}
</style></head><body><main>
<p>PRIMERLINX LAB / EXPERIMENT HISTORY</p><h1>PrimerBench</h1>
<p>Explore saved performance and evaluation runs, compare compatible experiments and recommend tested model configurations. Read-only local dashboard.</p>
<p id="status" role="status"></p>
<section><h2>Experiment history</h2><div class="controls"><label>Filter<select id="filter"><option value="all">All experiments</option><option value="model_evaluation">Evaluations</option><option value="performance">Performance</option></select></label><button id="refresh">Refresh history</button></div><div id="overview" class="overview"></div><div id="history"></div></section>
<section><h2>Run details</h2><div class="controls"><label>Run<select id="run"></select></label><button id="details">View run</button></div><div id="detail"></div></section>
<section><h2>Compare experiments</h2><div class="controls"><label>Baseline<select id="baseline"></select></label><label>Candidate<select id="candidate"></select></label><button id="compare">Compare</button></div><div id="comparison"></div></section>
<section><h2>Model routing recommendations</h2><p>Uses the selected evaluation run; no automatic inference or dispatch.</p><div class="controls">
<label>Category<select id="category"><option>math</option><option>json</option><option>instruction</option><option>tool</option><option>sql</option><option>python</option><option>infra</option><option>context</option></select></label>
<label>Scoring<select id="mode"><option>strict</option><option>normalized</option></select></label>
<label>Minimum accuracy (%)<input id="accuracy" type="number" min="0" max="100" value="100"></label>
<label>Minimum tasks<input id="minimum" type="number" min="1" max="100000" value="20"></label><button id="route">Recommend</button></div><div id="routing"></div></section>
</main><script>
const el=id=>document.getElementById(id);
const make=(tag,value)=>{const x=document.createElement(tag);if(value!==undefined)x.textContent=String(value);return x;};
const fmt=x=>x===null||x===undefined?'—':typeof x==='number'?Number(x.toFixed(3)):x;
const pct=x=>x===null||x===undefined?'—':(100*x).toFixed(1)+'%';
const timeLabel=x=>{const d=new Date(x);return Number.isNaN(d.getTime())?x:d.toLocaleString();};
const kindLabel=k=>k==='model_evaluation'?'Evaluation':k==='performance'?'Performance':k;
const human=x=>String(x??'—').replaceAll('_',' ');
let historyRuns=[];
function updateControls(){el('details').disabled=!selected('run');el('compare').disabled=!selected('baseline')||!selected('candidate')||selected('baseline')===selected('candidate');el('route').disabled=historyRuns.find(r=>r.id===selected('run'))?.kind!=='model_evaluation';}
function renderHistory(){const runs=historyRuns.filter(r=>selected('filter')==='all'||r.kind===selected('filter'));const d=el('history'),o=el('overview');d.replaceChildren();o.replaceChildren();
 for(const [label,n] of [['Stored runs',historyRuns.length],['Evaluations',historyRuns.filter(r=>r.kind==='model_evaluation').length],['Performance',historyRuns.filter(r=>r.kind==='performance').length]]){const card=make('div');card.className='stat';card.append(make('strong',n),make('span',label));o.append(card);}
 if(runs.length)table(d,['Run ID','Local time','Type','Suite'],runs.map(r=>[r.id.slice(0,12),timeLabel(r.created_at),kindLabel(r.kind),r.suite||'—']));else d.append(make('p','No matching reports. Import saved JSON with primerbench.history.'));}
function table(target,heads,rows){const t=make('table'),h=make('tr');heads.forEach(x=>h.append(make('th',x)));t.append(h);
 rows.forEach(row=>{const r=make('tr');row.forEach(x=>r.append(make('td',fmt(x))));t.append(r);});target.append(t);}
async function api(path){const r=await fetch(path,{cache:'no-store'}),data=await r.json();if(!r.ok)throw Error(data.error||'Request failed');return data;}
function act(fn){return async()=>{el('status').textContent='';try{await fn();}catch(e){el('status').textContent=e.message;}};}
const selected=id=>el(id).value;
const params=o=>new URLSearchParams(o).toString();
async function refresh(){const runs=await api('/api/runs');historyRuns=runs;renderHistory();
 for(const id of ['run','baseline','candidate']){const s=el(id),old=s.value;s.replaceChildren();for(const r of runs){const o=make('option',timeLabel(r.created_at)+' | '+kindLabel(r.kind)+' | '+(r.suite||'')+' | '+r.id.slice(0,8));o.value=r.id;s.append(o);}if(runs.some(r=>r.id===old))s.value=old;else if(id==='candidate'&&runs.length>1)s.selectedIndex=1;}
 updateControls();}
el('filter').onchange=renderHistory;
for(const id of ['run','baseline','candidate'])el(id).onchange=updateControls;
el('refresh').onclick=act(refresh);
el('details').onclick=act(async()=>{const r=await api('/api/runs/'+selected('run')),d=el('detail');d.replaceChildren(make('p',timeLabel(r.created_at)+' | '+kindLabel(r.kind)+' | '+(r.suite||'')+' | '+(r.normalization||'')));
 if(r.kind==='model_evaluation'){table(d,['Endpoint','Model','Thinking','Token budget','Category','Strict','Normalized','Attempted'],r.results.flatMap(x=>Object.entries(x.summary.by_category||{}).map(([k,s])=>[x.endpoint,x.model,x.enable_thinking===true?'On':x.enable_thinking===false?'Off':'Not recorded',x.max_tokens,k,pct(s.pass_rate),pct(s.normalized_pass_rate),s.attempted+'/'+s.planned])));d.append(make('h3','Failure diagnostics'));table(d,['Endpoint','Diagnostic','Count'],r.results.flatMap(x=>Object.entries(x.failure_diagnostics||{}).map(([k,n])=>[x.endpoint,k,n])));}
 else{table(d,['Endpoint','Model','Concurrency','Success','Throughput tok/s','TTFT s','P50 s'],r.cases.map(x=>[x.endpoint,x.model,x.concurrency,x.summary.successes+'/'+x.summary.attempts,x.summary.aggregate_output_tokens_per_second,x.summary.ttft_s?.median,x.summary.latency_s?.median]));}});
el('compare').onclick=act(async()=>{const r=await api('/api/compare?'+params({baseline:selected('baseline'),candidate:selected('candidate')})),d=el('comparison');d.replaceChildren();r.warnings.forEach(w=>d.append(make('p',w)));for(const c of r.cases){d.append(make('h3',c.case.join(' / ')+' — '+c.status));if(c.metrics.length)table(d,['Metric','Before','After','Delta','Direction'],c.metrics.map(m=>[m.metric,m.before,m.after,m.delta,m.direction]));if(c.fixed_tasks?.length)d.append(make('p','Fixed: '+c.fixed_tasks.join(', ')));if(c.regressed_tasks?.length)d.append(make('p','Regressed: '+c.regressed_tasks.join(', ')));}});
el('route').onclick=act(async()=>{const r=await api('/api/recommend?'+params({run:selected('run'),category:selected('category'),mode:selected('mode'),accuracy:Number(el('accuracy').value)/100,minimum:el('minimum').value})),d=el('routing');d.replaceChildren(make('h3',r.selected?'Recommended: '+r.selected.endpoint:'No recommendation'),make('p',human(r.reason)));
 table(d,['Endpoint','Model','Accuracy','Tasks','Median latency (s)'],r.candidates.map(c=>[c.endpoint,c.model,pct(c.accuracy),c.tasks,c.median_latency_s]));
 if(r.excluded.length)table(d,['Excluded','Reason'],r.excluded.map(c=>[c.endpoint,human(c.reason)]));if(r.limitation)d.append(make('p',r.limitation));});
act(refresh)();
</script></body></html>"""

def content_security_policy():
    # Authorize only the exact embedded static script and stylesheet.
    def digest(tag):
        content = PAGE.split(f"<{tag}>", 1)[1].split(f"</{tag}>", 1)[0]
        return "'sha256-" + base64.b64encode(hashlib.sha256(content.encode("utf-8")).digest()).decode("ascii") + "'"
    return ("default-src 'none'; script-src " + digest("script") +
            "; style-src " + digest("style") +
            "; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


CSP = content_security_policy()


def api_response(db,path):
    url=urlsplit(path)
    params=parse_qs(url.query,max_num_fields=16)
    def one(key,default=None):
        return params.get(key,[default])[0]
    def load(run_id):
        if not run_id or not re.fullmatch(r"[a-f0-9]{64}",run_id):
            raise ValueError("Invalid run ID")
        r=get_run(db,run_id)
        if r is None:
            raise LookupError("Unknown run ID")
        return r
    if url.path=="/api/runs":
        return 200,list_runs(db)
    if url.path.startswith("/api/runs/"):
        r=load(url.path.removeprefix("/api/runs/"))
        if r.get("kind")=="model_evaluation":
            for endpoint in r["results"]:
                endpoint["failure_diagnostics"]=failure_counts(endpoint["tasks"],endpoint.get("max_tokens"))
        return 200,r
    if url.path=="/api/compare":
        if one("baseline") and one("baseline")==one("candidate"):
            raise ValueError("Select two different experiment runs")
        return 200,compare_reports(load(one("baseline")),load(one("candidate")))
    if url.path=="/api/recommend":
        if one("category") not in {"math","json","instruction","tool","sql","python","infra","context"}:
            raise ValueError("Unknown category")
        return 200,recommend(load(one("run")),one("category"),one("mode","strict"),
                             float(one("accuracy","1")),int(one("minimum","20")))
    return 404,{"error":"Not found"}


def handler(db,port):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            # Restrict Host and Origin to loopback; no CORS or writes.
            host=self.headers.get("Host","")
            if host not in {f"127.0.0.1:{port}",f"localhost:{port}"} or self.headers.get("Origin") not in (
                    None,f"http://127.0.0.1:{port}",f"http://localhost:{port}"):
                self.send_error(403)
                return
            if urlsplit(self.path).path=="/":
                status,body,ctype=200,PAGE.encode(),"text/html; charset=utf-8"
            else:
                try:
                    status,data=api_response(db,self.path)
                except LookupError as exc:
                    status,data=404,{"error":str(exc)}
                except (ValueError,TypeError,KeyError) as exc:
                    status,data=400,{"error":str(exc)}
                body=json.dumps(data,allow_nan=False).encode()
                ctype="application/json"
            self.send_response(status)
            self.send_header("Content-Type",ctype)
            self.send_header("Content-Length",str(len(body)))
            self.send_header("Cache-Control","no-store")
            self.send_header("X-Content-Type-Options","nosniff")
            self.send_header("Content-Security-Policy",CSP)
            self.send_header("Referrer-Policy","no-referrer")
            self.send_header("X-Frame-Options","DENY")
            self.end_headers()
            self.wfile.write(body)
    return Handler


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db",default=DEFAULT_DB)
    p.add_argument("--port",type=int,default=8765)
    args=p.parse_args(argv)
    if not 1024<=args.port<=65535:
        p.error("Port must be 1024–65535")
    server=ThreadingHTTPServer(("127.0.0.1",args.port),handler(args.db,args.port))
    print(f"PrimerBench: http://127.0.0.1:{args.port}",flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__=="__main__":
    main()
