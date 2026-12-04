"""Versioned synthetic Python, infrastructure, and context retrieval tasks.

Python tasks use a deliberately small expression interpreter, not exec/eval.
"""
import ast
import operator
import re

# Only bounded primitive inputs and outputs are accepted.
def bounded(value):
    if type(value) is int and abs(value) <= 10**9:
        return value
    if type(value) is bool or value is None:
        return value
    if type(value) is str and len(value) <= 256:
        return value
    if type(value) in (list, tuple) and len(value) <= 64:
        return type(value)(bounded(x) for x in value)
    raise ValueError("value outside permitted domain")


BIN = {ast.Add:operator.add, ast.Sub:operator.sub, ast.Mult:operator.mul,
       ast.FloorDiv:operator.floordiv, ast.Mod:operator.mod}
CMP = {ast.Eq:operator.eq, ast.NotEq:operator.ne, ast.Lt:operator.lt,
       ast.LtE:operator.le, ast.Gt:operator.gt, ast.GtE:operator.ge}
FUN = {"len":len,"sum":sum,"min":min,"max":max,"sorted":sorted,"abs":abs,
       "all":all,"any":any}


def interpret(node, env):
    if isinstance(node,ast.Constant):
        return bounded(node.value)
    if isinstance(node,ast.Name) and node.id in env:
        return bounded(env[node.id])
    if isinstance(node,(ast.List,ast.Tuple)):
        values=[interpret(x,env) for x in node.elts]
        return bounded(values if isinstance(node,ast.List) else tuple(values))
    if isinstance(node,ast.BinOp) and type(node.op) in BIN:
        a,b=interpret(node.left,env),interpret(node.right,env)
        if isinstance(node.op,ast.Mult) and (type(a) is not int or type(b) is not int):
            raise ValueError("sequence multiplication disabled")
        return bounded(BIN[type(node.op)](a,b))
    if isinstance(node,ast.UnaryOp):
        v=interpret(node.operand,env)
        if isinstance(node.op,ast.Not):
            return not v
        if isinstance(node.op,ast.USub) and type(v) is int:
            return bounded(-v)
    if isinstance(node,ast.Compare):
        a=interpret(node.left,env)
        for op,child in zip(node.ops,node.comparators):
            b=interpret(child,env)
            if type(op) not in CMP:
                raise ValueError("unsupported comparison")
            if not CMP[type(op)](a,b):
                return False
            a=b
        return True
    if isinstance(node,ast.BoolOp) and isinstance(node.op,(ast.And,ast.Or)):
        for child in node.values:
            value=interpret(child,env)
            if isinstance(node.op,ast.And) and not value or isinstance(node.op,ast.Or) and value:
                return value
        return value
    if isinstance(node,ast.IfExp):
        return interpret(node.body if interpret(node.test,env) else node.orelse,env)
    if isinstance(node,ast.Subscript):
        value=interpret(node.value,env)
        if type(value) not in (str,list,tuple):
            raise ValueError("not a sequence")
        index=node.slice
        if isinstance(index,ast.Slice):
            parts=[interpret(x,env) if x is not None else None for x in (index.lower,index.upper,index.step)]
            if any(x is not None and type(x) is not int for x in parts):
                raise ValueError("invalid slice")
            return bounded(value[slice(*parts)])
        i=interpret(index,env)
        if type(i) is not int:
            raise ValueError("invalid index")
        return bounded(value[i])
    if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in FUN and not node.keywords:
        return bounded(FUN[node.func.id](*(interpret(x,env) for x in node.args)))
    raise ValueError("unsupported Python expression")


def grade_python(task,text):
    # Reject arbitrary code before parsing: single expression, no statements.
    if len(text)>1000:
        return "format_error"
    try:
        tree=ast.parse(text,mode="eval")
        if sum(1 for _ in ast.walk(tree))>100:
            return "format_error"
    except (SyntaxError,ValueError,RecursionError):
        return "format_error"
    for args,expected in task["cases"]:
        try:
            actual=interpret(tree.body,dict(zip(task["args"],args)))
        except (ValueError,TypeError,IndexError,ZeroDivisionError,OverflowError,RecursionError):
            return "python_error"
        if type(actual) is not type(expected) or actual!=expected:
            return "incorrect"
    return "pass"


def py(question,args,cases):
    return {"category":"python","prompt":"Return only one Python expression, no function definition, statements or Markdown. "
            "Variables: "+", ".join(args)+". Allowed: literals, arithmetic (+,-,*,//,%), comparisons, "
            "conditional expressions, boolean operators, indexing/slices, and len,sum,min,max,sorted,abs,all,any. "
            "No imports, attributes, comprehensions or other calls. "+question,
            "args":args,"cases":cases}


PYTHON_TASKS=[
 py("Return a plus b.",["a","b"],[([3,5],8),([-3,2],-1),([0,0],0)]),
 py("Return the absolute difference of a and b.",["a","b"],[([2,8],6),([9,1],8),([2,2],0)]),
 py("Return the larger of a and b.",["a","b"],[([2,8],8),([-3,-2],-2),([3,3],3)]),
 py("Return whether n is even.",["n"],[([2],True),([3],False),([-4],True)]),
 py("Return the remainder of n divided by 7.",["n"],[([15],1),([7],0),([6],6)]),
 py("Return the number of complete groups of size k in n.",["n","k"],[([15,4],3),([3,5],0),([12,3],4)]),
 py("Return the sum of the integer list xs.",["xs"],[([[1,2,3]],6),([[]],0),([[-3,2]],-1)]),
 py("Return the length of xs.",["xs"],[([[1,2,3]],3),([[]],0),([[1]],1)]),
 py("Return xs sorted ascending.",["xs"],[([[3,1,2]],[1,2,3]),([[2,2,1]],[1,2,2]),([[]],[])]),
 py("Return xs reversed as a list.",["xs"],[([[3,1,2]],[2,1,3]),([[1]],[1]),([[]],[])]),
 py("Return the first two elements of xs.",["xs"],[([[3,1,2]],[3,1]),([[1]],[1]),([[]],[])]),
 py("Return all elements of xs except the first.",["xs"],[([[3,1,2]],[1,2]),([[1]],[]),([[]],[])]),
 py("Return every second element of xs starting at index zero.",["xs"],[([[1,2,3,4]],[1,3]),([[5]],[5]),([[]],[])]),
 py("Return the first character of s, or an empty string if s is empty.",["s"],[(["abc"],"a"),([""],""),(["z"],"z")]),
 py("Return s reversed.",["s"],[(["abc"],"cba"),([""],""),(["abca"],"acba")]),
 py("Return a and b concatenated with a colon between them.",["a","b"],[(["x","y"],"x:y"),(["","z"],":z"),(["a",""],"a:")]),
 py("Return n clamped to the inclusive interval [0,100].",["n"],[([-2],0),([120],100),([42],42)]),
 py("Return whether a <= n <= b.",["a","n","b"],[([1,2,3],True),([1,4,3],False),([1,1,1],True)]),
 py("Return the maximum element of nonempty xs minus its minimum.",["xs"],[([[3,1,9]],8),([[-3,-1]],2),([[5]],0)]),
 py("Return the first element of xs after sorting ascending, or None for an empty list.",["xs"],[([[3,1,9]],1),([[]],None),([[-3,-1]],-3)])
]

# Single-best-answer synthetic troubleshooting scenarios. No real credentials,
# hosts, logs, or execution; distractor order rotates deterministically.
INFRA_CASES=[
 ("A service process is running but curl localhost:8080 returns connection refused.","Check listening sockets and configured bind port.","Increase storage capacity.","Rotate the TLS certificate."),
 ("A Kubernetes Pod is Pending with FailedScheduling: insufficient memory.","Inspect node allocatable memory and pod requests.","Delete the Service.","Change the DNS suffix."),
 ("A Pod is ImagePullBackOff and the event says unauthorized.","Check registry credentials and imagePullSecrets.","Increase CPU limits.","Restart the ingress controller."),
 ("A container repeatedly exits with OOMKilled.","Inspect memory usage and container memory limits.","Change the Service port.","Flush the DNS cache."),
 ("A Service has no endpoints; the pods are Ready but labels do not match the selector.","Correct the Service selector or pod labels.","Increase replicas without changing labels.","Replace the cluster certificate."),
 ("An HTTPS client reports certificate expired.","Inspect certificate expiry and renew the certificate.","Increase request timeout.","Change the application database."),
 ("A DNS lookup returns NXDOMAIN for an expected internal hostname.","Check the authoritative zone and record.","Increase GPU memory.","Restart the SQL scheduler."),
 ("A disk reports 100% inode usage but available bytes remain.","Find directories containing excessive numbers of files.","Add CPU cores.","Increase network bandwidth."),
 ("An HTTP endpoint returns 429 under burst traffic.","Inspect rate limiting and request concurrency.","Reformat the disk.","Disable DNS resolution."),
 ("A GitHub Actions deployment reports permission denied on a cloud role.","Inspect workload identity and role permissions.","Increase runner RAM.","Change the application font."),
 ("Trino returns access denied for a catalog operation.","Inspect the identity and catalog authorization policy.","Increase query memory first.","Delete all query history."),
 ("A distributed query is slow with one task processing most of the rows.","Inspect data skew and partition distribution.","Renew the server certificate.","Change client DNS."),
 ("Object storage requests return 403 after credentials changed.","Verify credential scope and storage policy.","Increase query parallelism.","Change the Grafana theme."),
 ("A Prometheus scrape target is down with connection refused.","Check exporter listener and target address.","Increase dashboard refresh rate.","Delete all alert rules."),
 ("SSH reports host key changed after a documented rebuild.","Verify the new host fingerprint through a trusted channel.","Disable host-key checking permanently.","Share the private key."),
 ("A Linux filesystem becomes read-only after I/O errors.","Inspect kernel logs and storage health; protect data first.","Increase HTTP concurrency.","Ignore errors and force writes."),
 ("An inference server returns 503 only at higher concurrency.","Inspect queue limits, resource use and admission control.","Add more requests immediately.","Delete model weights."),
 ("A GPU process fails with CUDA out of memory while loading a model.","Inspect free VRAM and model/cache memory requirements.","Change DNS server.","Increase HTTP headers."),
 ("A reverse proxy returns 502 while the upstream service is down.","Check upstream health and connectivity.","Increase browser cache.","Rotate unrelated API tokens."),
 ("A backup job reports permission denied on an NFS export.","Inspect export ACLs, client identity and mount permissions.","Restart all GPU jobs.","Increase DNS TTL.")
]
INFRA_TASKS=[]
for i,(scenario,correct,*wrong) in enumerate(INFRA_CASES,1):
    options=[correct]+wrong
    rotation=(i-1)%3
    options=options[rotation:]+options[:rotation]
    letters="ABC"
    INFRA_TASKS.append({"category":"infra","prompt":scenario+"\nChoose the best first diagnostic step. Return only A, B or C.\n"+
                        "\n".join(f"{l}. {o}" for l,o in zip(letters,options)),
                        "expected":letters[options.index(correct)],
                        "options":dict(zip(letters,options))})


CONTEXT_TASKS=[]
for i in range(20):
    # Deterministic unique keys and distractors; target spans varied positions.
    records=[f"Inventory record {j:03}: service=svc-{j:03}; zone=zone-{(j+i)%7}; "
             f"owner=team-{(j*3+i)%11}; verification=V{i:02}-{(j*137+19*i)%9973:04}; "
             "state=active; classification=synthetic lab record." for j in range(96)]
    target=(i*17+3)%96
    code=f"V{i:02}-{(target*137+19*i)%9973:04}"
    CONTEXT_TASKS.append({"category":"context","prompt":"Read the synthetic inventory below.\n"+
                          "\n".join(records)+f"\nReturn only the verification value for service svc-{target:03}.",
                          "expected":code})

EXTRA_TASKS=PYTHON_TASKS+INFRA_TASKS+CONTEXT_TASKS
for group in (PYTHON_TASKS,INFRA_TASKS,CONTEXT_TASKS):
    for i,task in enumerate(group,1):
        task["id"]=f"{task['category']}-{i:02}"
