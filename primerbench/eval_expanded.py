"""Versioned expanded suite: 20 tasks in each of four categories."""
from .eval_tasks import TASKS

def build():
    tasks = list(TASKS)
    def add(category, prompt, expected, **extra):
        n = 1 + sum(t["category"] == category for t in tasks)
        tasks.append({"id": f"{category}-{n:02}", "category": category,
                      "prompt": prompt, "expected": expected, **extra})
    # Ground truth computed independently of the model.
    for a,b,c in [(13,19,7),(48,17,23),(91,12,54),(27,34,18),(63,15,82)]:
        add("math", f"Return only the integer: {a} * {b} - {c}.", a*b-c)
    for total,percent in [(360,25),(480,15),(750,12),(920,5),(640,35)]:
        add("math", f"Return only the integer: {percent}% of {total}.", total*percent//100)
    for workers,rate,minutes,failed in [(4,12,8,13),(7,9,6,11),(3,32,5,17),
                                        (6,21,4,19),(9,11,3,8)]:
        add("math", f"{workers} workers each process {rate} jobs per minute for "
                    f"{minutes} minutes. {failed} jobs fail. Return only the integer "
                    "number of successful jobs.", workers*rate*minutes-failed)
    for i in range(1,6):
        add("json", f"Return only JSON: object with node equal to worker-{i}, "
                    f"replicas integer {i+1}, healthy boolean {'true' if i%2 else 'false'}.",
            {"node": f"worker-{i}", "replicas": i+1, "healthy": bool(i%2)})
        nums = [i*3+2, i, i*2+1]
        add("json", f"Return only a JSON array sorting these integers descending: {nums}.",
            sorted(nums, reverse=True))
        add("json", f"Return only JSON with key jobs: an array with two objects, "
                    f"first id integer {i} and status queued, second id integer {i+10} "
                    "and status done. Include no other keys.",
            {"jobs": [{"id":i,"status":"queued"},{"id":i+10,"status":"done"}]})
    for i in range(1,6):
        add("instruction", f"From 'node=worker-{i} state=running ticket=OPS-{321+i}', "
                           "return only the ticket value.", f"OPS-{321+i}")
        add("instruction", f"Return these identifiers in ascending lexicographic order, "
                           f"joined by | with no spaces: z-{i}, a-{i}, m-{i}.",
            f"a-{i}|m-{i}|z-{i}")
        add("instruction", f"Return exactly two lines. First line: TASK-{i}. "
                           "Second line: DONE. No extra punctuation or labels.", f"TASK-{i}\nDONE")
    # Synthetic read-only tools. Schemas are sent to the server; nothing is executed.
    tools = [
        {"type":"function","function":{"name":"get_health","description":"Read current health of a named service.",
         "parameters":{"type":"object","properties":{"service":{"type":"string"}},
                       "required":["service"],"additionalProperties":False}}},
        {"type":"function","function":{"name":"get_logs","description":"Retrieve recent log lines for a service.",
         "parameters":{"type":"object","properties":{"service":{"type":"string"},"lines":{"type":"integer"}},
                       "required":["service","lines"],"additionalProperties":False}}},
        {"type":"function","function":{"name":"lookup_host","description":"Look up an inventory host by alias.",
         "parameters":{"type":"object","properties":{"alias":{"type":"string"}},
                       "required":["alias"],"additionalProperties":False}}},
        {"type":"function","function":{"name":"get_metric","description":"Read a named metric for a host.",
         "parameters":{"type":"object","properties":{"host":{"type":"string"},"metric":{"type":"string"}},
                       "required":["host","metric"],"additionalProperties":False}}}
    ]
    for i, service in enumerate(["trino","netbox","grafana","scheduler","inference"],1):
        host = f"worker-{i}"
        for prompt,name,args in [
            (f"Check current health of {service}.", "get_health", {"service":service}),
            (f"Retrieve the last {i*10} log lines for {service}.", "get_logs", {"service":service,"lines":i*10}),
            (f"Find the inventory record for host {host}.", "lookup_host", {"alias":host}),
            (f"Read metric gpu_utilization for host {host}.", "get_metric", {"host":host,"metric":"gpu_utilization"})
        ]:
            add("tool", prompt + " Use exactly one supplied tool.", {"name":name,"arguments":args}, tools=tools)
    return tasks

EXPANDED_TASKS = build()
