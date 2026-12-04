"""Task registry and independent GSM8K JSONL adapter."""
import hashlib
import json
import re
from pathlib import Path
from .eval_tasks import TASKS
from .eval_expanded import EXPANDED_TASKS
from .eval_sql import SQL_TASKS
from .eval_advanced import EXTRA_TASKS

SUITES = {"core-v1": TASKS, "core-v2": EXPANDED_TASKS,
          "core-v3": EXPANDED_TASKS + SQL_TASKS,
          "core-v4": EXPANDED_TASKS + SQL_TASKS + EXTRA_TASKS}
GSM8K_SUITE = "gsm8k-number-v1"
GSM8K_TEST_SHA256 = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"


def fingerprint(value):
    """Canonical digest without retaining prompts, solutions or paths."""
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),
                                     ensure_ascii=True,allow_nan=False).encode()).hexdigest()


def load_gsm8k(path):
    path=Path(path)
    if path.stat().st_size>10_000_000:
        raise ValueError("Dataset too large")
    raw=path.read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    if digest!=GSM8K_TEST_SHA256:
        raise ValueError("GSM8K test dataset checksum does not match published original JSONL")
    rows=[]
    for i,line in enumerate(raw.decode("utf-8").splitlines(),1):
        item=json.loads(line)
        q,a=item["question"],item["answer"]
        if not isinstance(q,str) or not isinstance(a,str):
            raise ValueError("Invalid GSM8K record")
        final=a.rsplit("####",1)
        if len(final)!=2:
            raise ValueError("Missing GSM8K final answer")
        number=final[1].strip().replace(",","")
        if not re.fullmatch(r"-?[0-9]+(?:\.[0-9]+)?",number):
            raise ValueError("Unsupported GSM8K numeric answer")
        rows.append({"id":f"math-gsm8k-{i:04}","category":"math",
                     "prompt":q+"\nReturn only the final number, without units or commas.",
                     "expected":number,"grading":"decimal-v1"})
    if len(rows)!=1319:
        raise ValueError("Unexpected GSM8K test split size")
    return rows,digest
