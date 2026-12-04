"""Sample NVIDIA GPU telemetry locally; no agent, network listener or dependencies."""
import argparse
import csv
import json
import math
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

FIELDS = {
    "utilization.gpu": "utilization_pct",
    "memory.used": "memory_used_mib",
    "memory.total": "memory_total_mib",
    "power.draw": "power_w",
    "temperature.gpu": "temperature_c",
}


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def query(fields):
    cmd = ["nvidia-smi", "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=True)
    rows = list(csv.reader(result.stdout.splitlines(), skipinitialspace=True))
    if any(len(row) != len(fields) for row in rows):
        raise ValueError("Unexpected NVIDIA SMI CSV shape")
    return [[v.strip() for v in row] for row in rows]


def numeric(value):
    try:
        n = float(value)
        return n if math.isfinite(n) else None
    except (TypeError, ValueError):
        return None


def collect_gpus():
    try:
        rows = query(["index", "name", *FIELDS])
        return [{"index": int(row[0]), "name": row[1],
                 **{key: numeric(value) for key, value in zip(FIELDS.values(), row[2:])}}
                for row in rows]
    except (subprocess.CalledProcessError, ValueError):
        # Some integrated GPUs reject an entire query when one sensor is unsupported.
        rows = query(["index", "name"])
        gpus = {int(i): {"index": int(i), "name": name,
                         **{key: None for key in FIELDS.values()}} for i, name in rows}
        for field, key in FIELDS.items():
            try:
                for index, value in query(["index", field]):
                    if int(index) in gpus:
                        gpus[int(index)][key] = numeric(value)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError):
                continue
        return list(gpus.values())


def sample():
    timestamp = utcnow()
    try:
        gpus = collect_gpus()
        return {"at": timestamp, "gpus": gpus, "error": None if gpus else "no_gpus"}
    except FileNotFoundError:
        error = "nvidia_smi_not_found"
    except subprocess.TimeoutExpired:
        error = "nvidia_smi_timeout"
    except (subprocess.CalledProcessError, OSError, ValueError):
        error = "nvidia_smi_query_failed"
    return {"at": timestamp, "gpus": [], "error": error}


def collect(host_label, duration, interval, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {"schema_version": 1, "kind": "gpu_telemetry", "host_label": host_label,
              "started_at": utcnow(), "ended_at": None, "interval_s": interval,
              "samples": []}

    def save():
        tmp = output.with_suffix(output.suffix + ".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        tmp.replace(output)

    start = time.monotonic()
    try:
        while True:
            reading = sample()
            report["samples"].append(reading)
            save()
            if reading["error"] == "nvidia_smi_not_found":
                break
            elapsed = time.monotonic() - start
            if elapsed >= duration:
                break
            time.sleep(min(interval, duration - elapsed))
    except KeyboardInterrupt:
        pass
    finally:
        report["ended_at"] = utcnow()
        save()
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host-label", required=True, help="Non-sensitive alias, not a hostname or IP")
    parser.add_argument("--duration", type=float, default=120, help="Approximate seconds to collect")
    parser.add_argument("--interval", type=float, default=1, help="Seconds between polls")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if (not math.isfinite(args.duration) or not 0 < args.duration <= 86400
            or not math.isfinite(args.interval) or not 0.5 <= args.interval <= 300):
        parser.error("Duration must be 0–86400 seconds; interval 0.5–300 seconds")
    report = collect(args.host_label, args.duration, args.interval, args.output)
    errors = sum(bool(s["error"]) for s in report["samples"])
    print(f"Telemetry: {args.output}; {len(report['samples'])} polls, {errors} failed")
    return int(errors == len(report["samples"]) or errors > 0)


if __name__ == "__main__":
    raise SystemExit(main())
