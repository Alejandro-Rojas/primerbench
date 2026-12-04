# PrimerBench

**Repeatable streaming LLM inference benchmarks for heterogeneous AI infrastructure.**

PrimerBench is a Primerlinx Lab project for comparing OpenAI-compatible model servers under controlled workloads. The initial target is local GPU inference, including NInfer, SGLang and vLLM-compatible APIs. Python 3.10+; no runtime dependencies.

## Quick start

```bash
python3 -m unittest discover -s tests -v
cp config.example.json config.local.json
```

Edit `config.local.json` to use your reachable API base URLs (including `/v1`) and exact model IDs. The example uses localhost ports 30003, 30005 and 8000; replace the host or forward ports if running remotely. Query each server's `/v1/models` endpoint to discover model IDs. Remove entries for endpoints that are not available.

If authentication is required, add `"api_key_env": "PRIMERBENCH_API_KEY"` to the endpoint and export the variable in your shell. Never put API keys in configuration files. Set `include_usage` to `false` for servers that reject `stream_options`; token-rate metrics will then be unavailable unless usage is sent anyway.

### Smoke test

```bash
python3 -m primerbench --config config.local.json --requests 2 \
  --concurrency 1 --warmup 0 --max-tokens 1024 --output results/smoke.json
```

### Repeatable benchmark

```bash
python3 -m primerbench --config config.local.json --requests 20 \
  --concurrency 1 --warmup 2 --max-tokens 1024 \
  --output results/baseline.json
```

Use concurrency 1 first on busy inference servers. Increase load only when authorized and capacity permits. Endpoints and concurrency cases are tested sequentially; requests within each case execute in a bounded thread pool. Warm-up requests are excluded from measurements (their results are not included in reports).

## Metrics

| Metric | Meaning |
| --- | --- |
| TTFT | Request start to first nonempty visible content chunk received by client; reasoning-only chunks are excluded. This is a proxy for first visible token, not exact server-side token timing. |
| End-to-end latency | Request start to completed stream/connection closure. |
| Output tokens per request second | Server-reported completion tokens divided by end-to-end request duration. Not decode-only throughput. |
| Aggregate output tokens per second | Sum of successful completion tokens divided by case wall time. Null if any successful request lacks usage. |
| Requests per second | Successful requests divided by case wall time. |
| Success rate | Successful requests / measured attempts. |
| p95 | Nearest-rank percentile of successful samples; report includes sample counts. |

Token counts may include reasoning tokens depending on server reporting. Failed samples are retained; successful samples alone contribute to latency percentiles. No token counts are guessed. HTTP, invalid/truncated stream, filtered output and missing visible output failures are separately labeled. The timeout is a socket-operation timeout, not a hard end-to-end deadline.

## Architecture

```mermaid
flowchart LR
    A[CLI and local config] --> B[Case scheduler]
    B --> C[Bounded request workers]
    C --> D[OpenAI-compatible SSE endpoint]
    D --> E[Timing and usage parser]
    E --> F[Case summary and JSON report]
```

## Benchmark methodology

For defensible comparisons, control model revision, quantization, context length, prompt, sampling, output limits, concurrency and warm-up. Record backend and driver versions, GPU configuration, memory behavior and unrelated workloads in your experiment notes. Different model architectures and outputs must not be treated as equivalent hardware benchmarks. Use repeat trials and longer, representative prompts in subsequent experiments; a single short repeated prompt can benefit from caching and is not a general performance characterization.

Raw results remain local by default. Reports omit endpoint URLs, API keys, raw prompts and generated text. They do include endpoint aliases, model IDs and the prompt hash: review before publishing. Choose non-sensitive aliases and public test prompts. Never commit private configs or results. The example config is only a template; the lab's actual internal addresses are not included.

## Status

- [x] Streaming HTTP/SSE client and visible-output timing
- [x] Concurrent request scheduling and JSON reports
- [x] 25 automated tests passed locally on the lab controller (v0.2)
- [x] GitHub Actions test workflow included (remote status not yet verified)
- [x] Initial NInfer and SGLang deployment experiments (see study)
- [ ] Matched-model hardware comparisons
- [x] Optional NVIDIA SMI telemetry collector (live sensor validation pending)
- [x] Native NInfer HTTP engine metrics (validated on both RTX 5090 endpoints)
- [ ] Native SGLang engine metrics
- [ ] Tool-call correctness and structured-output evaluation
- [x] Offline interactive HTML comparisons
- [ ] Representative workload suites and repeat trials

See [the initial measured inference study](docs/experiments/initial-inference-study.md). The mock tests validate the runner, not inference performance.

## Version 0.2 development: safe benchmarking and reports

- Set model to `auto` to discover a single advertised model; explicit IDs are validated before any load. A root health endpoint returning 404/405/501 is treated as unsupported, not unhealthy. Other HTTP failures block the endpoint.
- Each endpoint defaults to maximum concurrency 1. Set `max_concurrency` explicitly only after confirming capacity. A failed preflight or warmup skips further load; a fatal measured error stops new batches and higher concurrency cases. In-flight requests are not cancelled.
- Optional per-endpoint `max_tokens` overrides the CLI budget; optional `enable_thinking` passes chat template kwargs only for servers that support them. A smoke request precedes measured cases.
- Schema 2 retains visible-output success and separately records completed streams, natural stops, truncation, first reasoning chunk, first generated chunk and reported reasoning token counts. Non-reasoning counts are derived only when both counts are available; they are not necessarily visible tokens. A natural stop is not a correctness score.
- JSON checkpoints are saved after each case. A nonzero exit code indicates failed, skipped or non-natural-stop measured requests. Reports omit raw server errors, URLs, prompts and output text.

Generate HTML from old or new local reports:

```bash
python3 -m primerbench.report results/gb10-baseline.json results/5090-long-output.json --output results/comparison.html
```

Alternatively use `--html results/report.html` during a benchmark. Do not publish raw reports without review. Task correctness scoring remains future work.

### Interactive report and GPU telemetry

The offline dashboard filters cases by workload, endpoint and concurrency. It renders reported throughput, visible-answer TTFT, and median latency as comparable bars. Schema 1 reports recover finish counts when sample records support them; reasoning timestamps cannot be reconstructed. Timestamps are displayed in the browser's local timezone (UTC retained on hover). The workload filter groups known prompts or prompt hashes with generation budgets.

Run the optional collector **on an NVIDIA GPU host**, not on the Mac benchmark controller. It uses `nvidia-smi` and the Python standard library, and does not start a network service or modify the GPU configuration.

```bash
python3 -m primerbench.telemetry --host-label gpu-server --duration 180 \
  --interval 1 --output results/gpu-server-telemetry.json
````

Start the collector shortly before a benchmark and copy the JSON to the controller afterward. Ctrl-C finalizes a partial capture. Use a non-sensitive host alias. If an integrated GPU reports unsupported sensors (for example shared-memory readings), the corresponding values remain null. Samples are whole-device readings and may include other workloads. The collector checkpoints after each poll; a poll timeout or missing NVIDIA SMI is reported explicitly.

```bash
python3 -m primerbench.report results/gb10-baseline.json results/5090-long-output.json \
  --telemetry results/gpu-server-telemetry.json --output results/comparison.html
````

Telemetry is summarized per host/GPU over its collection window, not automatically attributed to individual requests. Use separate capture windows and record idle baselines, host clock synchronization, GPU/driver versions and concurrent workloads before drawing performance or efficiency conclusions. Live hardware validation is still required. The HTML report is local and self-contained; review model and host aliases before sharing.


### Native NInfer engine metrics (optional)

Enable `--engine-metrics` to capture HTTP `/metrics` snapshots immediately before and after each measured case, excluding smoke and warmup requests from the measured window. No SSH, GPU exporter, or Prometheus installation is needed for this adapter.

```bash
python3 -m primerbench --config config.local.json --requests 5 \
  --concurrency 1 --max-tokens 1024 --engine-metrics \
  --output results/engine-metrics.json --html results/engine-metrics.html
```

The adapter reads an allowlist of NInfer scalar metrics and reports generation/decode token deltas, prompt cache ratio, speculative draft acceptance ratio, fallback steps, readiness and configured lanes. Counter comparisons require matching server start timestamps and nondecreasing counters; restarted or reset counters are not used to calculate ratios. Missing endpoints, missing metrics and zero denominators remain unavailable. Optional scrapes do not fail otherwise successful inference cases. Snapshots are taken outside the timed benchmark but can include concurrent work from other clients; these metrics cannot establish exclusive attribution to PrimerBench. No raw metric labels or endpoint addresses are saved by the adapter. SGLang is not yet supported by this adapter. Physical GPU telemetry remains a separate optional collector. Keep the explicit concurrency cap conservative even if the server advertises more lanes.



## Version 0.3 development — deterministic model evaluation

The built-in `core-v1` suite contains 15 tasks: five arithmetic, five strict JSON, and five instruction-following tasks. The evaluator uses the existing streaming client, with bounded opt-in visible-text capture solely for grading. It does not execute generated code or tools and does not store generated text or reasoning content. JSON grading requires valid JSON, exact keys and values, matching types, and rejects duplicate keys; textual tasks ignore outer whitespace only. A response must reach a natural stop to receive a pass.

```bash
python3 -m primerbench.evaluate --config config.local.json --limit 1 \
  --max-tokens 2048 --output results/eval-smoke.json
python3 -m primerbench.evaluate --config config.local.json --max-tokens 2048 \
  --output results/evaluation.json --html results/evaluation.html
```

The evaluation runs endpoints and tasks sequentially, with model/health preflight and an error circuit breaker. The per-endpoint `max_tokens` setting overrides the CLI budget. Use equal budgets where appropriate, and record reasoning mode and backend/model revisions for fair comparisons. Checkpoint JSON includes pass counts, task outcomes, finish reasons, latency, completion and reasoning token counts when reported. Skipped tasks count against the planned-task pass rate; report attempted counts alongside scores. Wrong answers are valid experimental results, not CLI errors; request failures or skipped tasks return a nonzero exit status.

Regenerate an offline leaderboard from an existing evaluation:

```bash
python3 -m primerbench.eval_report results/evaluation.json --output results/evaluation.html
```

The initial suite is a small functional smoke suite, not a comprehensive measure of intelligence or a standardized benchmark. Scores include strict formatting, reasoning budget and endpoint availability effects. Do not rank unlike suites or incomplete runs as equivalent. No generated code execution, tool-calling evaluation, SQL execution, external judge or long-context suite has been added yet. Review local reports before publishing.
