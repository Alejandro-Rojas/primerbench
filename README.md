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
- [x] Mock-server unit/integration tests (8 passing locally)
- [x] GitHub Actions test workflow included (not yet run on GitHub)
- [ ] Validate against actual NInfer/vLLM deployments
- [ ] GPU utilization, memory and power telemetry
- [ ] Tool-call correctness and structured-output evaluation
- [ ] Repeated workload suites, reports and visualization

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

Alternatively use `--html results/report.html` during a benchmark. Do not publish raw reports without review. GPU telemetry and task correctness scoring remain future work.
