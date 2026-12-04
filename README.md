# PrimerBench

**Repeatable streaming LLM inference benchmarks for heterogeneous AI infrastructure.**

PrimerBench is a Primerlinx Lab project for comparing OpenAI-compatible model servers under controlled workloads. The initial target is local GPU inference, including NInfer and vLLM. Python 3.10+; no runtime dependencies.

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
  --concurrency 1 --warmup 0 --max-tokens 64 --output results/smoke.json
```

### Repeatable benchmark

```bash
python3 -m primerbench --config config.local.json --requests 20 \
  --concurrency 1 2 4 --warmup 2 --max-tokens 128 \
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

No hardware benchmark results are included yet. The mock tests validate the runner, not inference performance.
