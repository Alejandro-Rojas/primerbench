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
- [x] Native SGLang engine metrics adapter (live validation pending)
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

The adapter reads an allowlist of NInfer scalar metrics and reports generation/decode token deltas, prompt cache ratio, speculative draft acceptance ratio, fallback steps, readiness and configured lanes. Counter comparisons require matching server start timestamps and nondecreasing counters; restarted or reset counters are not used to calculate ratios. Missing endpoints, missing metrics and zero denominators remain unavailable. Optional scrapes do not fail otherwise successful inference cases. Snapshots are taken outside the timed benchmark but can include concurrent work from other clients; these metrics cannot establish exclusive attribution to PrimerBench. No raw metric labels or endpoint addresses are saved by the adapter. SGLang is supported by the expanded adapter described below; live validation is pending. Physical GPU telemetry remains a separate optional collector. Keep the explicit concurrency cap conservative even if the server advertises more lanes.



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


### Expanded evaluation suite: core-v2

The original 15-task core-v1 remains the default. Select `--suite core-v2` for 80 tasks: 20 math, 20 JSON, 20 instruction following and 20 native tool selection/argument checks. The original tasks remain unchanged and the additional tasks are deterministic synthetic variants, not a standardized intelligence benchmark.

```bash
python3 -m primerbench.evaluate --config config.evaluation.local.json \
  --suite core-v2 --category tool --limit 4 --max-tokens 2048 \
  --output results/tool-smoke.json --html results/tool-smoke.html

python3 -m primerbench.evaluate --config config.evaluation.local.json \
  --suite core-v2 --max-tokens 2048 \
  --output results/evaluation-v2.json --html results/evaluation-v2.html
```

Tool evaluations use the native OpenAI-style nonstreaming tools request with auto tool selection. The grader expects exactly one function call, the correct function name, exact typed JSON arguments and a tool_calls finish reason. No tool is actually invoked; this measures tool selection, not execution or multi-step agent success. Some serving backends may require a model-specific tool parser; an HTTP error opens the existing circuit breaker. Tool calls that are absent or malformed do not pass. Nonstreaming tool tasks do not report TTFT; their end-to-end latency should not be treated as directly equivalent to streaming measurements.

By default generated responses are not saved. Add `--capture-failures` only when debugging synthetic tasks to include up to 4000 characters of failed visible responses or returned tool-call JSON in the local JSON report. This diagnostic content is untrusted and could contain sensitive data; do not commit or share it without inspection. The HTML omits the diagnostic content. Keep results in the ignored results/ directory.

Initial core-v1 experiment (three local endpoints, 15 tasks each, 2048-token budgets):

| Endpoint | Math | JSON | Instruction | Total | Median attempted latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 5090 Ornith | 5/5 | 3/5 | 5/5 | 13/15 | 0.157 s |
| RTX 5090 Qwen | 3/5 | 5/5 | 5/5 | 13/15 | 0.203 s |
| GB10 Inkling | 5/5 | 5/5 | 5/5 | 15/15 | 1.280 s |

All 45 tasks were attempted; 41 passed. Ornith had two format errors, Qwen two incorrect math answers. Source: user-generated core-v1 HTML report from December 3, 2026. The raw failed outputs were not retained. These are small-sample task-specific results, not general rankings. No core-v2 scores are available yet. Python execution, SQL execution, retrieval and multi-step agent evaluations are still future work.


### SGLang engine observability (GB10)

The same `--engine-metrics` flag now auto-detects SGLang's native root `/metrics` endpoint in addition to NInfer. See [SGLang production metrics](https://github.com/sgl-project/sglang/blob/main/docs/docs/references/production_metrics.mdx) for metric definitions. No SSH or additional monitoring stack is required when the endpoint is already enabled.

The adapter captures allowlisted prompt, generation and cached-token counters when exported, plus running/queued requests, token-pool usage, cache-hit rate and generation throughput gauges. It does not treat SGLang's cache-hit gauge as NInfer's measured-window counter ratio, or KV token-pool usage as GPU memory utilization. Gauges are before/after snapshots, not averages or peaks. Labeled series are accepted only when unambiguous; multiple label groups are omitted rather than blindly added. Series identity is compared using label hashes, not stored raw labels. Decreasing counters are rejected. SGLang deltas are marked `monotonic_epoch_unverified` because its multiprocess metrics export may not provide a reliable engine lifecycle timestamp; a reset followed by sufficient activity could escape detection. These provisional deltas and gauge values are server-wide.

```bash
python3 -m primerbench --config config.gb10.local.json \
  --requests 3 --concurrency 1 --warmup 1 --max-tokens 1024 \
  --engine-metrics --prompt "Explain Kubernetes in two sentences." \
  --output results/gb10-metrics-smoke.json --html results/gb10-metrics-smoke.html
```

Use matching workloads for performance comparison; older benchmark files cannot retroactively acquire engine metrics. Physical GPU sensors remain separate. Parser tests use synthetic Prometheus fixtures; the exact deployed SGLang version and live GB10 metric labels still need validation.


### Strict compliance versus normalized correctness

Evaluation reports now preserve the original strict outcome and also include a separate normalized outcome. Normalization version `markdown-wrapper-v1` accepts only a single enclosing Markdown bold wrapper around a canonical integer or a single enclosing fenced JSON block. It does not extract answers from prose, coerce JSON types, fix malformed JSON, or turn truncated or unsuccessful requests into passes. Tool and instruction grades are unchanged. Both scores use all planned tasks as the denominator. Historical reports without normalized outcomes display unknown rather than inventing a score. The evaluation JSON schema is now 2; generated output is still omitted unless explicitly captured for failures.

The benchmark CLI prints endpoint preflight, warmup, metric collection, and individual completed request progress to stderr by default. Progress includes request latency, per-request completion throughput (when usage is available), elapsed time and a rough remaining estimate for the current case only. It is not a continuous token-level progress display. Use `--quiet-progress` for the original case-summary-only behavior. Requests are still executed in bounded batches with the existing concurrency caps and circuit breaker; endpoints are still sequential to preserve the default experiment design.

```bash
python3 -m primerbench.evaluate --config config.evaluation.local.json \
  --suite core-v2 --category math json --capture-failures \
  --output results/dual-scoring.json --html results/dual-scoring.html
```


### Parallel endpoint benchmarking

Sequential mode remains the default. Opt in with `--parallel-endpoints 3` to test up to three distinct server origins simultaneously. Each endpoint retains its own bounded request batches, concurrency limit, warmup, metric snapshots and circuit breaker. Checkpoints are serialized under a lock. Distinct addresses do not guarantee distinct physical hardware: shared GPUs, CPUs and network links may affect measurements. Duplicate server origins are rejected in parallel mode, so thinking-on/off comparisons stay sequential.

```bash
python3 -m primerbench --config config.evaluation.local.json \
  --requests 3 --concurrency 1 --warmup 1 --max-tokens 512 \
  --parallel-endpoints 3 --engine-metrics \
  --prompt "Explain Kubernetes in two sentences." \
  --output results/parallel-smoke.json --html results/parallel-smoke.html
```

### SQL result evaluation (core-v3)

The new suite contains 100 tasks (the unchanged 80 core-v2 tasks plus 20 SQL tasks). Each generated query is evaluated on two synthetic in-memory SQLite fixtures representing clusters and query history. The grader compares typed result rows, preserving duplicates and enforcing order where requested. A correct equivalent query can pass without matching the reference SQL text. The execution policy denies writes, schema access outside the supplied tables, file attachment, extension loading, recursive CTEs and unapproved functions. SQL text size, row count and VM instruction count are bounded; SQLite connection limits are also set where the Python version exposes them. This is a constrained local evaluator, not a general-purpose security sandbox. Never point it at production data. No generated Python or native tool call is executed. SQL fenced in one Markdown block can pass normalized scoring but fails strict formatting. SQL correctness here measures SQLite semantics, not Trino dialect compatibility.

```bash
python3 -m primerbench.evaluate --config config.evaluation.local.json \
  --suite core-v3 --category sql --capture-failures \
  --output results/sql-v1.json --html results/sql-v1.html
```

### Historical experiment comparison

`python3 -m primerbench.compare BASELINE.json CANDIDATE.json --output results/comparison.json --html results/comparison.html` compares saved benchmark or evaluation JSON reports. Evaluation suites and ordered task IDs must match; performance prompts and principal workload settings must match. Cases are matched by endpoint (and concurrency for performance). Changed model/thinking settings and parallel mode are flagged, different token budgets or incomplete/failed cases are excluded, and normalized scores are compared only when both reports have the same normalization version. Deltas describe observations, not statistical significance. Missing or unmatched measurements remain unknown. No raw model outputs, private URLs or credentials are included in comparison reports.
