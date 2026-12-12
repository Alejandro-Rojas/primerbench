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


### Discover models and run profiles

Set `"model": "auto"` for dynamic single-model endpoints. Explicit model IDs remain pinned and validated. Discovery queries only the configured `/v1/models` endpoints; it does not scan the network, send inference requests, change configs, or choose arbitrarily among multiple advertised models.

```bash
primerbench discover --config config.local.json
primerbench run --profile smoke --config config.local.json --database results/primerbench.sqlite3
primerbench run --profile quick --config config.local.json --engine-metrics --database results/primerbench.sqlite3
primerbench run --profile standard --config config.local.json
```

| Profile | Measured performance requests per endpoint | Warmups | Core-v4 evaluation tasks per endpoint |
| --- | ---: | ---: | ---: |
| smoke | 2 | 0 | 8 (one per category) |
| quick | 5 | 1 | 40 (five per category) |
| standard | 20 | 2 | 160 (all tasks) |

All profiles use sequential endpoints and concurrency one, with an additional performance preflight smoke request. They pin discovered IDs for both stages and revalidate those IDs before each stage. A failed discovery blocks the profile; a nonzero performance exit skips evaluation. Tool-call tests require compatible native tool parsing and may cause subsequent tasks to be skipped after a request error. Scores from different subsets are not equivalent. Model IDs do not prove model weights or serving settings are unchanged; avoid swapping deployments during runs. Update or omit stale operator-supplied revision metadata when using auto.

Each run creates a new private directory under `results/` (or `--output-dir`) containing discovery JSON and performance/evaluation JSON and HTML as stages complete. Optional history storage uses the existing database format. Configs are not modified. Token budgets default to 2048, subject to existing per-endpoint overrides. Discovery output includes advertised model IDs; review before sharing.

For a custom evaluation subset, use the existing evaluator with `--per-category`, for example:

```bash
primerbench-evaluate --config config.local.json --suite core-v4 --category sql python --per-category 5
```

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

All 45 tasks were attempted; 41 passed. Ornith had two format errors, Qwen two incorrect math answers. Source: user-generated core-v1 HTML report from December 3, 2026. The raw failed outputs were not retained. These are small-sample task-specific results, not general rankings. See the later suite and experiment-history sections for subsequent features. Multi-step agent evaluation remains future work.


### SGLang engine observability (GB10)

The same `--engine-metrics` flag now auto-detects SGLang's native root `/metrics` endpoint in addition to NInfer. See [SGLang production metrics](https://github.com/sgl-project/sglang/blob/main/docs/docs/references/production_metrics.mdx) for metric definitions. No SSH or additional monitoring stack is required when the endpoint is already enabled.

The adapter captures allowlisted prompt, generation and cached-token counters when exported, plus running/queued requests, token-pool usage, cache-hit rate and generation throughput gauges. It does not treat SGLang's cache-hit gauge as NInfer's measured-window counter ratio, or KV token-pool usage as GPU memory utilization. Gauges are before/after snapshots, not averages or peaks. Labeled series are accepted only when unambiguous; multiple label groups are omitted rather than blindly added. Series identity is compared using label hashes, not stored raw labels. Decreasing counters are rejected. SGLang deltas are marked `monotonic_epoch_unverified` because its multiprocess metrics export may not provide a reliable engine lifecycle timestamp; a reset followed by sufficient activity could escape detection. These provisional deltas and gauge values are server-wide.

```bash
python3 -m primerbench --config config.gb10.local.json \
  --requests 3 --concurrency 1 --warmup 1 --max-tokens 1024 \
  --engine-metrics --prompt "Explain Kubernetes in two sentences." \
  --output results/gb10-metrics-smoke.json --html results/gb10-metrics-smoke.html
```

Use matching workloads for performance comparison; older benchmark files cannot retroactively acquire engine metrics. Physical GPU sensors remain separate. Parser tests use synthetic Prometheus fixtures; deployed metric labels and lifecycle identity must be verified for each backend configuration.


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


### Core-v4 evaluation suite

The new suite preserves all 100 core-v3 tasks and adds 20 restricted Python-expression problems (three input/output examples per problem), 20 multiple-choice infrastructure diagnostic scenarios, and 20 synthetic inventory retrieval problems with 96 records each. The expression evaluator walks a bounded AST, permits only specified primitive operations and functions, and does not use eval, exec, imports, or attribute access. This is intentionally not a general-purpose Python sandbox or a full programming benchmark. Infrastructure tasks test selection of a diagnostic step, not autonomous remediation. Context tasks test exact retrieval at varied positions in a fixed-length synthetic document, not maximum supported context length or RAG performance.

```bash
python3 -m primerbench.evaluate --config config.evaluation.local.json \
  --suite core-v4 --category python infra context \
  --capture-failures --output results/advanced-v1.json \
  --html results/advanced-v1.html --database results/primerbench.sqlite3
```

### Persistent experiment history and local web application

Import trusted local benchmark/evaluation JSON or archive a new run with `--database results/primerbench.sqlite3` on either benchmark or evaluation CLI. Storage deduplicates identical sanitized metadata by SHA-256 and omits failure_output, visible_text, raw samples and endpoint URLs. It is intended for PrimerBench-generated trusted JSON, not arbitrary untrusted uploads. Original JSON and HTML reports remain unchanged; the database is a separate summary archive.

```bash
python3 -m primerbench.history import results/dual-scoring.json results/sql-v1.json
python3 -m primerbench.history list
python3 -m primerbench.web
# Open http://127.0.0.1:8765
```

The loopback-only web server provides read-only history, category/benchmark summaries, compatible-run comparisons and routing recommendations. No public binding, remote authentication, job submission, or deployment automation is included. The standard-library HTTP server is a local development service, not a production HTTP server.

### Evidence-based model selection

Choose one completed evaluation run, category, strict/normalized mode, minimum observed pass rate and minimum task count. The recommender selects the lowest median category-specific latency among eligible configurations with comparable token budgets; if evidence is insufficient it abstains. Results are descriptive and synthetic, not an SLA or guarantee. The caller supplies the category; automatic classification and live fallback routing remain future work.

```bash
python3 -m primerbench.routing --run RUN_ID --category sql --mode strict
# Explicit dispatch is optional; model, thinking setting and budget must match:
python3 -m primerbench.routing --run RUN_ID --category sql --mode strict \
  --config config.evaluation.local.json --prompt "Write a SQLite SELECT for counting rows in queries."
```

Dispatch only sends the prompt and returns visible text; generated SQL is not executed by the router. Native tool requests are recommendation-only in this CLI. The web interface does not dispatch requests.

### Release hardening and evaluation methodology

Before a stable release, freeze the task definitions, separate reusable datasets and scorers from CLI orchestration, consolidate request/result schemas and formatting helpers, add type checking and linting, and improve report migrations, benchmark metadata, failure recovery, and end-to-end tests. Preserve old suite IDs and score semantics. Add held-out tasks, repeated trials, token-length and context-length controls, workload/engine/model revision fingerprints, and comparisons against established evaluation and performance frameworks (e.g., Inspect AI, lm-evaluation-harness and GenAI-Perf). Current small synthetic suites are diagnostic probes, not an independently validated leaderboard.

### Normalization policy update (v4)

For selected Python or infrastructure tasks, new reports record `markdown-wrapper-v4`. Python accepts one enclosing single-backtick inline code span as well as the previous fenced code block; the recovered expression still goes through the same bounded AST interpreter and all input/output cases. Infrastructure accepts a standalone explicit A/B/C choice in the first paragraph (including bold formatting), or a letter followed by the exact matching supplied option text. Later explanation paragraphs are not evaluated. The extractor never searches explanations for the expected answer. Strict scores are unchanged; historical reports retain their original policy, and normalized scores across different policies are not directly comparable. Other task categories retain their previous scoring rules.


## Version 0.4.0

The transport, configuration, benchmark statistics, dataset registry, scorer and report contract now have separate modules while retaining the existing CLI and compatibility imports. See [architecture and release gates](docs/architecture.md). Core-v1 through core-v4 task definitions and prior scoring rules remain unchanged.

### Reproducible independent evaluation: GSM8K

The `gsm8k-number-v1` suite uses the original [OpenAI GSM8K test JSONL](https://github.com/openai/grade-school-math/tree/master/grade_school_math/data) (1,319 questions). It validates the published source SHA-256 before reading it. It sends questions only, asks for the final number, and compares numeric values with exact Decimal equality; a single bold numeric answer is accepted only in normalized scoring. This is PrimerBench's zero-shot numeric-output protocol, not an official lm-evaluation-harness score or a private held-out set. Public test questions may have appeared in model training. Do not tune the grader on the test answers.

```bash
mkdir -p results/datasets
curl -fL https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl \
  -o results/datasets/gsm8k-test.jsonl
python3 -m primerbench.evaluate --config config.evaluation.local.json \
  --suite gsm8k-number-v1 --dataset results/datasets/gsm8k-test.jsonl \
  --limit 20 --max-tokens 2048 \
  --output results/gsm8k-smoke.json --html results/gsm8k-smoke.html \
  --database results/primerbench.sqlite3
```

The first 20 questions are a deterministic smoke subset, not a representative full-test score. Omit `--limit` for the full split. Endpoint-specific max_tokens settings still override the CLI. New reports record canonical task fingerprints, source dataset hash (when applicable), tool/runtime provenance, optional operator-supplied `model_revision` and `engine_revision` strings, and benchmark experiment wall time. Older reports lack some fields; comparison reports warn where task fingerprints are unavailable.

### Measured reasoning configuration study

On the first 100 questions of GSM8K, enabling thinking on the same local Qwen 27B configuration raised strict end-to-end accuracy from 35% to 95%, while median latency increased from 0.138 s to 1.671 s. Four thinking-enabled requests exhausted their 2,048-token budget before returning a visible answer. See the [experiment methodology, measured results and limitations](docs/experiments/qwen-thinking-gsm8k.md).

### Developer validation

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m compileall -q primerbench tests
ruff check primerbench tests
mypy primerbench/contracts.py
python -m unittest discover -s tests -v
```

Ruff initially checks syntax and serious correctness errors; mypy is scoped to shared report contracts. Comprehensive style and type coverage is a follow-up rather than a claim of full repository compliance.

### Container CLI

```bash
docker build -t primerbench:0.4.0 .
docker run --rm primerbench:0.4.0 --help
docker run --rm --entrypoint python primerbench:0.4.0 -m primerbench.evaluate --help
```

For actual inference runs, mount a trusted local config read-only and a writable results directory, ensure the container can reach the configured endpoint addresses, and pass API keys through environment variables. The image runs as UID/GID 10001; ensure mounted output directory permissions allow that identity to write. Networking from Docker Desktop differs from native Linux, so verify endpoint connectivity first. The container is for CLI use; continue running the unauthenticated local dashboard directly on the host. Do not expose it on a public interface.

See the [changelog](CHANGELOG.md) for release scope and limitations,. A release tag follows successful final validation.


### Failure diagnostics and historical report rendering

The offline evaluation report and local history API derive failure categories from recorded outcomes, finish reasons, visible TTFT and token usage. These diagnostics do not alter strict or normalized grades. In particular, `reasoning_budget_exhausted` requires a length stop, no visible answer, and reported reasoning tokens equal to the entire consumed completion budget. If token usage is missing or insufficient to establish the cause, the report uses a less specific category. Other categories distinguish formatting recoveries, incorrect answers, token-limit truncation, protocol errors and transport/HTTP errors.

Regenerate an HTML report from existing local JSON without contacting an inference endpoint:

```bash
python3 -m primerbench.eval_report results/gsm8k-thinking-100.json \
  --output results/gsm8k-thinking-100-diagnostics.html
```

The local dashboard derives the same diagnostics from archived task metadata. The source JSON and SQLite history are unchanged; historical scores retain their original meaning.

### Private dashboard deployment

See [Security and private deployment](docs/security-and-deployment.md) for the trust model, release security checklist, and loopback-only VM deployment via SSH tunneling. The dashboard is a single-operator tool, not an authenticated public web service.
