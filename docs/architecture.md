# PrimerBench architecture

PrimerBench is a dependency-light local inference engineering and evaluation toolkit for OpenAI-compatible servers. Keep the custom core suites as diagnostic probes; independent evaluation datasets are tracked separately.

```mermaid
flowchart TD
  Config[Local endpoint config] --> CLI[Benchmark CLI]
  Config --> Eval[Evaluation CLI]
  D[Versioned task registry and GSM8K adapter] --> Eval
  CLI --> Client[Streaming transport and discovery]
  Eval --> Client
  Eval --> Tool[Nonstreaming tool selection]
  Client --> Endpoints[Independent inference endpoints]
  Tool --> Endpoints
  CLI --> Metrics[Native NInfer and SGLang snapshots]
  Eval --> Scoring[Deterministic scoring and normalization]
  Scoring --> SQL[Read-only synthetic SQLite fixtures]
  Scoring --> AST[Restricted Python expression interpreter]
  CLI --> JSON[Versioned JSON reports]
  Eval --> JSON
  JSON --> HTML[Offline reports]
  JSON --> History[Local SQLite metadata history]
  History --> API[Loopback-only read API]
  API --> UI[Browser dashboard]
  History --> Compare[Compatible-run comparison]
  History --> Router[Explicit category-based model selection]
  Router --> Client
```

## Module boundaries

| Module | Responsibility |
|---|---|
| client.py | HTTP transport, SSE, model discovery |
| config.py | Endpoint configuration validation |
| metrics.py | Benchmark statistics |
| cli.py | Benchmark orchestration and endpoint scheduling |
| datasets.py | Frozen task registry and independent dataset loading |
| scoring.py | Strict and normalized grading |
| evaluate.py | Evaluation orchestration and checkpointing |
| eval_sql.py / eval_advanced.py | Restricted result-based graders and synthetic tasks |
| contracts.py | Shared provenance, path validation, atomic report writing |
| engine_metrics.py | Native engine counter snapshots |
| history.py / compare.py | Summary storage and matched-run comparisons |
| routing.py | Evidence-based recommendations and optional explicit dispatch |
| web.py | Local read-only dashboard and API |

The public CLI and old report formats remain compatible. This is an incremental refactor rather than a breaking folder restructure.

## Trust boundaries

Config files and report imports are trusted local input. Keep credentials in environment variables, not URLs; store private config and results outside Git. Model text is untrusted: native tools are never executed, SQL is constrained to synthetic in-memory fixtures, Python is interpreted using an explicit bounded AST subset. This is not a general-purpose code sandbox. The web service is loopback-only and unauthenticated; do not expose it publicly. Container packaging covers CLI use, not remote web deployment.

## Reproducibility

Record task fingerprints, dataset checksums, prompt hashes, model/engine revisions (operator supplied), token budgets, thinking settings, concurrency, and software/runtime provenance. Endpoint name alone is not hardware identity. Run sequential baselines, compare parallel mode separately, report natural stops and truncation, and collect physical GPU telemetry separately. Prefer repeated trials, fixed workload and warmup/cache policy; report distributions and sample counts, not only averages. Total experiment wall time includes endpoint orchestration and checkpoints, but excludes final report rendering and history import.

## Release gate

- All existing and new tests pass locally and in CI.
- Run a short real benchmark, evaluation and history import against configured endpoints.
- Verify dashboard and routing on the local machine.
- Validate external dataset adapter against the checksum-pinned original test split.
- Review generated artifacts for private information; keep failure text local.
- Verify container image build and CLI smoke.
- Review open issues and PR diff, then merge/tag through normal GitHub review.

Do not interpret core-v4 or the GSM8K numeric-output adapter as independently certified leaderboard scores. The latter uses the original test dataset but PrimerBench's own zero-shot prompt and answer grading protocol.
