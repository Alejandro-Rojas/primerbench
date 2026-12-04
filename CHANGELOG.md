# Changelog

## 0.4.0

### Added
- Deterministic core evaluation suites covering math, structured output, instructions, native tool selection, SQL, restricted Python expressions, infrastructure and context retrieval.
- Checksum-verified original GSM8K test dataset adapter and versioned numeric-answer scoring.
- Strict and normalized scoring, failure diagnostics, and opt-in local failure capture.
- Local SQLite experiment history, matched-run comparison, explicit evidence-based model recommendation and loopback dashboard.
- Native NInfer and SGLang metrics snapshots and bounded endpoint-parallel benchmarks.
- Task fingerprints, optional model/engine revision metadata and runtime provenance.
- Non-root Docker CLI packaging, CI for Python 3.10 and 3.12, scoped lint and type checks.
- Architecture, security, deployment and measured reasoning configuration study documentation.

### Changed
- Separated transport, configuration, metrics, datasets, scoring and report contracts from CLI orchestration.
- Preserved existing CLI entry points and historical score semantics.

### Limitations
- Single-operator local application, not a public or multi-tenant service.
- Custom diagnostic evaluations and independent dataset adapters are not official external leaderboard protocols.
- External dataset support is currently GSM8K-specific; configurable dataset definitions, wider type coverage, resumable execution and scalable persistence are future work.
- Parallel endpoint execution, model routing and hardware telemetry need broader real-system validation.
