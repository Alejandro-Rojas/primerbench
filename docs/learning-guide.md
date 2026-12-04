# PrimerBench engineering learning guide

Use this guide to study the code rather than memorize claims. Run experiments yourself, read the implementations, explain trade-offs, and write small tests. Development has been AI-assisted; be honest about that and distinguish your own decisions, implementation and validation from generated suggestions.

## Trace one evaluation

1. `evaluate.py:main` parses arguments, loads endpoints, selects tasks and creates a report.
2. `datasets.py:load_gsm8k` checks the raw file hash, parses JSONL, extracts the reference number and creates stable task IDs.
3. `evaluate.py:evaluate_endpoint` runs preflight and calls the client for each task.
4. `client.py:benchmark_request` posts an OpenAI-compatible streaming request, parses SSE events, and records visible TTFT, latency, usage and finish reason. Reference answers are not included in the request.
5. `scoring.py:grade` computes deterministic strict outcomes; `normalized_grade` applies only versioned permitted format normalization.
6. `evaluate.py:summarize` counts results over all selected tasks, including skipped tasks and request errors.
7. `contracts.py:atomic_json` checkpoints JSON via a temporary file and replace. This protects against partial writes, but repeatedly writing an expanding report has a scaling cost.
8. `history.py:save_report` archives selected metadata in SQLite; `eval_report.py` renders local HTML; `web.py` serves archived results.
9. `diagnostics.py:failure_kind` classifies evidence about failure causes without changing grades.

## Interview prompts

- What is the difference between an inference benchmark, an evaluation, and a unit test?
- Why measure visible TTFT separately from total latency and first reasoning token?
- Why does changing the token budget make a run a different experimental configuration?
- Why is a format-normalized pass not automatically equivalent to correct structured output for an agent?
- Why prefer a modular monolith over distributed services at the current scale?
- What is the difference between parallel requests to one endpoint and parallel independent endpoints? Why enforce caps?
- What failures cause the router to abstain? Why is an accuracy floor not sufficient on its own?
- What does a task fingerprint establish? What does it not establish about reproducibility?
- Why use a local SQLite archive? What changes when multiple workers need durable concurrent writes?

## Hands-on exercise

Read `primerbench/metrics.py` and its tests in `tests/test_bench.py`. Explain what happens when completion-token usage is missing, then write a new test using three sample latencies. Predict the median and nearest-rank p95 before running the test. Do not change the metric definitions just to make a test pass.

```bash
python -m unittest discover -s tests -p 'test_bench.py' -v
```

Next, read the dataset adapter and design a small JSONL dataset with input and expected fields. Consider what validation is needed for missing fields, duplicate identifiers, unknown scorer names and reproducible sampling. Implement a small loader and test it before integrating it into the runner.

## Evidence-based case study

Read [the Qwen reasoning configuration study](experiments/qwen-thinking-gsm8k.md). The first 100 public test questions showed 35% versus 95% strict success with thinking off versus on, at a 2,048-token budget. Median latency rose from 0.138 to 1.671 seconds. Four thinking-enabled requests spent their budget before visible output. This is a configuration comparison, not a general intelligence or full-dataset score. Explain how you would design the next controlled experiment and verify its limitations.

## Growth path

Keep the existing baseline stable. Introduce a typed task definition and configurable local JSONL/CSV adapter with a finite scorer registry, versioned protocols and tests. Then add controlled sampling, checkpoint/resume, incremental storage and optional external harness adapters. Preserve historical scores, avoid unnecessary services, and measure bottlenecks before changing architecture.
