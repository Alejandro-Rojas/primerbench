# Reasoning configuration study: Qwen 27B

**Experiment date:** December 3, 2026 (Mountain time; report timestamps December 4 UTC).
**Status:** Initial controlled configuration comparison; larger-token-budget experiment pending.

## Question

Does enabling reasoning on the same local 27B model improve answer accuracy enough to justify the added latency?

## Method

- Model: `huihui-qwen38-ablit`, served through NInfer on an RTX 5090.
- Same model identifier, physical GPU, question order, zero-temperature request setting, and 2,048-token completion budget.
- The requested `enable_thinking` setting differs between two sequential endpoint configurations.
- Dataset: the first 100 questions of the original GSM8K test split, verified by the PrimerBench dataset adapter.
- Protocol: `gsm8k-number-v1`, zero-shot final-number response, exact numeric equality; normalized scoring permits an enclosing bold numeric answer.
- All 100 planned requests per configuration were attempted. The primary accuracy denominator is all planned questions, not only successful responses.

The two runs are observations of the deployed model and configuration, not an independently reproduced experiment. Exact model and engine revision hashes were not recorded in the supplied reports. The first 100 public test questions are not a random or private held-out sample.

## Results

| Metric | Thinking disabled | Thinking enabled |
|---|---:|---:|
| Planned and attempted | 100 | 100 |
| Strict passes | 35 | 95 |
| Normalized passes | 35 | 95 |
| Incorrect answers | 65 | 1 |
| Request errors | 0 | 4 |
| Formatting recoveries | 0 | 0 |
| Median end-to-end request latency | 0.138 s | 1.671 s |
| Completion token limit | 2048 | 2048 |

Thinking increased measured end-to-end task success by **60 percentage points** and median request latency by approximately **1.53 seconds (12.1x)**.

## Failure investigation

Four thinking-enabled requests ended at the completion-token limit without a visible response. Each reported 2,048 completion tokens, all classified by the server as reasoning tokens, a null visible TTFT, and finish reason `length`.

| Task ID | Completion tokens | Reasoning tokens | Finish reason | Observed outcome |
|---|---:|---:|---|---|
| math-gsm8k-0062 | 2048 | 2048 | length | no visible output |
| math-gsm8k-0086 | 2048 | 2048 | length | no visible output |
| math-gsm8k-0088 | 2048 | 2048 | length | no visible output |
| math-gsm8k-0094 | 2048 | 2048 | length | no visible output |
| math-gsm8k-0013 | 512 | 508 | stop | incorrect numeric answer |

Among the 96 requests without request errors, 95 passed (98.96%). This is a conditional diagnostic, **not** the benchmark score. The primary result remains 95/100. Usage counts are reported by the serving API, not independent physical measurements.

## Engineering decision

Prefer the thinking-enabled configuration for mathematical reasoning and evaluate larger completion budgets before applying a global configuration change. Retain a fast thinking-disabled configuration for lightweight structured tasks, subject to separate task-specific validation.

## Follow-up

1. Repeat the same 100 questions with a 4,096-token completion limit for thinking enabled, preserving the original run.
2. Report budget exhaustion separately from wrong answers without changing historical grading.
3. Measure repeated latency distributions and engine/GPU telemetry; verify the exact model and engine revisions.
4. Evaluate the complete 1,319-question split or a preregistered representative subset. Do not tune prompts or scoring against this test sample.

## Limitations

This study uses one model, one server configuration, one run per setting, and the initial ordered 100 public questions. Results do not establish general coding or agent reliability, full-dataset GSM8K accuracy, or an official score under another evaluation harness. The model may have encountered public test data during training. Larger token budgets may improve completion rates but are not guaranteed to improve answers. The original JSON reports and generated text remain private; this public case study records aggregate outcomes and non-sensitive diagnostic metadata only.
