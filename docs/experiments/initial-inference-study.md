# Initial inference study — December 3, 2026

User-observed measurements from PrimerBench 0.1.0. Raw reports remain private; the following is a manually transcribed summary, not a reproduced run.

## Short-output workload

Prompt: Explain Kubernetes in two sentences. Temperature 0, max_tokens 1024, 10 measured requests, 1 warmup, repeated identical prompt.

| Serving configuration | Concurrency | Success | Median visible TTFT (s) | Median latency (s) | P95 latency (s) | Requests/s | Reported completion tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 5090 / NInfer / huihui-ornith-35b | 1 | 10/10 | 0.443 | 0.541 | 0.545 | 1.844 | 475.68 |
| RTX 5090 / NInfer / huihui-qwen38-ablit | 1 | 10/10 | 0.134 | 0.877 | 0.880 | 1.140 | 51.31 |
| GB10 / SGLang / inkling-2-mini | 1 | 10/10 | 3.450 | 3.887 | 3.931 | 0.257 | 57.01 |
| GB10 / SGLang / inkling-2-mini | 2 | 10/10 | 3.997 | 4.508 | 4.512 | 0.444 | 104.23 |
| GB10 / SGLang / inkling-2-mini | 4 | 10/10 | 7.189 | 7.932 | 9.227 | 0.451 | 106.05 |

GB10 concurrency 2 increased aggregate reported completion throughput by 82.8% over concurrency 1, while median latency increased by 16.0%. Concurrency 4 added only 1.7% throughput over concurrency 2 and increased median latency by 75.9%. Concurrency 2 is a preliminary operating point for this specific workload, not a universal limit.

## Longer-output workload

Prompt: Write a detailed technical explanation of how Kubernetes schedules pods, manages networking, handles persistent storage, and recovers from node failures. Include practical examples and at least 500 words.

Temperature 0, max_tokens 2048, concurrency 1, 10 measured requests, 1 warmup.

| Configuration | Visible successes | Median visible TTFT (s) | Median latency (s) | P95 latency (s) | Reported completion tokens/s | Mean completion tokens | Finish reasons |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| RTX 5090 / Ornith | 10/10 | 1.623 | 4.302 | 4.319 | 475.84 | 2048 | 10 length |
| RTX 5090 / Qwen | 10/10 | 0.065 | 11.161 | 11.301 | 74.80 | 834 | 10 stop |

Ornith hit the configured generation limit on every request. Qwen reached a natural stopping condition on every request. Neither finish reason establishes factual correctness. Reported throughput includes reasoning and may reflect backend accounting and caching; these are not controlled hardware comparisons.

## Failure investigation

Initial concurrent NInfer tests produced stream errors and HTTP 503s. Subsequent health checks confirmed both engines were unavailable. After recovery, both passed concurrency 1. The exact root cause of engine failure is unconfirmed. Do not repeat concurrent NInfer loads until the cause and capacity are established.

GB10 was discovered to be running a different model and backend than the original configuration. A corrected model ID and larger token budget enabled successful inference; a nonstreaming example reported 167 reasoning tokens out of 222 completion tokens.

## Limitations

Small samples, repeated prompts and potentially cached prefixes. Backend versions, driver versions, quantization, GPU telemetry, and exact raw token accounting were not recorded here. P95 is the maximum for 10 samples with nearest-rank calculation. No quality scoring, independent replication or matched-model hardware comparison was performed. GB10 long-output results were not supplied.

## Engineering follow-up

Model discovery, conservative concurrency limits, health preflight, failure-aware scheduling, separate reasoning/visible timing, finish classification and offline reporting are addressed by the next development iteration. GPU telemetry, representative workload suites and task correctness evaluation remain open.


## Live engine-metrics validation — December 3, 2026

Follow-up using the new HTTP metrics adapter on both RTX 5090 endpoints. Prompt: "Write a detailed technical explanation of Kubernetes architecture." Ten measured requests per endpoint, concurrency 1, one warmup, max_tokens 2048. Results transcribed from the user's generated HTML report.

| Metric | Ornith / MTP | Qwen / no speculation |
| --- | ---: | ---: |
| Visible-output successes | 10/10 | 10/10 |
| Natural stops / truncations | 0 / 10 | 0 / 10 |
| Median visible TTFT (s) | 1.661 | 0.096 |
| Median latency (s) | 4.289 | 27.956 |
| P95 latency (s) | 4.306 | 28.066 |
| Reported completion tokens/s | 477.34 | 73.35 |
| Engine generation token delta | 20480 | 20480 |
| Engine decode token delta | 20470 | 20470 |
| Median reasoning tokens | 771 | 0 |
| Median first reasoning chunk (s) | 0.037 | unavailable |
| Prompt-cache ratio | 63.2% | 0.0% |
| Speculative draft acceptance | 73.1% | not applicable |
| Fallback steps | 10 | 0 |

Both counter comparisons returned status ok with no scrape errors. Engine generation totals are consistent with ten requests reaching the 2048-token cap, but both sources originate from the same backend and are not independent hardware measurements. Counter differences are server-wide. The different prompt from the earlier long-output experiment prevents treating this as an exact replication. Neither model naturally completed the follow-up workload. No correctness assessment was performed.

The user reported all 25 automated tests passing locally after the integer-count assertion fix. The interactive dashboard and live NInfer adapter have been exercised. Physical GPU telemetry and SGLang monitoring are not validated. Future work: deterministic quality evaluations and controlled workload suites before making routing recommendations.
