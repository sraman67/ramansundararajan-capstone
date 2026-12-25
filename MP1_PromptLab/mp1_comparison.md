# MP1 Prompt Strategy Comparison

Results from Step 5: 10 job snippets evaluated with `gpt-4o-mini`; LLM judge: `gpt-4o`.

| Strategy | Accuracy (mean of 3) | Parse rate | Judge score (1–4) | Total cost (USD) | Median latency (s) |
|---|---:|---:|---:|---:|---:|
| Chain-of-thought | 2.7 | 1.0 | 3.8 | 0.001 | 4.891 |
| Few-shot | 3.0 | 1.0 | 4.0 | 0.001 | 2.053 |
| Self-verification | 2.9 | 1.0 | 4.0 | 0.000 | 2.143 |
| Structured | 2.8 | 1.0 | 3.9 | 0.000 | 2.236 |
| Zero-shot | 2.8 | 1.0 | 3.9 | 0.000 | 2.164 |

Few-shot had the highest extraction accuracy. Few-shot and self-verification tied on judge score, and all strategies had a 100% parse rate. Costs are rounded to three decimal places, so `0.000` does not mean the strategy was free.
