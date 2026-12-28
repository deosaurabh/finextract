# Notebook 02 results: serving and evaluating the tuned model

Run on 2026-12-27 on one Kaggle T4 (driver 580.178.04) with vLLM 0.36.0, vllm-bnb-plugin 0.0.3 and torch 2.14.0.
Every model answered the same 150 human-reviewed gold headlines with the same prompt and was scored by
[metrics.py](../src/finextract/metrics.py). There were no request errors.

## Summary

- Fine-tuning raised micro F1 from 0.555 to 0.747. The hosted baseline, Gemini 3.5 Flash-Lite, scored 0.851.
- On a T4, fp16 served 15.93 requests/s with p95 under 1.5 s. 4-bit met that limit only at one request at a time (1.06 requests/s).
- 4-bit used 61% less weight memory and scored slightly higher, but the quality gap is not proven.
- At the assumed prices, one always-on T4 becomes cheaper than Gemini at about 1.15 million requests a month.

## Quality

| | Base fp16 | Tuned fp16 | Tuned 4-bit | Gemini 3.5 Flash-Lite |
|---|---|---|---|---|
| Schema valid | 89.3% | 99.3% | 100.0% | 100.0% |
| Micro F1 | 0.555 | 0.747 | 0.778 | 0.851 |
| Exact match (all five fields) | 15.3% | 40.7% | 46.7% | 59.3% |
| Company F1 | 0.759 | 0.718 | 0.791 | 0.933 |
| Ticker F1 | 0.429 | 0.784 | 0.800 | 0.966 |
| Event type F1 | 0.444 | 0.749 | 0.760 | 0.773 |
| Direction F1 | 0.606 | 0.783 | 0.800 | 0.853 |
| Amount F1 | 0.476 | 0.600 | 0.711 | 0.846 |

### Are the gaps real?

Headlines that only one of the two models got fully right, with an exact sign test, and a 95% paired bootstrap interval
for the micro F1 difference:

| Comparison | Only first right | Only second right | p-value | F1 difference |
|---|---|---|---|---|
| Tuned fp16 vs base | 44 | 6 | < 0.0001 | 0.146 to 0.239 |
| Tuned 4-bit vs tuned fp16 | 14 | 5 | 0.064 | 0.002 to 0.062 |
| Gemini vs tuned fp16 | 39 | 11 | 0.0001 | 0.062 to 0.149 |
| Gemini vs tuned 4-bit | 35 | 16 | 0.011 | 0.030 to 0.115 |

The 4-bit lead is borderline. One possible cause is that the LoRA layers were trained on a 4-bit base; this is untested.

### Where tuned fp16 goes wrong

| Field | Wrong (of 150) | Left empty | Different value | Invented |
|---|---|---|---|---|
| Company | 34 | 31 | 3 | 0 |
| Ticker | 15 | 14 | 1 | 0 |
| Amount | 20 | 9 | 8 | 3 |
| Event type | 38 | 1 | 37 | 0 |
| Direction | 33 | 1 | 32 | 0 |

The main weakness is leaving company and ticker empty. The single schema failure was an event type outside the allowed list.

## Speed

Requests per second, with p95 latency in brackets. The target is p95 of 1500 ms or less.

| Requests at once | Base fp16 | Tuned fp16 | Tuned 4-bit |
|---|---|---|---|
| 1 | 1.55 (747 ms) | 1.22 (1105 ms) | 1.06 (1113 ms) |
| 4 | 5.32 (824 ms) | 6.12 (749 ms) | 1.91 (2419 ms) |
| 8 | 9.04 (936 ms) | 10.52 (845 ms) | 1.91 (4869 ms) |
| 16 | 14.28 (1253 ms) | **15.93 (1156 ms)** | 3.15 (6025 ms) |
| 32 | 20.46 (1872 ms) | 23.26 (1695 ms) | 5.15 (7805 ms) |

Three repeats of tuned fp16 at one request at a time gave 1.75, 1.31 and 1.29 requests/s, so that level varies by
about 40% between rounds. The other levels were measured once.

## Memory

| | fp16 | 4-bit |
|---|---|---|
| Model weights | 2.97 GiB | 1.15 GiB |
| Space left for KV cache | 7.82 GiB | 9.65 GiB |

## Cost

Assumptions: T4 at $0.35 per hour, always on, peak traffic 3x the average; Gemini at $0.30 input and $2.50 output per
million tokens, 320 tokens in and 50 out per request. **Both prices are unverified.** The Gemini price is from a third-party
listing and differs from the placeholder in `configs/config.yaml` ($0.15 / $0.60).

| Requests per month | T4 fp16 | Gemini | Cheaper |
|---|---|---|---|
| 300,000 | $255 (1 GPU) | $66 | Gemini |
| 3,000,000 | $255 (1 GPU) | $664 | T4 |
| 30,000,000 | $766 (3 GPUs) | $6,640 | T4 |

## Limits

- With 150 headlines, small quality gaps are uncertain.
- Gold labels started from teacher drafts, so they lean towards the teacher.
- The speed test reuses headlines from the quality test with prefix caching on, so speed is slightly flattering.
- The quality runs sent 16 requests at once, so their latency is not comparable with Gemini's.
