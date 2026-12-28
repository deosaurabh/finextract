# FinExtract

This project fine-tunes a small open-weight model to extract structured facts from financial news. It serves the model on a free GPU, evaluates it against a hosted model, and computes the cost per 1,000 requests at 1×, 10× and 100× volume. Total cash cost: **$0**, with no credit card anywhere.

- **Governance mapping:** [docs/governance.md](docs/governance.md)

## The task

Input: a short financial news text. Output: JSON validated by [schema.py](src/finextract/schema.py).

```json
{"company": "Nvidia", "ticker": "NVDA", "event_type": "earnings", "direction": "positive", "amount": "$35.1B"}
```

`event_type` is one of 11 classes. `direction` is positive, negative or neutral. The headline metrics are schema validity, field-level micro F1 and exact match, all strict and deterministic.

## What is in the repo

| Area | Where |
|---|---|
| Fine-tuning open-weight models | QLoRA on Qwen2.5-1.5B ([kaggle/01](kaggle/01_finetune_qlora.ipynb)), compared with the untuned base and a hosted baseline on human-reviewed gold |
| Cost and performance engineering | vLLM fp16 vs 4-bit and a concurrency sweep ([bench.py](src/finextract/bench.py)); GPU vs API cost and break-even ([cost.py](src/finextract/cost.py)); confidence router ([router.py](src/finextract/router.py)) |
| Evaluation as infrastructure | One scorer for everything ([metrics.py](src/finextract/metrics.py)), a CI regression gate on every PR ([eval-gate.yml](.github/workflows/eval-gate.yml)), and an LLM judge with an audit trail ([judge.py](src/finextract/judge.py)) |
| Data readiness and governance | Dedupe and leakage control, a held-out gold set with a measured edit rate, and [governance.md](docs/governance.md) |

## Free accounts you need (no card)

Get keys from [Groq](https://console.groq.com) (teacher), [Google AI Studio](https://aistudio.google.com) (hosted baseline), [Hugging Face](https://huggingface.co/settings/tokens) (a write token), [Kaggle](https://www.kaggle.com) (GPU; verify your phone number) and GitHub. Copy `.env.example` to `.env` and fill it in.

## Runbook

```bash
pip install -e ".[data,dev]"          # laptop, CPU only
pytest -q                             # 13 unit tests

# Day 1: data and baseline
python -m finextract.data_prep pool
python -m finextract.data_prep label            # resumable; re-run after a rate limit
python -m finextract.data_prep split
python -m finextract.review_ui                  # you fix 150 labels in the browser; submit also writes eval/ci_set.jsonl
python -m finextract.data_prep push --repo YOUR_HF_USER/finextract-data
python -m finextract.run_eval --provider gemini --data data/gold.jsonl --out results/gemini.preds.jsonl --concurrency 1

# Day 2: on Kaggle, import kaggle/01_finetune_qlora.ipynb (GPU T4 x2, Internet on, secret HF_TOKEN)
# Day 3: on Kaggle, import kaggle/02_serve_and_bench.ipynb, then pull the results to your laptop:
hf download YOUR_HF_USER/finextract-data --repo-type dataset --include "results/*" --local-dir .
#   (older huggingface_hub: huggingface-cli download ...)
python -m finextract.report "results/*/*.metrics.json" results/gemini.metrics.json
python -m finextract.cost   --bench results/RUN/ft-fp16.bench.json --hosted-preds results/gemini.preds.jsonl --monthly-requests 300000
python -m finextract.router --local results/RUN/ft-fp16.preds.jsonl --hosted results/gemini.preds.jsonl --local-cost-per-1k <from cost.py>
python -m finextract.judge  --preds results/RUN/ft-fp16.preds.jsonl

# Day 4: push to a GitHub repo, then set repository variables GGUF_REPO and GGUF_FILE
```

If you edit the notebook sources in `kaggle/*.py`, regenerate the notebooks with `python tools/py2ipynb.py kaggle/*.py`.

## Results (runs in progress)

| run | schema valid | micro F1 | exact match | p95 ms (c=1) | req/s at SLO | $ per 1k at 300k/month |
|---|---|---|---|---|---|---|
| hosted baseline (Gemini 3.5 Flash-Lite) | 100.0% | 0.851 | 59.3% | 4405 | n/a | 0.22 |
| base 1.5B fp16 | 89.3% | 0.555 | 15.3% | 747 | 14.28 | 0.85 |
| tuned fp16 | 99.3% | 0.747 | 40.7% | 1105 | 15.93 | 0.85 |
| tuned 4-bit (bnb) | 100.0% | 0.778 | 46.7% | 1113 | 1.06 | 0.85 |
| tuned + router (τ = ) | | | | | | |

The SLO is p95 of 1500 ms or less. Hosted latency includes the internet round trip. Tuned fp16 p95 at c=1 ranged from 724 to 1105 ms over four rounds. Costs assume a T4 at $0.35/hour, always on, and Gemini at $0.30 / $2.50 per 1M tokens; both prices still need verifying, and the Gemini price differs from the placeholder in `configs/config.yaml`. At these prices, break-even is about 1.15 million requests a month. The router has not been run yet.

Significance checks, error analysis, memory and limits: [docs/notebook_02_results.md](docs/notebook_02_results.md).

Also record: teacher edit rate on gold, training minutes and peak GPU memory (from `run_card.json`), break-even volume, and judge flips with your hand-audit precision.

## Gotchas

- **T4 = Turing:** fp16 only, with no bf16 or FP8. If the newest vLLM refuses to start, pin an older release that supports compute capability 7.5, or use llama.cpp server. Every script talks to any OpenAI-compatible endpoint.
- **4-bit on a T4** saves memory but may be slower than fp16. That's a finding, not a failure.
- **vLLM pre-allocates KV cache:** nvidia-smi always looks ~85% full, so read weight memory from the vLLM log.
- **Free tiers:** the teacher labels at about 27 requests/minute and daily token caps apply, so labelling resumes where it stopped. Stop idle Kaggle sessions, because idle time burns quota.
- **Model IDs and prices** in [config.yaml](configs/config.yaml) are marked VERIFY. Check them before you quote a number.

## Honest limits

- This is a measured demo, not production experience at scale. 
- n = 150 gold examples gives wide confidence intervals.
- Gold labels started from teacher drafts, so they lean towards the teacher. 35 of 150 drafts were edited, but a fresh teacher run with the same prompt disagrees with gold on 41% of rows.
- The student learns to imitate the teacher. Gains should show up mainly as cost, latency and consistency.
