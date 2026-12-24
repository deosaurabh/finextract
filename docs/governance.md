# Governance mapping: FinExtract

This is a one-page answer to "how would you prove to the risk function that it works?". It maps what this project does, and what production would add, to common AI governance frameworks. It's a working summary, not legal advice. Check the source texts before quoting clauses.

## Use case and risk tier

- **Use:** extract company, ticker, event type, direction and amount from public financial news, to feed research and monitoring workflows. No decision about a natural person is made.
- **EU AI Act:** this is not an Annex III high-risk use. Credit scoring of individuals, by contrast, *is* high-risk. It is likely minimal risk, with transparency duties only if outputs are shown to people as AI-generated. **Re-tier if the use changes**, for example if outputs drive automated trading or client advice.
- **Model risk management (US banking, SR 11-7 / OCC 2011-12):** treat it as a model. It goes in the inventory with an owner and a tier based on materiality, and the same validation and monitoring expectations now extend to generative and agentic systems.

## NIST AI RMF (Govern, Map, Measure, Manage)

| Function | What this project does | What production adds |
|---|---|---|
| Govern | Owner, a versioned config, and a CI gate as change control | Model inventory entry, independent validation, sign-off roles |
| Map | Use case, data source and its licence, output schema, known limits (README) | Downstream consumers, failure impact, human-in-the-loop points |
| Measure | Held-out human-reviewed gold, per-field F1, schema validity, latency, cost, judge audit | Confidence intervals, subgroup slices (sector, event type), adversarial inputs |
| Manage | Escalation router, regression thresholds, rollback by pinning the previous model | Drift alerts, weekly human sample, incident process, retirement criteria |

## ISO/IEC 42001 (AI management system)

This project supplies the operational evidence a 42001 system expects: a documented objective and scope, data provenance (the dataset, teacher and review log), a performance evaluation record (metrics files per run), controlled change (PR, then gate, then merge) and monitoring. Certification is about the organisation's management system, not one model. The useful claim is that a delivery team can produce this evidence by default.

## Validation package (what you'd hand the second line)

1. **Conceptual soundness:** why a tuned 1.5B model, why QLoRA, and the prompt and schema design.
2. **Data:** source, licence, dedupe, leakage control (gold never trained on) and the teacher edit rate.
3. **Outcomes analysis:** tuned vs base vs hosted on gold, per-field errors, and samples of failures.
4. **Ongoing monitoring:** schema-valid rate, escalation rate, p95 latency, drift on field distributions, and a weekly human sample with thresholds and owners.
5. **Limitations:** a small gold set, a teacher that is also the baseline, headline-length inputs only, and English only.
6. **Fallback:** route everything to the hosted API, or fail closed, if monitoring breaches thresholds.
