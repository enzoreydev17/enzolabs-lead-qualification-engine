# Lead Qualification Engine

**Every lead answered in 90 seconds, scored twice, qualified before you read it.**

## The Problem

By the time a sales rep gets to an inbound lead, hours have usually passed — the lead has cooled off or already talked to a competitor. Most teams either qualify every lead by hand, which doesn't scale, or skip qualification entirely and let reps chase whoever showed up first.

## What I Built

An automated pipeline that scores every inbound lead twice the moment it arrives — once with a machine-learning model trained on real conversion outcomes, once with an LLM agent reading the lead's own words for budget, authority, need, and timeline. The two scores are blended into a single tier, hot leads get a quality-checked outreach draft, and everything lands in the CRM with the full reasoning attached — all in about 90 seconds from form submission. The hard part isn't scoring a lead; it's knowing when not to trust the average of two scores that disagree.

## The Hard Part

The model's headline number is deliberately the worse-looking one. Trained naively on the raw dataset, the leads model reaches a 0.98 ROC-AUC — but only because several columns (sales tags, lead-quality ratings, last-activity fields) are filled in by a rep *after* they've already worked the lead. Left in, the model is scoring history, not predicting the future, and it would ship broken: none of those fields exist the instant a form is submitted. Dropping the nine leakage columns brings the score down to a real 0.86 — a worse number that is the only honest one, and reporting both is the point, not a footnote. The second decision is what happens when the ML model and the BANT agent disagree. The model is the better estimator of *whether* a lead converts, calibrated against 9,240 real outcomes; the LLM is the better estimator of *why*, reasoning over free text the model never sees. When their scores differ by 30 points or more, blending them into one number would erase the most informative signal in the pipeline — that two independent methods looked at the same lead and reached different conclusions. So the workflow doesn't average it away: it flags the lead `needs-human-review`, writes the gap into the routing reason, and refuses to let a disputed lead fall into Cold, where it would go unseen.

## Results

| Metric | Value | How measured |
|---|---|---|
| ROC-AUC (leakage removed) | **0.857** | Held-out 20%, stratified split |
| ROC-AUC (leakage included) | 0.979 | Same split, 9 post-contact columns left in — reported only to show the gap |
| PR-AUC | 0.785 | Held-out 20%, base rate 38.5% |
| Brier score | 0.146 | Isotonic calibration, held-out 20% |
| 5-fold CV ROC-AUC | 0.869 ± 0.006 | Stratified 5-fold on the leakage-free feature set |
| Precision at Hot tier | 84.9% | Top 15% of leads by predicted probability |
| Conversions captured at Hot | 35.5% | Recall at the Hot threshold |
| Median time to first response | ~90s *(design target)* | Webhook → Slack alert; not yet measured on live traffic |
| Model/LLM disagreement rate | *pending live traffic* | Absolute score gap ≥ 30, logged to `lead_scores.models_disagree` in Supabase |

The last two rows need real inbound leads to populate — they'll be filled in from the `lead_scores` table once the workflow has run against live traffic.

## Known Limitations

- Form fields map imperfectly onto the training schema; engagement features (time-per-visit, high-intent flag) are proxies built from time-on-page rather than real site analytics.
- The model is trained on education-sector leads (Kaggle: X Education, 9,240 rows). It transfers only approximately to other verticals — for a real client, it should be retrained on their own closed-won data before being trusted.
- Enrichment reads only the prospect's public homepage (title, meta, H1s); there's no firmographic vendor involved, so company size, industry, and revenue signals aren't available.
- Outreach is drafted, never auto-sent — by design, not a gap: every draft passes a deterministic QA gate but still waits for a human to hit send.

## Architecture

```mermaid
flowchart TD
    A["Lead Webhook<br/>POST /lead-intake"] --> B["Sanitize &amp; Validate<br/>strip unsafe chars · verify secret · honeypot"]
    B -- spam detected --> Z["Drop<br/>zero LLM calls"]
    B --> C["Enrich<br/>fetch prospect homepage — title, meta, H1s"]
    C --> D["Map to Feature Schema"]
    D --> E["ML Lead Score<br/>calibrated logistic regression<br/>FastAPI on Hugging Face"]
    D --> F["BANT Agent<br/>Claude Haiku 4.5 via OpenRouter<br/>temp 0 · strict JSON schema"]
    E --> G{{"★ Blend &amp; Gate<br/>60/40 toward ML + disagreement detection"}}
    F --> G
    G --> H["Respond 200<br/>fast ack — visitor never waits on an LLM"]
    G -.->|"gap ≥ 30"| DIS["models_disagree = true<br/>tag: needs-human-review<br/>never falls to Cold"]
    H --> R{Route by Tier}
    DIS -.-> R
    R -->|Hot| W["Write Outreach<br/>Claude Sonnet 4.6"]
    W --> Q["QA Gate<br/>banned phrases + word count — deterministic JS"]
    Q --> GH1["GHL Upsert<br/>tags · custom fields · rationale"]
    GH1 --> SL["Slack Alert"]
    SL --> DB[("Supabase<br/>lead_scores")]
    R -->|Warm| GH2["GHL Upsert"] --> DB
    R -->|Cold| DB

    classDef centre fill:#fff3cd,stroke:#d4a017,stroke-width:2px;
    class G centre;
```

## Stack and Links

`n8n` `scikit-learn` `FastAPI` `OpenRouter (Claude Haiku 4.5 / Sonnet 4.6)` `GoHighLevel` `Supabase (Postgres)` `Slack`

- **GitHub:** [github.com/enzoreydev17/enzolabs-lead-qualification-engine](https://github.com/enzoreydev17/enzolabs-lead-qualification-engine)
- **Loom walkthrough:** _add link once recorded_
- **Live dashboard:** _add link once shared_
