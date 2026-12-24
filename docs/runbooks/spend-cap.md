# Runbook: demo spend over 80% of the daily cap

**Alert:** `Demo spend over 80% of daily cap` (Grafana, folder `support-rag-demo`, severity warning)

**What it means:** new answers today (UTC) have cost more than 80% of `DEMO_DAILY_USD` ($1 by default). Nothing is broken. At 100% the demo stops making new answers until midnight UTC and serves only the saved examples, which are free.

**Impact now:** none. At 100%, visitors who type their own question get the examples instead.

## Check (5 minutes)

Open the dashboard (`observability/dashboards/support-rag-demo.json`) on the last 24 hours, with the right environment.

1. **Questions per minute:** is live traffic higher than usual, or a single burst?
2. **Recent questions:** `rate_limited` lines mean one visitor reached the limit of 20 new questions a day. The server keeps only a hash of the address, so it can't say who.
3. **Cost per answer** and **Tokens per answer:** if cost per answer jumped rather than traffic, open one of the slowest traces and compare its thinking tokens with the usual 1,000 to 2,000.

## Decide

- **Normal traffic:** do nothing. The cap is doing its job, and answers resume at midnight UTC.
- **Abuse** (a burst, or many `rate_limited` lines): switch to examples only until tomorrow by setting `DEMO_MODE=replay`. On Cloud Run that's `gcloud run services update <service> --update-env-vars DEMO_MODE=replay --region <region> --project support-rag-eval`.
- **Each answer costs more:** something changed in the prompt, the articles or the model's thinking. Compare a recent trace with an older one before changing anything.

Raise `DEMO_DAILY_USD` only on purpose. `DEMO_TOTAL_USD` ($10 by default) caps all spending and doesn't reset.

## Tested

Dec 24, 2026: I ran the demo locally with a test spend file of $0.45 against a $0.50 cap, loading only the status endpoint, so nothing was charged. The alert fired and the email arrived within about 5 minutes. When the demo stopped, the rule went back to Normal about 6 minutes later: Grafana's metric store keeps returning the last value for 5 minutes before it counts as no data. Emails about an alert are batched every 5 minutes, so a resolved email can take up to 5 minutes more.
