---
name: audit-forecast-integrity
description: Audit StockModel predictions, model evaluation, estimate snapshots and forecast recording. Use when reviewing time alignment, stale indicators, missing sessions, leakage, or changes to training and scoring.
---

# Audit forecast integrity

From the StockModel root, run `python -B research/.agents/skills/audit-forecast-integrity/scripts/check.py` with the app dependencies. This is a separate diagnostic suite. Nonzero exit means a failed invariant or a setup error. Inspect each failure and rerun the affected cases. Use `python -B -m pytest -p no:cacheprovider tests` for the ordinary suite when pytest is installed.

1. Identify the latest finished exchange session, feature date, decision time, intended close and scoring date separately. Check that the displayed direction agrees with the logged decision even near 50%. Trace an unavailable feature through the API and recorder. Distinguish missing prices from missing indicators.
2. Check exact calendar alignment across earnings, split adjustments, duplicate bars, missing sessions and early closes. Compare date rules against an independent exchange calendar. Vary later prices while holding earlier inputs fixed. Include one- and five-session horizons, training and evaluation.
3. Verify that each simulated fit uses only outcomes known by its cutoff. Compare deployed feature order, thresholds, price adjustment and missing-value handling with the research code. Preserve the reserved FINAL sample. Do not run downloads, training on the reserved sample, scheduled jobs or real backups as part of review.
4. Use temporary folders and fake providers for persistence tests. Check partial responses, month boundaries, first-write behavior and a broken symbol followed by a healthy one. For saved history, read only the columns needed to count affected rows. Treat replayed data as reconstruction, not proof of what was available then.
5. Report actual behavior, expected behavior, a minimal reproduction and impact. Distinguish observed data errors, synthetic failures and environment limitations. Preserve existing files and fixes on review-only tasks.
