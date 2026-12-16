# Benchmark scoreability — which BAs can be compared, and why not

*Generated 2026-12-16 from the GCS vintage mirror. A dated snapshot, not a standing figure — the current count is whatever [`/api/v1/benchmark`](https://gridpulse.kristenmartino.ai/api/v1/benchmark) reports as `n_scoreable`, computed by the same `models.benchmark.scoreability` this script calls. Where the two disagree, this file is the stale one.*

**As measured on 2026-12-16: 47 of 51 balancing authorities clear the scoreability gate.** A BA is excluded only when it cannot be compared *fairly*; the reason is published for every one of them.

This is the **gate** count. The live payload additionally requires at least `MIN_PAIRED_HOURS` comparable hours per lead, so its `n_scoreable` can be lower — a BA that publishes a day-ahead forecast but has too thin a paired sample is reported as `insufficient-paired-hours`, which is a different fact from `df-feed-gap` and is published as such.

`df_coverage_pct` is the **BA's** publication rate — the share of hours EIA carried a day-ahead forecast for. `df_asissued_pct` is **ours**: the share we observed early enough to score as-issued. Before #535 these were one number, and the second was being published as the first.

**Neither one gates (#549).** `df_longest_gap_hours` does — the longest stretch of the window with no published day-ahead forecast, against a 168h ceiling. `df_stale_hours` is the trailing gap alone and gates nothing; the two diverge once a stopped feed resumes (#587). A rate cannot tell a BA that half-publishes from one that published completely and then stopped, and no BA in this fleet is diffusely sparse: every one with any absence has 92–100% of those hours inside runs of ≥3h.

Among the scoreable set, the operators' *own* day-ahead accuracy spans **0.80% to 41.01% median APE** (a 51× spread), median-of-medians 2.53%. That spread is measured here against settled values with unresolved placeholder hours excluded — the same discipline the benchmark applies to both arms.

## Excluded

| ba | class | reason |
|---|---|---|
| AZPS | broken | broken-feed |
| SC | bulk | df-feed-gap |
| SPA | broken | broken-feed |
| LDWP | broken | broken-feed |

**`broken-feed`** — the feed's provisional readings revise heavily before settling, so intraday scoring is not meaningful; and GridPulse anchors its own forecast on that BA's day-ahead value (ADR-009), which would make the comparison partly self-referential. **`df-feed-gap`** — the BA's day-ahead forecast is missing for a long enough stretch of the window that the hours we could score no longer describe the same period as every other row.

Note the direction of the bias: 3 of the exclusions are for feed brokenness, and BAs with sloppy data operations plausibly also forecast sloppily — so excluding them likely removes BAs where GridPulse would win. The exclusion set is conservative against our own claim.

## Scoreable

| ba | class | df_coverage_pct | df_asissued_pct | stub_pct | official_median_ape_pct | n_scoreable_hours | df_stale_hours | df_longest_gap_hours | absent_bias_pct |
|---|---|---|---|---|---|---|---|---|---|
| ERCOT | churn | 100.0 | 73.1 | 41.36 | 0.8 | 523 | 0.0 | 0.0 |  |
| AVA | churn | 100.0 | 84.4 | 1.53 | 1.09 | 594 | 0.0 | 0.0 |  |
| NWMT | unknown | 96.7 | 78.2 | 1.25 | 1.15 | 552 | 0.0 | 24.0 | 0.17 |
| GCPD | clean | 100.0 | 90.4 | 3.2 | 1.26 | 626 | 0.0 | 0.0 |  |
| BPAT | churn | 100.0 | 81.9 | 39.0 | 1.31 | 586 | 0.0 | 0.0 |  |
| ISONE | churn | 100.0 | 68.6 | 41.17 | 1.45 | 488 | 0.0 | 0.0 |  |
| PACW | bulk | 100.0 | 83.6 | 0.7 | 1.5 | 596 | 0.0 | 0.0 |  |
| BANC | bulk | 100.0 | 90.0 | 2.92 | 1.61 | 643 | 0.0 | 0.0 |  |
| SOCO | bulk | 100.0 | 71.8 | 38.39 | 1.62 | 514 | 0.0 | 0.0 |  |
| TVA | bulk | 100.0 | 82.9 | 0.7 | 1.7 | 595 | 0.0 | 0.0 |  |
| TEPC | unknown | 100.0 | 90.4 | 1.11 | 1.79 | 639 | 0.0 | 0.0 |  |
| PGE | unknown | 100.0 | 87.5 | 19.19 | 1.87 | 626 | 0.0 | 0.0 |  |
| TPWR | unknown | 100.0 | 90.5 | 2.79 | 1.87 | 628 | 0.0 | 0.0 |  |
| DUK | bulk | 100.0 | 75.5 | 4.73 | 1.9 | 543 | 0.0 | 0.0 |  |
| TAL | unknown | 100.0 | 75.5 | 3.62 | 2.13 | 530 | 0.0 | 0.0 |  |
| CHPD | unknown | 100.0 | 90.5 | 5.29 | 2.21 | 623 | 0.0 | 0.0 |  |
| EPE | unknown | 96.7 | 83.6 | 2.23 | 2.22 | 590 | 0.0 | 24.0 | -9.84 |
| IID | bulk | 96.7 | 80.4 | 3.06 | 2.3 | 545 | 0.0 | 24.0 | -6.53 |
| NYISO | churn | 93.6 | 63.0 | 37.55 | 2.32 | 451 | 0.0 | 23.0 | -1.97 |
| TIDC | clean | 96.6 | 43.2 | 3.24 | 2.32 | 290 | 0.0 | 24.0 | -2.99 |
| SCL | churn | 100.0 | 82.4 | 1.82 | 2.41 | 585 | 0.0 | 0.0 |  |
| JEA | unknown | 100.0 | 62.0 | 4.31 | 2.41 | 441 | 0.0 | 0.0 |  |
| PNM | unknown | 100.0 | 86.6 | 0.84 | 2.53 | 615 | 0.0 | 0.0 |  |
| TEC | bulk | 100.0 | 67.6 | 9.46 | 2.53 | 481 | 0.0 | 0.0 |  |
| FPL | bulk | 100.0 | 72.0 | 0.14 | 2.62 | 517 | 0.0 | 0.0 |  |
| DOPD | unknown | 100.0 | 82.0 | 3.2 | 2.75 | 577 | 0.0 | 0.0 |  |
| MISO | bulk | 100.0 | 66.4 | 51.39 | 2.94 | 476 | 0.0 | 0.0 |  |
| AECI | bulk | 100.0 | 82.9 | 3.34 | 2.97 | 594 | 0.0 | 0.0 |  |
| PJM | unknown | 100.0 | 74.0 | 2.78 | 3.05 | 532 | 0.0 | 0.0 |  |
| CPLE | bulk | 100.0 | 75.1 | 2.64 | 3.25 | 540 | 0.0 | 0.0 |  |
| SCEG | bulk | 83.3 | 63.2 | 11.14 | 3.42 | 437 | 0.0 | 72.0 | -2.27 |
| CPLW | bulk | 100.0 | 75.3 | 2.65 | 3.48 | 532 | 0.0 | 0.0 |  |
| CAISO | bulk | 100.0 | 77.9 | 53.27 | 5.16 | 559 | 0.0 | 0.0 |  |
| IPCO | bulk | 100.0 | 82.5 | 3.2 | 5.33 | 591 | 0.0 | 0.0 |  |
| PACE | bulk | 100.0 | 76.9 | 2.23 | 5.54 | 552 | 0.0 | 0.0 |  |
| HST | bulk | 100.0 | 61.6 | 18.08 | 6.21 | 408 | 0.0 | 0.0 |  |
| FMPP | bulk | 100.0 | 90.4 | 1.95 | 8.15 | 649 | 0.0 | 0.0 |  |
| NEVP | bulk | 100.0 | 85.1 | 29.11 | 9.15 | 611 | 0.0 | 0.0 |  |
| SPP | bulk | 100.0 | 69.5 | 40.33 | 9.27 | 499 | 0.0 | 0.0 |  |
| LGEE | bulk | 100.0 | 76.6 | 0.0 | 10.09 | 549 | 0.0 | 0.0 |  |
| GVL | unknown | 100.0 | 90.5 | 0.28 | 11.52 | 649 | 0.0 | 0.0 |  |
| WALC | churn | 100.0 | 87.1 | 1.11 | 17.59 | 625 | 0.0 | 0.0 |  |
| PSCO | bulk | 85.5 | 60.4 | 0.15 | 23.01 | 397 | 0.0 | 132.0 | 1.2 |
| FPC | bulk | 100.0 | 75.5 | 0.0 | 24.07 | 543 | 0.0 | 0.0 |  |
| SEC | bulk | 96.7 | 86.8 | 0.0 | 31.48 | 624 | 0.0 | 24.0 | 9.39 |
| PSEI | bulk | 98.6 | 66.8 | 0.0 | 35.07 | 480 | 10.0 | 10.0 |  |
| SRP | unknown | 100.0 | 86.0 | 0.83 | 41.01 | 618 | 0.0 | 0.0 |  |
