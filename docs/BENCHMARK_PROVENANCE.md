# Benchmark provenance — what we actually measured

The two questions the benchmark engine could not answer about itself, measured. Re-run `python scripts/benchmark_provenance_probe.py` to refresh.

## Gate 1 — does EIA revise the day-ahead forecast?

`first_seen_df` is the day-ahead value re-read 0–3h *after* the target hour (the vintage window only admits an hour once EIA publishes a metered `D`). If EIA revises DF in between, the scoring choice matters. Below: how often it revises, and the official arm scored **both ways** against settled truth, under the benchmark's own exclusions.

| ba | n_compared | revised_pct | max_revision_pct | official_as_issued_pct | official_as_revised_pct | median_ape_shift_pts |
|---|---|---|---|---|---|---|
| PJM | 719 | 0.0 | 0.0 | 3.17 | 3.17 | 0.0 |
| MISO | 718 | 0.0 | 0.0 | 2.67 | 2.67 | 0.0 |
| ERCOT | 718 | 0.0 | 0.0 | 0.8 | 0.8 | 0.0 |
| CAISO | 719 | 0.0 | 0.0 | 5.02 | 5.02 | 0.0 |
| SOCO | 719 | 72.3 | 10.27 | 1.43 | 1.05 | 0.38 |
| PSEI | 709 | 63.2 | 26.81 | 33.94 | 34.24 | -0.31 |
| FMPP | 719 | 12.5 | 7.67 | 7.68 | 7.89 | -0.21 |
| GVL | 719 | 0.0 | 0.0 | 11.66 | 11.66 | 0.0 |
| SPP | 719 | 0.0 | 0.0 | 9.57 | 9.57 | 0.0 |
| NYISO | 673 | 0.0 | 0.0 | 2.22 | 2.22 | 0.0 |

**Reading.** Revision is real but uneven — 7 of 10 sampled BAs never revise at all. The largest movement in any operator's own **median APE** is **0.38 points** (SOCO: 1.43% as-issued vs 1.05% as-revised).

**What this does NOT establish.** Both columns are medians, and the benchmark decides every verdict on *mean* MAPE — which this probe does not measure. A fat-tailed feed can move a mean far more than a median, so nothing here bounds a head-to-head result. Whether a revision changes a verdict is decided per BA and published as `winner_vs_revised` beside `winner`. That is why the benchmark publishes **both** official arms — as-issued as the fair comparison, as-revised as the conservative one, since a forecast revised after the target hour carries hindsight — rather than asserting the choice is immaterial.

**Limit of this probe.** It cannot see a revision that happened *before* our first capture. That would need DF captured for hours with no `D` yet — a separate instrument, not built. So the phrasing everywhere is *the earliest day-ahead forecast we observed*, never *their day-ahead forecast*.

## Gate 2 — what lead do our forecasts actually carry?

The forecast anchors on the last hour EIA reports a positive `D` for — which is not always a metered value, and that distinction is limit 11 of [`BENCHMARK_METHODOLOGY.md`](BENCHMARK_METHODOLOGY.md) (#539/#547), not a detail — so EIA's publishing lag makes a nominal 24h record shorter than 24h. Measured from live payloads (`scored_at` vs row timestamp).

| ba | nominal_24h_realized_h | nominal_48h_realized_h |
|---|---|---|
| PJM | 23.94 | 47.94 |
| MISO | 22.92 | 46.92 |
| ERCOT | 22.95 | 46.95 |
| CAISO | 23.92 | 47.92 |
| SOCO | 23.88 | 47.88 |
| PSEI | 23.75 | 47.75 |
| FMPP | 23.85 | 47.85 |
| GVL | 23.85 | 47.85 |
| SPP | 23.93 | 47.93 |
| NYISO | 23.93 | 47.93 |
| ISONE | 23.92 | 47.92 |
| BPAT | 23.82 | 47.82 |
| AVA | 23.75 | 47.75 |
| PGE | 23.77 | 47.77 |
| DUK | 23.89 | 47.89 |

**Reading.** A nominal-24h record is a realized **22.92–23.94h** lead — shorter than its label, and sitting *inside* the operators' documented 17–41h day-ahead window rather than beyond it, so on a typical hour they had at least as much lead as we did. No *N hours ahead* claim should be published without this caveat.

The nominal-48h arm carries a minimum realized **46.92h** — which exceeds their documented maximum of 41h, so publishing it as the *conservative* comparison is supported by measurement rather than assumed.
