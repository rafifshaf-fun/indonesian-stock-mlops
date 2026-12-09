# Point-in-time re-measurement: the signal still does not clear IDX costs

Measured 2026-12-09 on branch `feat/dynamic-lq45-universe`, on top of commit
`3ac66be`, after the dynamic LQ45 universe work
(Tasks 1-11 of the 2026-11-23 plan). Supersedes the headline of
`docs/measurement-2026-10-13.md`, which is kept as history.

## Verdict

Out of sample, over 57 tickers that were LQ45 members at some point in the
2025-06-16 to 2026-06-12 window, the strategy returns **+3.51% at 0 bps and
-0.73% at 25 bps** of slippage per leg (member-day-weighted mean per-ticker
return), Sharpe 0.49 and -0.16, over 1,657 closed trades. The unweighted mean
is +2.79% and -0.87%. At 25 bps it loses money; the pre-cost edge is about the
size of the round-trip cost, as on 2026-10-13.

The verdict did not change. The numbers moved, but not in a way that can be
attributed to anything (see "Not a controlled comparison").

In-sample figures for the production fleet on the same window are not quoted
here and must not be quoted as an edge: that fleet was trained on rows through
2026-06-12, so it saw the window.

## Method

| | |
|---|---|
| Holdout fleet | `python src/train.py --parallel --as-of 2025-06-12 --eval-end 2026-06-12 --model-root mlruns/holdout-2025-06-12-pit/models --experiment holdout-2025-06-12-pit`, local and untracked. 57/57 tickers trained, on rows dated on or before 2025-06-12. `--eval-end` selects every ticker that was a member during the window (`members_during(2025-06-13, 2026-06-12)`). |
| Embargo | 2025-06-13 excluded: the target is next-day direction. |
| Evaluation window | 2025-06-16 to 2026-06-12, 238 sessions. Each ticker is evaluated only on its **member days** in the window (the point-in-time LQ45 membership). 57 of 57 tickers ran, none skipped; 10,710 member days in total. |
| Strategy | Long-only, 25% of cash per entry, confidence threshold 0.50, 1,000,000 IDR starting capital per ticker. |
| Costs | Buy leg 0.15% brokerage. Sell leg 0.15% brokerage plus 0.1% final sales tax. Slippage added per leg at 0, 10 and 25 bps. |
| Data | `data/raw/stocks.csv` ingested 2026-12-09; `data/processed/features.parquet` built in `full` mode (126,315 rows x 193 columns). Production fleet retrained with `--all-listed`; `model_index.json` maps 81 ever-listed tickers, and all 45 current members resolve. The holdout run left the production index byte-identical (same sha256 before and after). |
| Membership coverage | The LQ45 membership file covers 2019-08-01 to 2026-11-18. |

Commands:

```powershell
# holdout fleet
.\venv\Scripts\python.exe src/train.py --parallel --as-of 2025-06-12 --eval-end 2026-06-12 --model-root mlruns/holdout-2025-06-12-pit/models --experiment holdout-2025-06-12-pit
# backtests, one per slippage level
.\venv\Scripts\python.exe src/backtest.py --start 2025-06-16 --end 2026-06-12 --slippage-bps 0  --model-root mlruns/holdout-2025-06-12-pit/models
.\venv\Scripts\python.exe src/backtest.py --start 2025-06-16 --end 2026-06-12 --slippage-bps 10 --model-root mlruns/holdout-2025-06-12-pit/models
.\venv\Scripts\python.exe src/backtest.py --start 2025-06-16 --end 2026-06-12 --slippage-bps 25 --model-root mlruns/holdout-2025-06-12-pit/models
```

## Not a controlled comparison

This run and the 2026-10-13 run differ in at least three ways at once, so the
side-by-side below is context, not an A/B result:

1. **Universe.** 45 fixed current members then; 57 point-in-time members now.
   Twenty-one of the 57 were members for only part of the window.
2. **Cross-stock feature definition.** Peer and breadth features are now computed
   from point-in-time membership instead of the fixed 45.
3. **SHAP schema.** The shared SHAP feature selection pools a different set of
   rows (member-dated rows of the window's tickers), so the selected columns differ.

The data was also refreshed (ingest to 2026-12-09). Any difference between the
two sets of figures could come from any of these, or from noise. No confidence
interval is computed.

## Aggregate

All figures are over 57 tickers. "Weighted" is the mean of per-ticker total
return weighted by member days; "unweighted" is the plain per-ticker mean.

| bps | weighted return % | unweighted return % | median return % | avg Sharpe | avg max DD % | trades | costs (IDR) | profitable | beat buy-hold | avg buy-hold % |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3.51 | 2.79 | 2.49 | 0.49 | 5.45 | 1657 | 1,691,586 | 37 | 41 | -10.14 |
| 10 | 1.80 | 1.31 | 0.69 | 0.23 | 5.91 | 1657 | 2,514,462 | 33 | 38 | -10.14 |
| 25 | -0.73 | -0.87 | -0.67 | -0.16 | 6.77 | 1657 | 3,721,908 | 26 | 37 | -10.14 |

`profitable` counts tickers with a positive return. `beat buy-hold` compares
against close-to-close buy-and-hold over the same member days, 100% invested,
before costs.

## Side by side with 2026-10-13

| | 2026-10-13 | 2026-11-23 point-in-time |
|---|---:|---:|
| Tickers | 45 (fixed) | 57 (point-in-time) |
| Return at 0 bps | +3.88% | +3.51% weighted / +2.79% unweighted |
| Return at 10 bps | +1.83% | +1.80% weighted / +1.31% unweighted |
| Return at 25 bps | -1.13% | -0.73% weighted / -0.87% unweighted |
| Sharpe at 0 / 25 bps | 0.49 / -0.30 | 0.49 / -0.16 |
| Closed trades | 1,789 | 1,657 |
| Beat buy-hold at 25 bps | 29 of 45 | 37 of 57 |

The 25 bps result is a loss in both. The smaller loss now should not be read as
an improvement: see the controls above.

## Per ticker

Sorted by ticker. `member days` is the number of window sessions on which the
ticker was an LQ45 member and so the number of sessions it is evaluated on; 238
means a member for the whole window. The 21 partial-window members are AADI,
ACES, ARTO, BREN, BRIS, BUMI, CTRA, CUAN, DEWA, DSSA, EMTK, ESSA, HEAL, HRTA,
JSMR, MAPA, NCKL, SCMA, SIDO, SMRA and WIFI. Their buy-and-hold figure covers
only their member days, and several have a handful of trades (3 to 15), so their
returns are noisy.

| ticker | member days | return % (0 bps) | return % (10 bps) | return % (25 bps) | Sharpe (25) | maxDD % (25) | trades (25) | costs IDR (25) | buy & hold % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AADI.JK | 205 | 2.65 | 1.89 | 0.66 | 0.24 | 3.46 | 16 | 35,464 | 34.55 |
| ACES.JK | 157 | 1.22 | 0.46 | -0.67 | -0.34 | 2.03 | 15 | 33,726 | -18.45 |
| ADMR.JK | 238 | 5.54 | 3.77 | 1.15 | 0.24 | 3.17 | 34 | 78,338 | 54.41 |
| ADRO.JK | 238 | 7.03 | 5.08 | 2.17 | 0.38 | 3.68 | 37 | 82,832 | 23.19 |
| AKRA.JK | 238 | -4.24 | -6.62 | -10.05 | -1.56 | 12.03 | 50 | 104,440 | 1.52 |
| AMMN.JK | 238 | -10.37 | -12.01 | -14.34 | -1.20 | 18.20 | 39 | 83,071 | -54.46 |
| AMRT.JK | 238 | 1.93 | 0.05 | -2.67 | -0.20 | 10.80 | 37 | 81,261 | -44.44 |
| ANTM.JK | 238 | 19.01 | 16.51 | 13.04 | 1.13 | 5.52 | 41 | 98,245 | -8.78 |
| ARTO.JK | 97 | 4.61 | 3.72 | 2.41 | 0.67 | 3.10 | 17 | 38,500 | 28.82 |
| ASII.JK | 238 | 14.41 | 11.63 | 7.67 | 1.12 | 4.87 | 49 | 115,047 | 4.59 |
| BBCA.JK | 238 | -4.34 | -5.92 | -8.38 | -1.38 | 12.14 | 35 | 75,362 | -33.17 |
| BBNI.JK | 238 | -7.14 | -9.62 | -13.16 | -2.36 | 15.00 | 54 | 113,449 | -19.09 |
| BBRI.JK | 238 | -0.35 | -2.32 | -5.19 | -1.03 | 5.58 | 40 | 87,471 | -25.89 |
| BBTN.JK | 238 | 8.30 | 5.99 | 2.60 | 0.42 | 6.02 | 43 | 100,393 | 9.57 |
| BMRI.JK | 238 | 2.49 | 0.68 | -2.10 | -0.32 | 6.46 | 37 | 81,623 | -16.80 |
| BREN.JK | 56 | -3.05 | -3.49 | -4.15 | -0.65 | 8.56 | 9 | 19,826 | -46.43 |
| BRIS.JK | 97 | -1.41 | -2.40 | -3.84 | -1.09 | 4.17 | 20 | 44,250 | -1.92 |
| BRPT.JK | 238 | 16.90 | 15.21 | 12.88 | 1.57 | 3.21 | 28 | 67,205 | 8.97 |
| BUMI.JK | 141 | 0.19 | -0.36 | -1.18 | -0.07 | 8.19 | 11 | 24,653 | 11.35 |
| CPIN.JK | 238 | -0.76 | -3.02 | -6.32 | -0.91 | 7.38 | 46 | 101,659 | -31.25 |
| CTRA.JK | 213 | 0.41 | -0.99 | -3.05 | -0.59 | 5.17 | 28 | 63,136 | -26.21 |
| CUAN.JK | 25 | 0.27 | 0.07 | -0.24 | -0.04 | 3.74 | 4 | 9,069 | -37.93 |
| DEWA.JK | 25 | -1.89 | -2.09 | -2.38 | -0.32 | 7.93 | 4 | 8,803 | -33.20 |
| DSSA.JK | 116 | -18.65 | -19.27 | -20.04 | -1.87 | 24.39 | 13 | 27,728 | -54.12 |
| EMTK.JK | 141 | 5.83 | 4.41 | 2.31 | 0.30 | 8.67 | 27 | 61,512 | -53.75 |
| ESSA.JK | 58 | 1.88 | 1.37 | 0.61 | 0.17 | 3.03 | 10 | 22,304 | -30.16 |
| EXCL.JK | 238 | 4.36 | 3.08 | 1.28 | 0.20 | 5.15 | 24 | 54,504 | 22.58 |
| GOTO.JK | 238 | -1.56 | -3.08 | -5.31 | -1.83 | 5.22 | 31 | 67,359 | -21.88 |
| HEAL.JK | 116 | 5.70 | 4.49 | 2.70 | 0.97 | 1.61 | 23 | 53,165 | -23.59 |
| HRTA.JK | 25 | 4.35 | 4.07 | 3.69 | 0.77 | 2.63 | 5 | 11,427 | -27.47 |
| ICBP.JK | 238 | -0.21 | -2.37 | -5.58 | -1.00 | 7.72 | 45 | 97,871 | -38.51 |
| INCO.JK | 238 | 17.80 | 16.38 | 14.18 | 1.92 | 2.97 | 25 | 58,779 | 29.75 |
| INDF.JK | 238 | -1.91 | -4.03 | -7.13 | -1.62 | 8.96 | 45 | 94,511 | -19.12 |
| INKP.JK | 238 | 16.31 | 13.94 | 10.62 | 1.34 | 5.44 | 41 | 98,638 | 25.78 |
| ISAT.JK | 238 | -0.03 | -1.94 | -4.67 | -0.40 | 9.89 | 38 | 85,182 | -11.24 |
| ITMG.JK | 238 | 3.33 | 0.83 | -2.70 | -1.21 | 4.44 | 49 | 104,461 | 2.75 |
| JPFA.JK | 238 | 6.92 | 5.43 | 3.22 | 0.62 | 3.52 | 28 | 63,754 | 22.90 |
| JSMR.JK | 97 | 3.72 | 2.85 | 1.52 | 0.43 | 2.28 | 17 | 38,820 | -6.05 |
| KLBF.JK | 238 | -5.05 | -6.87 | -9.55 | -1.38 | 12.19 | 39 | 84,824 | -51.63 |
| MAPA.JK | 97 | 6.31 | 5.25 | 3.67 | 0.92 | 2.03 | 20 | 46,179 | 6.66 |
| MAPI.JK | 238 | 9.26 | 7.80 | 5.63 | 1.12 | 4.19 | 27 | 63,705 | 24.15 |
| MBMA.JK | 238 | 9.45 | 8.46 | 7.00 | 1.15 | 3.48 | 18 | 43,843 | 5.24 |
| MDKA.JK | 238 | 11.18 | 8.35 | 4.24 | 0.46 | 5.04 | 52 | 116,931 | 15.45 |
| MEDC.JK | 238 | 3.10 | 1.84 | -0.08 | 0.01 | 5.30 | 25 | 56,981 | -12.13 |
| NCKL.JK | 116 | -4.61 | -5.32 | -6.38 | -1.18 | 7.52 | 15 | 32,366 | -12.92 |
| PGAS.JK | 238 | 0.40 | -1.29 | -3.78 | -1.15 | 6.80 | 34 | 76,127 | -9.20 |
| PGEO.JK | 238 | -6.35 | -7.93 | -10.24 | -1.48 | 12.84 | 34 | 73,135 | -44.73 |
| PTBA.JK | 238 | 4.12 | 2.57 | 0.29 | 0.13 | 3.30 | 30 | 66,412 | -1.90 |
| SCMA.JK | 205 | 0.34 | -0.95 | -2.87 | -0.33 | 9.83 | 26 | 58,542 | 2.38 |
| SIDO.JK | 33 | -0.50 | -0.64 | -0.87 | -1.21 | 1.03 | 3 | 6,706 | 2.00 |
| SMGR.JK | 238 | 2.64 | 0.69 | -2.31 | -0.22 | 9.23 | 39 | 87,100 | -46.88 |
| SMRA.JK | 97 | 7.18 | 6.38 | 5.18 | 1.52 | 1.11 | 15 | 35,005 | -0.12 |
| TLKM.JK | 238 | 6.37 | 3.89 | 0.38 | 0.09 | 8.01 | 46 | 106,118 | 4.38 |
| TOWR.JK | 238 | -0.79 | -2.91 | -6.00 | -0.75 | 14.52 | 43 | 99,487 | -34.28 |
| UNTR.JK | 238 | 6.21 | 5.01 | 2.56 | 0.48 | 5.57 | 33 | 73,544 | 4.12 |
| UNVR.JK | 238 | 17.76 | 15.42 | 11.98 | 1.42 | 7.39 | 40 | 100,790 | 6.94 |
| WIFI.JK | 25 | -7.49 | -7.63 | -7.80 | -1.37 | 10.41 | 3 | 6,282 | -32.13 |

## Caveats

- **WSKT and SRIL are unavailable.** Yahoo returned no data for either
  ("possibly delisted"), so they have no rows, no model and no backtest. The
  fleet is 83 listed tickers minus these two; the index maps 81. Both
  left LQ45 before 2023 (membership ended 2022-06-07 and 2021-01-29), so neither
  belongs in the 2025-06-16 to 2026-06-12 window and the 57 is unaffected. They
  do cost the pooled training history their rows.
- **`news_sentiment` is a neutral 0.0 column.** `vaderSentiment` was not
  installed when the feature build ran, so the column is constant neutral.
  No production model schema uses `news_sentiment`, so models are unaffected.
  The package was installed afterwards.
- **PTPP has no `vp_*` features.** Its intraday data was empty, so the volume
  profile columns are omitted for it.
- **AMMN is filed under sector `tech_other`** although it is a miner. Left as is
  so that it does not add a further confound to this comparison.
- **"Beat buy-hold" is not alpha.** Mean buy-and-hold over the member days was
  -10.14%. A strategy that is at most 25% invested beats a falling market by
  holding cash.
- **One year, one regime, and partial-window tickers.** A single 238-session
  window in a mostly falling market. Weighting by member days reduces, but does
  not remove, the influence of the short-membership tickers.

## What this decides

1. **Does the signal survive realistic IDX costs?** No, still. It is negative
   at 25 bps on both weightings and marginal at 10 bps.
2. **Did the point-in-time universe change that?** It changed the measurement
   (more tickers, honest membership), not the conclusion.
3. **Next experiment.** As on 2026-10-13: lower turnover or add information the
   price-derived features lack. This report does not say no signal exists in
   the data.
