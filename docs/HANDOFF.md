# Handoff: what was done to this repository, and why

Written 2026-12-10 for the next engineer or AI model picking this project up. It covers
the work from October to December 2026: what changed, the reasoning behind each decision,
what was measured, what went wrong along the way, and what is still open. Read `AGENTS.md`
first for commands and conventions; this file is the history and the reasoning behind them.

Status when written: branch `feat/dynamic-lq45-universe`, about 30 commits including a
final-review fix wave (`fa1b388`..`6e6598b`), a race fix (`67dd6a5`) and the daily-signals
script. Not yet merged to `main`. Nothing has been pushed.

---

## 1. The project in one paragraph

Indonesian stock (IDX, LQ45 index) next-day BUY/SELL prediction. `src/ingest.py` pulls
daily prices from yfinance, `src/features/` builds about 190 features (technical,
cross-stock breadth, macro from FRED, USD/IDR, BI rate, IDX fundamentals, volume profile,
news sentiment), `src/train.py` fits one XGBoost + LightGBM blend per ticker and logs it to
MLflow under `mlruns/1/models/`, `mlruns/1/models/model_index.json` maps ticker to model,
`src/serve.py` (FastAPI) serves `/predict`, and Prometheus + Grafana monitor it. Everything
runs locally on Windows; `docker compose up -d` starts MLflow (5000), the API (8000),
Prometheus (9090) and Grafana (3000). Python 3.11 venv at `venv/`.

---

## 2. Phase 1 (October 2026): signal-correctness rescue — already on `main`

**Why it happened.** The user asked for an assessment of a project they had left for a
while. An audit (findings F1–F12) found that the signal did not mean what it claimed:

- Training standardised features but serving fed raw ones, and the scaler was never saved,
  so all 45 models saw different inputs at serving than in training (F1). All models were
  scrapped and retrained.
- Two separate feature implementations for training and serving had drifted apart (F3, F5).
- Model selection fell back to "the first valid model folder", so one ticker could silently
  be served another ticker's model (F2, F9).
- The prediction cache stored bare vectors keyed by position (F6, F7).
- Sentiment failures were caught by an `except` that never fired and came back as a neutral
  0.0 (F8).
- A credential was committed; CI wrote back to the repo; dependencies were unpinned.

**What was built** (plan: `docs/superpowers/plans/2026-10-13-signal-correctness-rescue.md`):
one pure feature builder used by both paths, a per-model `feature_schema.json` enforced at
load, a single model selector that raises (`src/model_store.py`), training writes the index,
a name-keyed cache, visible degradation (`PredictResponse.degraded`), an IDX trading
calendar with WIB clock (`src/market_calendar.py`), and a regression suite pinning each
audit finding (`tests/test_audit_regressions.py`). The user chose a local merge to `main`
rather than a PR.

**What it measured** (`docs/measurement-2026-10-13.md`): out of sample, the strategy made
+3.88% before slippage and −1.13% at 25 bps per leg, over 1,789 trades. The in-sample
figures (+76%, 98% win rate) were memorisation. Conclusion: the edge before costs is about
the size of IDX round-trip costs, so costs decide the outcome. That conclusion still holds.

---

## 3. Phase 2 (November–December 2026): dynamic LQ45 universe

### 3.1 The request and how it was interpreted

The user said: *"Stop predicting GOTO, keep its history, train the new entrants. Also you
can design how the files should be in this project."*

The project hardcoded 45 tickers in `src/config.py`. LQ45 is rebalanced twice a year plus
incidental reviews, so the hardcoded list had gone stale: it served ex-members and had no
models for new members. The request was generalised into a design rule rather than a
one-off edit: **when a stock leaves LQ45, stop predicting it and keep its history; when a
stock joins, train it.** Doing this properly also fixes survivorship bias in the backtest,
which had evaluated the past on today's member list.

**GOTO turned out to still be a member.** The verified 2026-11-18 list (IDX
Peng-00218/BEI.POP/11-2026, incidental evaluation) includes GOTO; that review removed MAPI,
NCKL and PGEO. The API therefore still predicts GOTO. The user confirmed on 2026-12-10:
follow LQ45 membership, no separate exclusion list.

Design spec: `docs/superpowers/specs/2026-11-23-dynamic-lq45-universe-design.md`.
Plan (12 tasks): `docs/superpowers/plans/2026-11-23-dynamic-lq45-universe.md`.

### 3.2 The data model

Three CSVs under `data/universe/`, tracked in git, read only by `src/universe.py`, and
validated on every load:

| File | One row per | Columns |
|---|---|---|
| `securities.csv` | stock ever listed (83) | `ticker,name,sector` (7 sector buckets) |
| `lq45_membership.csv` | continuous membership spell | `ticker,start,end,source` (inclusive dates; empty `end` = still a member) |
| `lq45_reviews.csv` | IDX index review | `effective,announced,source,changes` (`changes` = `+CODE -CODE`, bare codes) |

Validation: no overlapping spells, known sectors, **exactly 45 members on every trading day**
through the latest effective date, and every spell start/end explained by a review row.
History starts 2019-08-01 (`earliest_verified()`); 24 reviews are recorded. Sources are
news reports of IDX announcements (prefixed `news:`) because idx.co.id was unreachable from
this machine; nobody has checked them against IDX's own PDFs.

`src/universe.py` API: `get_universe()`, `members_on(d)`, `current_members()`,
`members_from(d)` (current plus announced), `members_during(a, b)`, `all_tickers()`,
`is_member(t, d)`, `membership(t)`, `sector_of`, `name_of`, `sector_peers_on`,
`earliest_verified()`, `latest_effective()`, `review_staleness(today)`.
`config.TICKERS`/`SECTORS`/`TICKER_SEARCH_TERMS` remain as import-time compatibility views;
new code asks the universe, because a long-running process would otherwise hold a stale list.

### 3.3 What each task changed (commits on the branch)

| Task | Commit(s) | Change and reason |
|---|---|---|
| 1 | `4e653a3`, `e84890f`, `2044598` | `src/universe.py` with validation and ticker normalisation |
| 2 | `95a5f7c` | The three CSVs, seeded from news reports of 24 IDX announcements |
| 3 | `e359a9d` | `config.py` derives its lists from the universe |
| 4 | `76aeeba`, `a9f1476` | Ingest every listed ticker; backfill new entrants from 2020; keep the CSV's two-level header |
| 5 | `c609a99` | Cross-stock breadth/advance-decline/sector features computed over the members **on each date**, not today's list (no look-ahead) |
| 6 | `c2f7503` | Training selects `members_from(today)` by default; `--all-listed`; `--as-of D --eval-end E` trains everyone who was a member in the evaluation window |
| 7 | `6ebc41b` | The index keeps ex-member models (history), so a backtest of the past can still load them |
| 8 | `2474926`, `68b1bdb` | Serving refuses non-members with a distinct 404 per reason (never a member / left / not yet joined / member without a model), before any network call |
| 9 | `5aaab39`, `386b8d3` | Point-in-time backtest: trade only member days, exit on the last member day, buy-and-hold benchmark over member days only, refuse windows before verified history unless `--allow-survivorship-bias` (then labelled) |
| 10 | `1e889f9` | `scripts/update_universe.py`: apply an announced change at announcement time; validates in a temp dir and writes nothing on failure (exit 2 bad args, 3 validation failed) |
| 11 | `3ac66be` | Remaining call sites (`cli.py`, `predict.py`, seed/quick scripts, news sentiment, `start.bat`) ask the universe; `cli.py status` reports members without models and overdue reviews; `cli.py backtest` passes `--start` again |
| 12 | `7b0ed9b`, `c9a0e44` | The real retrain and the re-measurement (below), plus a bug fix it exposed |

Process: each task was implemented by a fresh subagent, reviewed by another, fixed in a
loop, and logged. Every task review ended Approved with no Critical or Important findings
left open.

### 3.4 Task 12: the real run and the results

The run on 2026-12-09: ingest (WSKT and SRIL have no Yahoo data, "possibly delisted");
full feature build (126,315 rows × 193 columns, about 2 minutes per ticker, almost all of it
network waiting, not CPU); `train.py --parallel --all-listed` (81 of 83 trained, about 19
minutes); index rebuild (all 45 current members resolve); a holdout fleet trained only on
data up to 2025-06-12 for the 57 tickers that were members during 2025-06-16..2026-06-12;
backtests at 0, 10 and 25 bps.

Out-of-sample results (`docs/measurement-2026-11-23-point-in-time.md`):

| Slippage per leg | Member-day-weighted return | Unweighted | Avg Sharpe | Beat buy-and-hold |
|---|---|---|---|---|
| 0 bps | +3.51% | +2.79% | 0.49 | 41/57 |
| 10 bps | +1.80% | +1.31% | 0.23 | 38/57 |
| 25 bps | −0.73% | −0.87% | −0.16 | 37/57 |

57 tickers, 10,710 member days, 1,657 trades. **Same conclusion as October: the signal does
not survive realistic costs.** The comparison with October is not controlled: the universe,
the cross-stock feature definition and the selected feature schema all changed. Never quote
in-sample figures as an edge.

### 3.5 Problems found during the run, and what was done

- **The index rebuild kept a random generation.** `scripts/build_model_index.py` assigned
  `entries[ticker] = folder` while scanning folders sorted by random id, so the last folder
  won. After the retrain, 31 of 81 tickers pointed at the October models. Caught by
  `test_distinct_tickers_use_distinct_models`. Fixed in `7b0ed9b`: keep the folder whose
  `MLmodel` has the latest `utc_time_created`. The holdout index was written by training and
  never rebuilt, so the backtest figures were unaffected.
- **The API image was five months old** and lacked `holidays` (needed since October by the
  trading calendar), so the API crash-looped on restart. Rebuilt with `docker compose build
  api`. Code changes need no rebuild (the repo is bind-mounted); dependency changes do.
- **vaderSentiment was not installed in the venv.** Installed (3.3.2) at the user's request.
  Investigation showed no trained model uses the `news_sentiment` column (0 of 45 schemas):
  the build pastes today's single score over every historical row, so per ticker it is a
  constant. Sentiment matters only in serving's probability overlay.
- **The user's news key was for newsdata.io, not newsapi.org.** See 4.2.
- **Cached sentiment failures.** A keyless host run wrote "NEWSAPI_KEY is not set" into the
  shared `data/sentiment/` cache, which the keyed API then replayed. 82 entries were moved
  aside by hand; the final-review fix wave addresses the cause (see 5).

---

## 4. Extra work the user asked for

### 4.1 Grafana dashboard (`acfd500`, `6e38e74`)

Grafana provisions only `monitoring/grafana/dashboards/`. The user's edited v3 dashboard sat
outside that folder and used a `${DS_PROMETHEUS}` export input plus an HTTP datasource
(`CACHE_API`) that was never provisioned. The user's edits were committed unchanged first,
then the file moved to `monitoring/grafana/dashboards/lq45-prediction-system.json`, bound to
the provisioned Prometheus datasource, and set as Grafana's home dashboard. The three cache
panels now read gauges the API exposes on `/metrics` (`prediction_cache_tickers_today`,
`prediction_cache_entries`, `lq45_current_members`), computed at scrape time by the same
function as `GET /cache`, so the two cannot disagree. Verified live: the panels returned the
same numbers as `/cache`.

**Rebuilt around the reader (2026-12-10).** The user's verdict on that dashboard: it said
"4 BUY, 41 SELL" but not which stock was which or how confident. Those figures were request
counters (`stock_predictions_total`): how many BUY answers were served, not how many stocks
are BUY. Now every answered `/predict` is stored as the ticker's latest signal (table
`latest_signal` in `data/prediction_cache.db`, so it survives restarts) and exposed per
ticker by a `_SignalCollector` (`lq45_signal_probability_up`, `..._model_probability_up`,
`..._sentiment`, `..._timestamp_seconds`, all with identical labels: ticker, name, sector,
signal, model_signal, degraded). The top of the dashboard is now: BUY/SELL counts, last
refresh, stale and missing counts, data-gap count; a table with one row per current member
(signal, P(up) bar, strength = distance from 50/50, the model's call before sentiment, news
sentiment, missing data, age) with tooltips on every header; top/bottom 10 and P(up) by
sector; and a "Before you act" panel with the holdout numbers and the warning that P(up) is
a score, not a calibrated hit rate. The request-count panels moved to a collapsed "API
activity" row. The table queries are all wrapped in `sum by (<the six labels>)`, because
Grafana's merge only joins rows with identical label columns. On Docker Desktop for
Windows Grafana did not notice the edited file; `docker compose restart grafana` loads it.

### 4.2 News source switched to newsdata.io (`8a75f23`)

The code called newsapi.org; the user's key is for newsdata.io. The fetcher now calls
`https://newsdata.io/api/1/latest` with the key in the `X-ACCESS-KEY` header (never in a URL
or log), one request per ticker, English only (VADER scores English), and a distinct reason
string per failure (rejected key, plan not allowed, bad request, rate limit vs. credits
exhausted told apart by `results.code`, no articles, and so on). The env var name stays
`NEWSAPI_KEY`; `.env` was never read or edited. Free plan: 200 credits/day, 30 requests per
15 minutes, last 48 hours of news, delayed about 12 hours. Live check: the key is accepted;
TLKM returned a real score (−0.128); BBRI, GOTO, ASII and BBCA found no English articles in
the window and were reported as degraded, not as a neutral 0.0.

### 4.3 One-step daily signals (`scripts/daily_signals.py`, `daily_signals.bat`)

The user cannot run the stack 24/7 and wanted "start the PC and get today's signals". 24/7
or intraday signals would add nothing: the models are trained on daily bars to predict the
next close, so a 10:00 and a 14:00 prediction use the same inputs. The script starts Docker
Desktop if needed, runs ingest, clears today's prediction-cache rows, recreates the API
container, predicts every current member and writes `data/signals/signals-<WIB stamp>.csv`.

Why it clears and recreates: the API reads `stocks.csv` once per process, its containers
have `restart: always` so it starts with Docker before ingest has run, it pre-builds five
rows at startup, and a feature row cached on a WIB day is reused for the rest of that day.
Without the clear-and-restart, a run's signals would mix today's per-ticker download with
yesterday's cross-stock context. A run during the session warns that Yahoo's last bar is
unfinished.

Moving work to GitHub Actions is possible (the feature build is network-bound, so runners
do it as well as this PC) but not done: CI today rebuilds and trains on every push, then
discards the result, and never runs pytest. A scheduled weekly retrain uploading the models
as an artifact and a scheduled post-close signal job are the natural shape. The newsdata.io
key would need to be added as a repository secret by the user.

---

## 5. Final whole-branch review and the fix wave

Verdict on `2d6f64d..8a75f23`: merge with fixes; no Critical; full suite 467 passed. The
Important findings were at the seams between tasks:

- **I1:** a running API loaded `data/universe/` once and never noticed an applied change,
  while the update script said no restart was needed. Fix: `get_universe()` reloads when
  the files' mtimes change; a reload that fails validation keeps the previous universe and
  logs an error.
- **I2:** sentiment failures were cached for 6 hours, including process-local ones ("key not
  set") and with a 7-hour UTC/WIB skew. Fix: never cache process-local failures, cache
  transient ones for 15 minutes or `Retry-After`, store UTC timestamps, label cached reasons.
- **I3:** startup and seeding bursts would exceed 30 requests per 15 minutes. Fix: a
  process-wide limiter that refuses locally with its own reason; feature builds stop
  fetching sentiment (written as 0.0, as CI mode already did).

Plus: a half-applied `update_universe.py` replace now reports itself and prints
`git checkout -- data/universe/` (exit 4); 404 wording names the last member day and the
effective date; request tickers are normalised (`bbca` → `BBCA.JK`); the cache day uses WIB;
`/metrics` registration no longer touches the database at import; wall-clock tests frozen;
`--ticker` with `--eval-end` and no `--as-of` refused; weekend window starts snap forward;
docs corrected; `mlruns/holdout-*/` ignored.

The fix wave is `fa1b388`..`6e6598b` (suite 497 passed). Its re-review confirmed every
finding and found one new Important problem caused by I1: on Windows, a reload that holds a
universe CSV open makes `os.replace` fail, so `update_universe.py` stopped half-applied
(exit 4) in 10 of 25 runs with four concurrent readers. Fixed in `67dd6a5`: retry a
`PermissionError` for up to a second (25 of 25 runs then exit 0), and a failure on the first
file now says nothing was written. Smaller re-review notes were parked as follow-ups (see 7).

---

## 6. Decisions made on the user's behalf (with the cost if wrong)

- AMMN is filed under `tech_other` though it is a miner, kept for consistency with the old
  config and to avoid a further confound in the re-measurement. Cost: its sector-peer
  features use tech peers. Open for the user to change before the next retrain.
- The verified data beats the spec's table: CUAN left and ELSA joined effective 2026-11-02
  (revision Peng-00205). Cost: one wrong member, fixable with `update_universe.py`.
- Review rows: `changes` uses bare codes; spell ends are the trading day before the next
  effective date by our own calendar. Cost: a one-day disagreement with IDX on a closure our
  calendar lacks.
- Backtest buy-and-hold counts member days only. For an always-member ticker it equals the
  old figure, so October's report stays comparable.
- Serving refuses an entire batch if any ticker is unservable (404 naming the first), rather
  than returning partial results.
- `cli.py backtest` defaults `--start` to `earliest_verified()`.
- `update_universe.py` is strict: refuses non-trading effective dates, `announced >
  effective`, duplicate effective dates, removing a non-member, adding a current member, and
  a sector that contradicts `securities.csv`.
- Feature builds no longer fetch news sentiment (final review I3). Training never had
  meaningful sentiment anyway.
- Tuning newsdata.io search terms is left as a follow-up (see 7).

---

## 7. Open items and follow-ups

1. **Merge the branch.** After the fix wave is re-reviewed and the suite passes, the user
   decides: local merge to `main` (their choice last time), a PR, or keep the branch.
2. **Sentiment coverage is thin.** Multi-word queries such as "GoTo Gojek Tokopedia
   Indonesia" and the 48-hour English-only window find nothing for most tickers, so most
   predictions carry `degraded: ["sentiment"]`. Shorter names, title matching or an
   Indonesian-language model would help.
3. **The strategy does not beat costs.** The next experiment should lower turnover (longer
   horizon, cross-sectional ranking, less frequent rebalancing) or add information the
   price-derived features lack.
4. **Feature build speed** (~2 min per ticker) is network waiting on sources that time out
   (idx.co.id was unreachable). Stop retrying sources that always fail. Colab would not help:
   the work is network-bound, not CPU-bound.
5. The first prediction after each API restart has reported `degraded: ["macro"]` (USD/IDR
   fetch) and later ones have not; not investigated.
6. Grafana still uses the compose default `admin`/`admin`; change it.
7. Parked from the fix-wave re-review, each bounded and visible:
   - `refresh_daily_cache` and the macro outcome still roll over on the container's UTC
     day (07:00 WIB) while prediction-cache rows roll over at WIB midnight, so a row built
     00:00–07:00 WIB carries the previous macro refresh. Key it on `wib_today()`.
   - 401/403 newsdata.io answers are cached 15 minutes in the shared `data/sentiment/`
     directory, though they depend on the key, which a host shell and the container may
     hold differently. Do not cache them.
   - With a key set and vaderSentiment missing, every uncached request spends newsdata
     credits whose result cannot be scored. Skip the request when VADER is absent.
   - `Retry-After: 0` or a past date is not cached; a huge value is not capped.
   - README still says "45 models" / "All 45" in four places; training can exceed 45.
   - `cli.py sentiment --all` (README, `cli.py` docstring) does not exist, and
     `cmd_sentiment` prints an unavailable score as "Neutral".
8. `data/raw/ihsg.csv` has uncommitted new rows from the December ingest (data, DVC era);
   `mlruns/holdout-2025-06-12-pit/` is the local holdout fleet.

---

## 8. Where to look

| What | Where |
|---|---|
| Commands, conventions, gotchas | `AGENTS.md` |
| Rescue plan (Phase 1) | `docs/superpowers/plans/2026-10-13-signal-correctness-rescue.md` |
| Universe design and plan (Phase 2) | `docs/superpowers/specs/2026-11-23-dynamic-lq45-universe-design.md`, `docs/superpowers/plans/2026-11-23-dynamic-lq45-universe.md` |
| Measurements | `docs/measurement-2026-10-13.md`, `docs/measurement-2026-11-23-point-in-time.md` |
| Membership data | `data/universe/` (validated by `src/universe.py`) |
| Applying an LQ45 change | `scripts/update_universe.py` (run at announcement), then the retrain chain in `AGENTS.md` |
| Health check | `python cli.py status` (members, models, overdue reviews, API) |
| Today's signals | `daily_signals.bat` (writes `data/signals/signals-<WIB stamp>.csv`) |
| Dashboard | http://127.0.0.1:3000, home dashboard "LQ45 Prediction System" |
| Per-task working notes | `.superpowers/sdd/2026-11-23-dynamic-lq45-universe/` (local, untracked; deleted when the branch is finished — this file carries what matters from it) |

Rules that held throughout: never commit `.env`, `mlflow.db` or `mlruns/**/artifacts/`;
never stage the user's own uncommitted files; use `127.0.0.1`, not `localhost`, on Docker
Desktop for Windows; a test is reported as passing only after it ran in that session.
