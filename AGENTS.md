# Project instructions

Indonesian stock (IDX/LQ45) BUY/SELL prediction: yfinance + FRED features →
per-ticker XGBoost/LightGBM models → FastAPI serving → Prometheus/Grafana.
Python 3.11, local venv at `venv/`.

## Commands

- Test: `.\venv\Scripts\python.exe -m pytest` — the suite under `tests/`, configured in
  `pyproject.toml` (`testpaths = ["tests"]`, `pythonpath = ["src"]`, and
  `filterwarnings = ["error"]`, which is deliberate: a stray warning is a failure, so keep the
  output pristine). Six modules still call `warnings.filterwarnings("ignore")` at import time
  (`cli.py`, `predict.py`, `src/train.py`, `src/backtest.py`, `src/ingest.py`,
  `src/news_sentiment.py`); those suppress warnings raised during import/collection, not in tests.
- Lint / Types / Build: none configured. `ruff`, `black` and `pre-commit` are installed and pinned
  in `requirements-dev.txt` but have no configuration, and there is no type checker or build step.
- Full stack: `docker compose up -d`, then `python cli.py status`.
- API only, no Docker (faster dev loop): `python src/serve.py`.
- CLI entry point: `python cli.py {predict,backtest,sentiment,train,serve,status,list}`.
- Today's signals in one step: `daily_signals.bat` (or `python scripts/daily_signals.py
  [TICKERS] [--skip-ingest]`). It starts Docker Desktop if the engine is down, runs ingest on
  the host, deletes today's rows from `data/prediction_cache.db`, recreates the `api` container
  (it reads `stocks.csv` once per process and, with `restart: always`, pre-builds rows from old
  prices when Docker starts), predicts every current member and writes
  `data/signals/signals-<WIB stamp>.csv` (gitignored). Exit 0 all predicted, 1 Docker/API never
  came up, 2 some ticker failed. Run it after the 15:50 WIB close or before the open; in session
  it warns that the last bar is unfinished.
- Daily pipeline: `python src/ingest.py` → `python scripts/ci_features.py`
  → `python scripts/seed_metrics.py`.
- Weekly retrain: the daily steps, then
  `python src/train.py --parallel --features data/processed/features.csv`
  → `python scripts/build_model_index.py`
  → `docker compose up -d --force-recreate api` → `python scripts/seed_metrics.py`.
- Universe change: run `python scripts/update_universe.py --effective D --announced D --source REF
  [--remove T] [--add T:SECTOR[:NAME]] | --no-change` **at announcement**, not on the effective day;
  it validates before writing (exit 2 bad arguments, 3 validation failed, nothing written; exit 4
  a rename into place failed part-way, e.g. a CSV open in Excel: it prints which files were and were
  not replaced, and `git checkout -- data/universe/` restores them before a re-run). Then the
  weekly-retrain chain: ingest → features → `train.py --parallel` → `build_model_index.py` →
  `--force-recreate api`. Serving switches membership on the effective day by itself, with no
  restart: `universe.get_universe()` stats the three CSVs on every call and reloads when one
  changes; an edit that does not validate keeps the previous universe in service and logs one
  `error`. A new entrant's model still needs the retrain chain (the model index loads at startup).
  `config.TICKERS`/`SECTORS`/`TICKER_SEARCH_TERMS` are import-time snapshots; no long-running
  path reads them.
- Validate the compose file with `docker compose config --quiet`.

## Layout

- `src/config.py` — data paths, `FEATURE_FLAGS`, `TRAINING_CONFIG`, `CACHE_CONFIG`.
  `TICKERS`, `SECTORS` and `TICKER_SEARCH_TERMS` are derived from `data/universe/`
  via `src/universe.py` (compatibility views of the current members; new code asks
  the universe). Importing it also installs the root logging config, so import it
  before logging.
- `data/universe/` — three CSVs (securities, LQ45 membership history, index reviews),
  tracked in git and validated on every load. `src/universe.py` is the only reader.
- `src/features/` — feature package. `pipeline.py` is the only orchestrator
  (`build_feature_set`, `engineer_features_for_ticker`); the other modules are
  leaf feature families.
- `src/serve.py` (FastAPI app), `src/train.py` (training), `src/backtest.py`
  (walk-forward), `src/ingest.py` (yfinance fetch), `src/news_sentiment.py`.
- `mlruns/1/models/` — where prediction and backtest code looks for models. The
  path segment `1` is hardcoded in `cli.py`, `predict.py`, `src/serve.py`,
  `src/backtest.py` and three scripts under `scripts/`. Do not renumber it.
- `mlruns/1/models/model_index.json` — the only file under `mlruns/` tracked in
  git; maps ticker → model folder. Every prediction resolves models through it.
- `scripts/` — operational one-offs run by hand or by CI; not imported by `src/`.
- `monitoring/` — Prometheus scrape config plus provisioned Grafana
  datasources and dashboards. Grafana loads only what is in
  `monitoring/grafana/dashboards/`; its home dashboard is
  `lq45-prediction-system.json`, whose cache panels read the
  `prediction_cache_tickers_today`, `prediction_cache_entries` and
  `lq45_current_members` gauges from the API's `/metrics` (Prometheus is the only
  datasource). The JSON files directly under `monitoring/` are not loaded.
  Its top section is the per-stock signal table: every answered `/predict` is stored as
  the ticker's latest signal (`latest_signal` table in `data/prediction_cache.db`, so it
  survives restarts) and exposed as `lq45_signal_probability_up`,
  `lq45_signal_model_probability_up`, `lq45_signal_sentiment` and
  `lq45_signal_timestamp_seconds`, all with the same labels (ticker, name, sector, signal,
  model_signal, degraded — `none` when nothing failed) so Grafana merges them into one row
  per ticker. Ex-members are not exposed. The request-count panels sit in a collapsed
  "API activity" row because they count answers served, not stocks. On Docker Desktop for
  Windows Grafana does not notice an edited dashboard file: `docker compose restart grafana`.
- `app/` — gitignored, holds only a stray `mlflow.db`. Not application code.
- `data/intraday/`, `data/sentiment/`, `data/prediction_cache.db` are caches;
  `data/raw/stocks.csv` and `data/processed/features.csv` are DVC-tracked.

## Conventions

- Adding a feature category takes four edits, not one: a module in
  `src/features/`, a flag in `config.FEATURE_FLAGS`, a call in
  `pipeline.engineer_features_for_ticker`, and a call in
  `serve.build_inference_features`, plus an export from `src/features/__init__.py`.
  A feature flag by itself does nothing.
- `build_feature_set(mode=...)`: `ci` skips `volume_profile` and `google_trends` and
  writes the CSV; `full` writes the parquet. Neither mode fetches news sentiment: the
  `news_sentiment` column is 0.0 in every feature build (newsdata.io serves only current
  headlines, so one score would be pasted over the whole history, and no model schema uses
  the column), and a full build logs that once. Only serving fetches sentiment.
  `scripts/ci_features.py` always uses `mode='ci'`.
- Every external API call is wrapped in try/except with a safe default; a
  sentiment failure must never block a prediction (`serve.py` sentiment overlay)
  — but the fallback must be visible. `PredictResponse.degraded` names every
  component that failed (`["sentiment"]`), the overlay logs at `warning` with the
  reason, and `compute_volume_profile_features`/`build_features` warn when a
  family is omitted. A safe default indistinguishable from a real value is the
  defect.
  A sentiment failure is detected by **reading a status, never by catching an
  exception**: `features.fetchers.fetch_news_sentiment_status(ticker)` returns
  `(score, available, reason)`, because the value-only `fetch_news_sentiment`
  returns the same `0.0` for a missing `NEWSAPI_KEY`, a dead or rejected
  endpoint, a 429 and an absent `vaderSentiment` as it does for neutral news, and
  raises for none of them. An `except` around it is dead code — that was F8. The
  reason is one distinct string per mode, so a 429 is not reported as a dead key.
  News comes from newsdata.io (`NEWSAPI_KEY` holds its key, sent in the `X-ACCESS-KEY`
  header), against a free plan of 200 credits/day and 30 requests per 15 minutes; a 429 is
  told apart by `results.code`. A process-wide limiter sends at most 30 requests per rolling
  15 minutes; past it the request is not sent and the reason says "local newsdata.io budget
  … used; not sent". `data/sentiment/` is shared by host runs and the container, so it
  caches only results true for both: successes, "no articles" and spent daily credits for
  6 hours; every other endpoint failure (rate limit, request exception, 5xx, bad JSON,
  rejected key or request) for 15 minutes, or `Retry-After`; never `NEWSAPI_KEY is not set`,
  a missing `vaderSentiment` or the local budget. Stamps are timezone-aware UTC (a naive
  stamp is expired), and a failure replayed from the cache reads
  `cached since HH:MM UTC: <reason>`.
  "Omitted" means the argument was *not passed*: `build_features`'s
  `google_trend`, `vp_features` and `idx_fundamentals` default to the sentinel
  `features.pipeline._NOT_SUPPLIED`, so an explicit `None` — a deliberate
  absence, which is what serving passes — stays silent while a forgotten family
  warns. Both omit the columns; neither fabricates them.
- `/predict/batch` raises `HTTPException(502, detail=...)` for a ticker that
  cannot be predicted. It used to answer `prediction: 0` (SELL) with
  `probability_up: 0.0` under HTTP 200, which a caller could trade on.
- `drift_warning` and `drift_score` are on every response and are **not
  computed** — hardcoded `false`/`0.0`, with `_compute_psi` never called. They
  are kept for compatibility only; wiring PSI needs a reference distribution.
- Commit style is prefixed: `feat:`, `fix:`, `refactor:`, `docs:`, `perf:`.

## Workflow notes

- **Training ignores freshly rebuilt features by default.** `train.py` defaults
  to `data/processed/features.parquet` and only falls back to the CSV when the
  parquet is *absent*. The daily/CI feature step writes `features.csv`, and
  `start.bat` calls `python src/train.py` with no `--features`, so it retrains on
  the older parquet. Pass `--features data/processed/features.csv`, which is what
  CI does.
- **Which tickers a retrain covers.** `python src/train.py` trains `members_from(today)` — the
  current members plus those already announced. `--all-listed` trains every ticker in
  `securities.csv`, ex-members included; `--as-of D --eval-end E` trains everyone who was a member
  during the evaluation window (`members_during(D + 1 day, E)`); `--ticker X` takes any listed
  ticker. `--as-of` alone keeps the default selection, and `--eval-end` without `--as-of` is
  refused (exit 2). Only the shared SHAP schema pools member-dated rows of those tickers; each
  model still trains on its own full history up to `--as-of`, and a ticker under `min_rows` is
  skipped with a warning naming it and its row count.
- **Model selection is single-path and raises.** `mlruns/1/models/model_index.json` maps the 81
  ever-listed tickers that have data (the last full `--all-listed` retrain trained those; WSKT and SRIL
  have no Yahoo data and are unmapped), and every one of the 45 current members resolves. Selection goes through `src/model_store.py`: an unmapped ticker raises
  `ModelNotFound`, which the API surfaces as a 404 and a startup `warning` names the remedy. The
  "first valid model folder" substitute — which silently served another ticker's model — is
  deleted, along with the backtester's reverse-sorted scan that made the API and the backtest
  disagree. Training is the index's single writer; `python scripts/build_model_index.py`
  rebuilds it by hand. An empty or partial index fails loudly by design.
- **The current signal does not survive IDX costs.** Latest measurement, point-in-time
  (holdout fleet trained with `train.py --as-of 2025-06-12 --eval-end 2026-06-12` into
  `mlruns/holdout-2025-06-12-pit/`, 57 tickers that were LQ45 members at some point in
  2025-06-16..2026-06-12, each evaluated on its member days): +3.51% at 0 bps slippage and −0.73% at
  25 bps (member-day-weighted; unweighted +2.79% / −0.87%), Sharpe 0.49 / −0.16, over 1,657 trades.
  It is **not a controlled comparison** with the earlier figures: universe (45 fixed vs 57
  point-in-time), cross-stock feature definition and SHAP schema all differ. See
  `docs/measurement-2026-11-23-point-in-time.md`. History: the 2026-10-13 run (45 fixed tickers,
  holdout `mlruns/holdout-2025-06-12/`) gave +3.88% at 0 bps and −1.13% at 25 bps over 1,789 trades
  (`docs/measurement-2026-10-13.md`). In-sample figures on the same window (+76%, 98% win rate) are
  memorisation and must never be quoted as an edge. Any model change is judged by the holdout
  path, not by `src/backtest.py` against the production fleet.
- Each model carries a `feature_schema.json` beside its `MLmodel`
  (`mlruns/1/models/<model_id>/artifacts/`), written by training and enforced at load through
  `features.schema.align_to_schema`. A model whose schema names a column the serving builder
  cannot produce fails with `FeatureSchemaError` rather than padding it with `NaN`. Models
  trained before this contract existed are loaded by falling back to the model's own
  `feature_names_in_`, with a `warning` naming the ticker.
- Serving builds features by calling the same I/O-free `features.pipeline.build_features` that
  training uses, so the two paths cannot drift. The `vp_*`, `idn_*` and `google_trend` families
  are deliberately absent at inference — serving cannot produce them without per-request network
  I/O — and are excluded from the feature contract. Serving passes each of them as an explicit
  `None`, which `build_features` reads as "deliberately absent", so a healthy request logs no
  omission warning at all and `degraded` stays `[]`. The omission warning fires only when a caller
  leaves the argument out entirely (the `_NOT_SUPPLIED` sentinel), which is the forgotten-family
  degradation; before the sentinel, serving's two standing omissions warned on every request.
- **`test_no_all_nan_model_feature` moves with the data.** Its `WINDOW_ALL_NAN_BY_TICKER` map
  (`tests/test_audit_regressions.py`) is measured on the last 250 calendar days of the local
  `data/raw/stocks.csv`, so a `src/ingest.py` run can change which tickers it names. The cause is
  real: `ob_nearest_bearish_distance` is NaN at serving when the request window holds no bearish
  order block (the deferred `src/features/ict.py` fix). After an ingest, re-measure the table
  above the map and replace the map; do not widen it.
- Rebuilding the index is mandatory after every retrain, and the API loads it
  once at startup — restart the container (`--force-recreate api`) to pick it up.
- Training the full ever-listed fleet (83 tickers, `--all-listed`; 81 train) took about 19 min with
  `--parallel`, and the 57-ticker holdout fleet about 15 min. `--tune` covers only
  the top-10 tickers and is far slower.
- `--no-shap`, `--no-expand-cv` and `--no-blend` are silently ignored when
  `--parallel` is used: the parallel branch forwards only ticker, `--tune` and
  `--features`, so `train()` falls back to its all-on defaults. Combine those
  flags only on the sequential path.
- CI (`.github/workflows/ci.yml`) is read-only: it declares `permissions: contents: read`, has no
  `git push`, and no longer commits `mlflow.db` or `mlruns/` back to `main`. Actions are pinned by
  commit SHA. `mlflow.db` is untracked, so experiment history is local or Docker-only.
- The `api` container bind-mounts the repo root to `/app`, so it executes host
  code and reads host `data/` and `mlruns/`. Code changes need no image rebuild;
  model-index changes need a container restart; dependency changes
  (`requirements-docker.txt`) need an image rebuild: `docker compose build api`.
- `pip install -r requirements.txt` does **not** install `vaderSentiment` or
  `nltk`; the image uses `requirements-docker.txt`, which does, and CI installs
  both ad hoc. Sentiment degrades to a 0.0 score in a plain venv — visible now
  as `degraded: ["sentiment"]` and a `warning`, not only in the score. The
  reason that warning names depends on what is missing: with no `NEWSAPI_KEY`
  either (the default plain venv) it names the key, because the key is checked
  before the analyser — a request that never leaves the machine cannot be blamed
  on VADER. Set a key and the absent `vaderSentiment` is named instead.
- `.env` (`FRED_API_KEY`, `NEWSAPI_KEY`) is gitignored; `.env.example` is
  committed, exempted from the `.env.*` rule by the `!.env.example` negation, and
  documents both keys with empty values. CI reads `FRED_API_KEY` from the
  Actions secret of the same name. A missing key degrades features to NaN/0
  instead of failing.
- `start.bat`'s menu works: the jump that skipped options 7 (Daily) and 8 (Weekly) is now
  conditional, and the unescaped parentheses that corrupted the `if (...)` blocks are escaped.
  In batch, an unescaped `(` or `)` inside a parenthesised block terminates that block early —
  worth remembering before editing this file.
- DVC tracks `data/raw/stocks.csv` and `data/processed/features.csv`, but the
  configured remote (`../UsersLAdmininstratordvc-storage`) is a mangled local
  path, so `dvc pull` will not resolve until the remote is re-added.
- Use `127.0.0.1`, not `localhost`, for API calls on Docker Desktop Windows.
- No browser UI exists in this repository. The only web surfaces are the MLflow,
  Prometheus and Grafana containers. Do not invoke `ui-ux-pro-max`,
  `apple-design`, or `design-principles` here, and browser verification does not
  apply. Verify the API with `curl`/`python cli.py status` instead.
