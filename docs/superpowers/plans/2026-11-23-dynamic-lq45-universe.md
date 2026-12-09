# Dynamic LQ45 Universe Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the hard-coded 45-ticker list with dated LQ45 membership data, so ex-members stop being served, new members are fetched and trained, and backtests are point-in-time.

**Architecture:** Three committed CSVs under `data/universe/` are read by one module, `src/universe.py`, which answers every "who is in LQ45 on date D" question and validates the files on load. `config.TICKERS`/`SECTORS` become views derived from it, and each pipeline stage (ingest, cross-stock features, SHAP selection, training, the model index, serving, the backtest, the CLI) is moved onto the query it actually means. A script applies announced changes.

**Tech Stack:** Python 3.11.6 (`venv\Scripts\python.exe`), pandas 2.3.3, FastAPI, XGBoost/LightGBM, MLflow 3.13.0, pytest with `filterwarnings = ["error"]`.

**Spec:** `docs/superpowers/specs/2026-11-23-dynamic-lq45-universe-design.md`. Read it before any task; this plan argues from it.

## Global Constraints

- Membership data lives in `data/universe/` and is tracked in **git**, not DVC.
- `INDEX_SIZE = 45`. Validation requires exactly `INDEX_SIZE` members on every IDX trading day from the earliest spell to the latest effective date in the file.
- Spell dates are ISO `YYYY-MM-DD`; `start` and `end` are both **inclusive**; an empty `end` means "still a member".
- `source` is required on every spell and review row. A news-only source is prefixed `news:`.
- Sectors are exactly the seven existing buckets: `banking`, `energy_mining`, `telco`, `consumer`, `infra_construction`, `conglomerate_auto`, `tech_other`.
- "Today" is the **WIB** date (`market_calendar.wib_today()`), never the host's local or UTC date.
- Nothing deletes an ex-member's prices, features, model folder or MLflow run.
- Tests make no network calls. Patch `yf.download` and the fetchers as the existing suite does.
- `src/universe.py` must not import `config` (config imports it, and config installs logging).
- Commit messages are prefixed `feat:`, `fix:`, `refactor:`, `docs:`, `test:`, `perf:`, `chore:`, and end with the `Co-Authored-By` line.
- Run the full suite after every task: `.\venv\Scripts\python.exe -m pytest -q`. Expected: all pass, no warnings.

## Review Focus

1. **A request on a weekend or holiday next to an effective date.** Spells change on trading days, so on the Sunday between an exit (`end` = Friday) and an entry (`start` = Monday) a naive calendar lookup returns 44 members. `members_on(d)` for a non-trading `d` must answer for the latest trading day on or before `d`, and `current_members()` uses the WIB date. Test in Task 1.
2. **A stock that leaves and rejoins** (two spells). `members_on` in the gap must exclude it, `membership()` must list both spells, and ingest must keep fetching it through the gap so there is no hole in its prices. Tests in Tasks 1 and 4.
3. **An announced change before its effective date.** Serving must not serve the incoming stock yet; training and ingest must already include it. Test in Tasks 1 and 8.
4. **A new ticker that Yahoo returns no data for** (new listing, renamed code). Ingest's backfill must not crash or wipe `stocks.csv`; training skips it with a warning; serving answers the "no model yet" 404. Tests in Tasks 4 and 8.
5. **Membership files saved by Excel** (UTF-8 BOM, CRLF line endings, trailing spaces in cells). The loader must parse them identically. Test in Task 1.

---

### Task 1: The universe module

**Files:**
- Create: `src/universe.py`
- Test: `tests/test_universe.py` (builds small synthetic CSVs in `tmp_path`; uses `index_size=3`)

**Interfaces:**
- Consumes: `market_calendar.is_trading_day(d: date) -> bool`, `market_calendar.wib_today() -> date`.
- Produces (all later tasks use these exact names):
  - `INDEX_SIZE: int = 45`, `DEFAULT_ROOT = pathlib.Path("data/universe")` (resolved against the repo root, not the CWD).
  - `@dataclass(frozen=True) class Spell: ticker: str; start: date; end: date | None; source: str`
  - `class UniverseError(ValueError)`.
  - `class Universe:` with
    - `@classmethod load(cls, root: pathlib.Path = DEFAULT_ROOT, *, index_size: int = INDEX_SIZE) -> Universe` (validates; raises `UniverseError` naming the file, row and rule).
    - `members_on(d: date) -> list[str]` (sorted; a non-trading `d` answers for the latest trading day on or before it).
    - `current_members() -> list[str]` = `members_on(wib_today())`.
    - `members_from(d: date) -> list[str]` = members on `d` plus every ticker with a spell starting after `d`.
    - `members_during(start: date, end: date) -> list[str]`.
    - `all_tickers() -> list[str]` (every row of `securities.csv`).
    - `is_member(ticker: str, d: date) -> bool`.
    - `membership(ticker: str) -> list[Spell]`.
    - `sector_of(ticker: str) -> str`, `name_of(ticker: str) -> str`.
    - `sector_peers_on(ticker: str, d: date) -> list[str]` (members on `d` in the same sector, the ticker itself included if it is a member).
    - `earliest_verified() -> date` (the earliest review's `effective`).
    - `review_staleness(today: date) -> list[date]` (expected quarterly effective dates, first trading day of Feb/May/Aug/Nov, that are after the latest review and on or before `today`).
  - `get_universe() -> Universe`: a module-level cached `Universe.load()`; `reset_universe_cache() -> None` for tests.

- [ ] **Step 1: Write the failing tests** in `tests/test_universe.py`. A `make_universe(tmp_path, securities, spells, reviews, index_size=3)` helper writes the three CSVs. Tests:
  - `test_members_on_respects_inclusive_bounds`: spell `A 2026-01-05..2026-01-09`, then `D` from `2026-01-12`; `members_on(2026-01-09)` contains A, `members_on(2026-01-12)` contains D and not A.
  - `test_non_trading_day_answers_for_the_previous_session`: with that change, `members_on(date(2026,1,11))` (a Sunday) equals `members_on(date(2026,1,9))` and has 3 members.
  - `test_current_members_uses_the_wib_date`: monkeypatch `universe.wib_today` to return a date, assert `current_members() == members_on(that date)`.
  - `test_members_from_includes_announced_entrants` and `test_members_during_includes_mid_window_leavers`.
  - `test_a_rejoining_stock_has_two_spells_and_is_absent_in_the_gap`.
  - `test_sector_peers_are_point_in_time`.
  - One `pytest.raises(UniverseError, match=...)` test per rule: overlapping spells for one ticker; a membership ticker missing from `securities.csv`; an unknown sector; a trading day with 2 or 4 members; a spell with no `source`; a review row whose `changes` disagree with the spells.
  - `test_excel_saved_files_parse_identically`: write the same content with a UTF-8 BOM, CRLF and padded cells; `members_on` results are equal.
  - `test_review_staleness_lists_missed_quarterly_dates`: latest review `2026-08-03`, `today = 2026-11-20` gives `[date(2026,11,2)]` (the first trading day of November 2026); with a review row at `2026-11-02` it is `[]`.

- [ ] **Step 2: Run** `.\venv\Scripts\python.exe -m pytest tests/test_universe.py -v`. Expected: FAIL, `ModuleNotFoundError: No module named 'universe'`.

- [ ] **Step 3: Implement `src/universe.py`.** Read with `pd.read_csv(..., encoding="utf-8-sig", dtype=str, skipinitialspace=True)` and strip every cell. Validation walks trading days with `is_trading_day`. Cache `members_on` per date (the cross-stock features in Task 5 call it once per row).

- [ ] **Step 4: Run** the Task 1 tests, then the full suite. Expected: all pass.

- [ ] **Step 5: Commit** `feat: add a dated LQ45 universe module`.

### Task 2: Seed the real membership history

**Files:**
- Create: `data/universe/securities.csv`, `data/universe/lq45_membership.csv`, `data/universe/lq45_reviews.csv`
- Test: `tests/test_universe_data.py`

**Interfaces:**
- Consumes: `Universe.load()` from Task 1.
- Produces: the committed files every later task reads.

- [ ] **Step 1: Research.** Start from the IDX announcement for the period effective 18 Nov 2026 – 29 Jan 2027 and work backwards through every review and every between-review change. IDX announces evaluations on idx.co.id ("Pengumuman" for IDX80, LQ45 and IDX30). Where the site cannot be read, use Kontan, Bisnis, CNBC Indonesia or Antara and prefix the source with `news:`. Known points to reconcile: effective 2 Feb 2026 BREN in, ACES out (Antara, 27 Jan 2026); effective 2 Nov 2026 SMGR in, SCMA out (Kontan); effective 18 Nov 2026 MAPI, NCKL, PGEO out, ERAA, GGRM, PWON in (Kontan, 12 Nov 2026). The news list for 18 Nov 2026 has an apparent contradiction (SMGR "added" on 2 Nov although it was a member in February); resolve it from the announcement, not by guessing. **Minimum to ship: every change back to 2025-06-01. Target: back to 2020-01-01.** Record the earliest fully verified review as the first row of `lq45_reviews.csv`.
- [ ] **Step 2: Write the three files.** Sectors for the new entrants per the spec: BUMI, CUAN, DEWA, ESSA, INDY `energy_mining`; ERAA, GGRM, HRTA `consumer`; PWON `infra_construction`; EMTK `tech_other`; WIFI `telco`. Existing tickers keep their current `config.SECTORS` bucket. `name` is the company name (move the names from `config.TICKER_SEARCH_TERMS`, where they serve as Google Trends search terms).
- [ ] **Step 3: Write `tests/test_universe_data.py`**: the real files load with `index_size=45`; `members_on(date(2026,11,18))` equals the 45 codes from the verified announcement (with `.JK` suffix); `is_member("GOTO.JK", date(2026,11,23))` is true; `membership("MAPI.JK")[-1].end == date(2026,11,17)`; `earliest_verified() <= date(2025,6,1)`; every spell's `source` is non-empty.
- [ ] **Step 4: Run** the new test and the full suite. Expected: pass.
- [ ] **Step 5: Commit** `feat: seed LQ45 membership history from the IDX announcements`.

### Task 3: Derive `config` from the universe

**Files:**
- Modify: `src/config.py:6-30` (delete the `TICKERS` and `SECTORS` literals), `src/config.py` (`TICKER_SEARCH_TERMS`)
- Modify: `AGENTS.md` (Conventions: delete the "`TICKERS` and `SECTORS` must stay in sync" rule; add "Universe change" to Commands, see Task 10)
- Test: `tests/test_config_universe.py`

**Interfaces:**
- Consumes: `universe.get_universe()`.
- Produces: `config.TICKERS: list[str]` = `current_members()` at import; `config.SECTORS: dict[str, list[str]]` = current members grouped by `sector_of`; `config.TICKER_SEARCH_TERMS` built from `name_of` for `all_tickers()`. These stay for compatibility only; Tasks 4–11 move every call site off them.

- [ ] **Step 1: Failing test** `test_config_views_match_the_universe`: `set(config.TICKERS) == set(get_universe().current_members())`, the `SECTORS` values partition `TICKERS`, and `len(config.TICKERS) == 45`.
- [ ] **Step 2: Run it.** Expected: FAIL (the literal list differs from the real membership).
- [ ] **Step 3: Implement.** No import cycle: `universe` imports only `market_calendar`, pandas and the standard library.
- [ ] **Step 4: Run the full suite.** Tests that hard-code the old 45 will fail. Fix each by switching it to the universe query its code under test will use (for example `tests/test_backtest_contract.py:211` waits for Task 9 and is marked `xfail(strict=True, reason="Task 9")` until then). Do not delete any assertion.
- [ ] **Step 5: Commit** `refactor: derive TICKERS and SECTORS from the universe`.

### Task 4: Ingest every ticker and backfill new ones

**Files:**
- Modify: `src/ingest.py:70-108` (`fetch_and_update`), `src/ingest.py:196-198` (`__main__`)
- Test: `tests/test_ingest_backfill.py`

**Interfaces:**
- Consumes: `get_universe().all_tickers()`.
- Produces: `fetch_and_update(tickers: list[str], path: str) -> None`, unchanged signature. A ticker with no columns in the existing CSV is downloaded from `START_DATE`; the others incrementally as now.

- [ ] **Step 1: Failing tests** (patch `ingest.yf.download` with a fake that records its `start` per call and returns a `group_by="ticker"` frame):
  - `test_a_new_ticker_is_backfilled_from_the_global_start`: existing CSV holds `AAAA.JK` to `2026-11-20`; `fetch_and_update(["AAAA.JK","BBBB.JK"], path)` downloads `BBBB.JK` with `start == START_DATE`, and the saved CSV has both tickers with `BBBB.JK` rows from 2020.
  - `test_an_empty_download_for_a_new_ticker_keeps_the_file`: the fake returns an empty frame for `BBBB.JK`; the saved file still has every `AAAA.JK` row, and a `warning` names `BBBB.JK`.
  - `test_ingest_main_fetches_every_ticker_ever_listed`: the `__main__` block passes `all_tickers()`, so ex-members included.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.** Also replace the emoji in the prints with plain ASCII markers so redirected output on Windows cannot raise `UnicodeEncodeError` (the AGENTS.md `PYTHONUTF8=1` note is then deleted).
- [ ] **Step 4: Run** the task tests and the full suite. Expected: pass.
- [ ] **Step 5: Commit** `feat: ingest every listed ticker and backfill new entrants`.

### Task 5: Point-in-time cross-stock features

**Files:**
- Modify: `src/features/market.py:84-190` (`compute_cross_stock_features`)
- Modify: `src/features/pipeline.py:394-466` (`build_feature_set`), `scripts/ci_features.py`
- Modify: `src/serve.py:712-722` (`load_universe_context`), `src/serve.py:855-877` (the cross-stock call)
- Test: `tests/test_cross_stock_point_in_time.py`; existing `tests/test_serve_parity.py` must still pass

**Interfaces:**
- Consumes: `Universe.members_on`, `Universe.sector_peers_on`.
- Produces: `compute_cross_stock_features(df: pd.DataFrame, ticker: str, all_ticker_data: dict[str, pd.DataFrame], universe: Universe) -> pd.DataFrame`. The fourth parameter changes from the ticker list to the universe. On each row date `d`, breadth and advance-decline count only `members_on(d)` (denominator: members on `d` that have a close on `d`), and sector columns use `sector_peers_on(ticker, d)`. `build_feature_set(raw_path, output_path, tickers, mode)` keeps its signature; callers pass `all_tickers()`.

- [ ] **Step 1: Failing tests** on a synthetic 4-ticker universe (`index_size=3`; ticker `D` replaces `C` on day 6):
  - `test_breadth_counts_only_members_on_each_date`: on day 3 `D` rises but is not a member, and breadth equals the members' up-fraction.
  - `test_sector_peers_change_with_membership`: `sector_return_1d` for `A` on day 7 averages `A` and `D`, not `C`.
  - `test_training_and_serving_compute_the_same_last_row`: `build_feature_set` on the synthetic CSV and serving's windowed call produce an identical final row for every cross-stock column.
- [ ] **Step 2: Run them.** Expected: FAIL (the signature takes a list).
- [ ] **Step 3: Implement.** Serving's `load_universe_context` loads OHLCV for `all_tickers()` (non-members are still needed as inputs on dates they were members). Keep the bounded `CROSS_STOCK_WINDOW_ROWS` tail on the serving path.
- [ ] **Step 4: Run** the task tests, `tests/test_serve_parity.py` and the full suite. Expected: pass.
- [ ] **Step 5: Commit** `feat: compute cross-stock features over point-in-time members`.

### Task 6: Training on the right tickers and rows

**Files:**
- Modify: `src/train.py:350-423` (`select_global_feature_schema`), `src/train.py:866-950` (argument parsing and ticker selection)
- Test: `tests/test_train_universe.py`

**Interfaces:**
- Consumes: `Universe.members_from`, `Universe.members_during`, `Universe.is_member`.
- Produces:
  - `select_global_feature_schema(features_path=None, *, use_shap=True, top_k=SHAP_TOP_K, as_of=None, tickers: list[str] | None = None) -> list[str]`: pools only rows of `tickers` dated on days that ticker was a member (and on or before `as_of`). `tickers` is part of the cache key.
  - CLI: default tickers `members_from(wib_today())`; new `--eval-end YYYY-MM-DD`, valid only with `--as-of`, selects `members_during(as_of + 1 day, eval_end)`; `--all-listed` selects `all_tickers()` (used once in Task 12); `--ticker X` accepts any ticker in `securities.csv` and refuses one that is not with exit code 2.
  - A ticker with fewer than `TRAINING_CONFIG["min_rows"]` rows is skipped with a `warning` naming it and its row count; the run still succeeds for the others.

- [ ] **Step 1: Failing tests:** `test_schema_pool_is_member_rows_of_the_trained_tickers` (a synthetic pool where non-member rows carry a column that would otherwise be selected); `test_default_tickers_include_announced_entrants`; `test_eval_end_trains_everyone_who_was_a_member_in_the_window`; `test_eval_end_without_as_of_is_refused`; `test_unknown_ticker_is_refused`; `test_short_history_ticker_is_skipped_with_a_warning`.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.** The parallel path must forward the ticker list and the new arguments; check that the `loky` workers receive them, as Task 3.3 of the rescue did for `--as-of`.
- [ ] **Step 4: Run** the task tests and the full suite.
- [ ] **Step 5: Commit** `feat: train current and announced members on member-dated rows`.

### Task 7: The model index keeps ex-members

**Files:**
- Modify: `scripts/build_model_index.py:120-180`
- Modify: `tests/test_index_rebuild.py:150-200`

**Interfaces:**
- Consumes: `Universe.all_tickers`, `Universe.members_from`.
- Produces: the index maps every ticker in `all_tickers()` that has a model. The exit code and the "missing" report count only `members_from(wib_today())` without a model. A run's ticker outside `all_tickers()` is still left unresolved with a warning.

- [ ] **Step 1: Failing tests:** `test_an_ex_member_model_stays_in_the_index`; `test_a_member_without_a_model_fails_the_rebuild`; `test_an_ex_member_without_a_model_does_not`.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.** Update the existing assertions in `tests/test_index_rebuild.py` that use `len(config.TICKERS)` to use the universe query the script now uses.
- [ ] **Step 4: Run** the full suite.
- [ ] **Step 5: Commit** `feat: keep ex-member models in the index`.

### Task 8: Serving answers by membership

**Files:**
- Modify: `src/serve.py` (startup at `:95-117`, `load_best_model` at `:630-652`, `/tickers` at `:952`, `/predict` at `:1181`, `/predict/batch` at `:1350`, warm-up at `:137`, `/cache` coverage at `:1177`)
- Test: `tests/test_serve_universe.py`

**Interfaces:**
- Consumes: `get_universe()`, `Universe.current_members`, `Universe.membership`, `Universe.members_from`, `Universe.review_staleness`.
- Produces: `def _require_servable(ticker: str) -> None` called first in `/predict` and in each batch item, raising `HTTPException(404)` with exactly one of these details:
  - `"Unknown ticker {ticker}: it has never been an LQ45 member"`.
  - `"{ticker} left LQ45 on {end}; predictions stopped"` (`end` = last spell's end).
  - `"{ticker} joins LQ45 on {start}; predictions start then"` (announced, not yet effective).
  - From `load_best_model` when a current member has no model: `"{ticker} is an LQ45 member but has no trained model yet"`.
  - Membership is evaluated per request. `/tickers`, warm-up and `/cache` coverage use `current_members()`. Startup logs one `warning` listing current members with no mapped model, and one naming each date from `review_staleness(wib_today())`.

- [ ] **Step 1: Failing tests** via `TestClient` (not as a context manager, as `tests/test_api_end_to_end.py` does) on a synthetic universe: one test per 404 detail above; `test_the_switch_happens_on_the_effective_day_without_a_restart` (patch `wib_today` across the effective date between two requests); `test_tickers_lists_current_members`; `test_startup_warns_about_members_without_models_and_stale_reviews`; `test_batch_with_an_ex_member_returns_404_naming_it`.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the task tests, `tests/test_api_end_to_end.py` and the full suite.
- [ ] **Step 5: Commit** `feat: serve only current LQ45 members, with distinct 404 reasons`.

### Task 9: Point-in-time backtest

**Files:**
- Modify: `src/backtest.py:234-430` (`backtest_ticker`), `src/backtest.py:554-700` (`run_backtest` and its summary), `src/backtest.py:770-810` (CLI)
- Modify: `tests/test_backtest_contract.py:211` (remove the Task 3 `xfail`)
- Test: `tests/test_backtest_point_in_time.py`

**Interfaces:**
- Consumes: `Universe.is_member`, `Universe.members_during`, `Universe.earliest_verified`.
- Produces:
  - In `backtest_ticker`, a day where the ticker is not a member forces the signal flat. A position open on the last member day is sold at that day's close with normal sell costs. The 100-row guard is unchanged (it counts windowed rows). A ticker with zero member days in the window is skipped with reason `"not an LQ45 member at any point in the window"`.
  - Metrics gain `member_days: int`.
  - `run_backtest(tickers=None, ..., start=None, end=None, allow_survivorship_bias: bool = False)`: `tickers=None` means `members_during(start, end)`. A `start` earlier than `earliest_verified()` (or `start=None`) raises `ValueError` naming the earliest verified date unless `allow_survivorship_bias` is set, in which case every summary line is prefixed `SURVIVORSHIP-BIASED:`.
  - The summary prints the member-day-weighted mean return as the headline and the unweighted per-ticker mean beside it, both labelled.
  - CLI flag `--allow-survivorship-bias`.

- [ ] **Step 1: Failing tests:** `test_no_position_is_held_on_non_member_days`; `test_an_open_position_is_closed_at_the_last_member_close`; `test_a_ticker_never_a_member_in_the_window_is_skipped_with_its_reason`; `test_default_tickers_are_everyone_who_was_a_member_in_the_window`; `test_a_window_before_verified_history_is_refused`; `test_the_flag_runs_it_and_labels_every_line`; `test_headline_is_weighted_by_member_days` (two tickers, 200 and 50 member days, returns 10% and -10%: weighted 6.0%, unweighted 0.0%).
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the full suite.
- [ ] **Step 5: Commit** `feat: make the backtest point-in-time over LQ45 membership`.

### Task 10: Applying a change

**Files:**
- Create: `scripts/update_universe.py`
- Modify: `AGENTS.md` (Commands: add "Universe change"), `README.md` (operations section)
- Test: `tests/test_update_universe.py`

**Interfaces:**
- Consumes: `Universe.load` and its validation.
- Produces: `main(argv: list[str] | None = None) -> int` with arguments `--effective YYYY-MM-DD` (required), `--announced YYYY-MM-DD` (required), `--source TEXT` (required), repeatable `--remove TICKER`, repeatable `--add TICKER:SECTOR[:NAME]`, and `--no-change`; `--root DIR` for tests. It sets each leaving spell's `end` to the trading day before `effective`, opens new spells at `effective`, adds unseen tickers to `securities.csv`, appends the review row, and validates **before writing**. Exit codes: 0 written, 2 bad arguments, 3 validation failed (nothing written). On success it prints the follow-up commands: ingest, features, `train.py --parallel`, `build_model_index.py`, `docker compose up -d --force-recreate api`.

- [ ] **Step 1: Failing tests:** `test_a_swap_closes_and_opens_spells_on_trading_days` (effective Monday 2027-02-01 closes spells on Friday 2027-01-29); `test_no_change_writes_only_a_review_row`; `test_a_change_that_breaks_the_count_writes_nothing` (byte-compare the files before and after; exit 3); `test_adding_an_unknown_sector_is_refused`; `test_tickers_without_the_suffix_are_normalised` (`ERAA` becomes `ERAA.JK`).
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.** Write all three files through temporary files and rename them into place only after validation passes.
- [ ] **Step 4: Run** the full suite.
- [ ] **Step 5: Commit** `feat: add a validated command to apply an LQ45 change`.

### Task 11: Remaining call sites and status

**Files:**
- Modify: `cli.py:57-126` (`cmd_sentiment`, `cmd_status`, `cmd_list`, `_resolve_tickers`), `predict.py`, `scripts/seed_metrics.py`, `scripts/quick_predict.py`, `src/news_sentiment.py`, `start.bat`
- Test: `tests/test_cli_universe.py`

**Interfaces:**
- Consumes: `Universe.current_members`, `Universe.sector_of`, `Universe.review_staleness`, `model_store.load_model_index`.
- Produces: every listed call site uses `current_members()`. `cli.py list` prints ticker, sector and spell start. `cli.py status` prints, even when the API is down: the count of current members, those without a mapped model (named), and each missed review date from `review_staleness`, using `[WARN]` text markers rather than emoji.

- [ ] **Step 1: Failing tests:** `test_status_names_members_without_models_and_missed_reviews` (API mocked as unreachable; output still has both sections); `test_list_shows_sector_and_start`.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.** After this task, `grep -rn "TICKERS\b" src scripts cli.py predict.py` finds only `config.py` and imports that the compatibility view still serves; list any that remain in the commit message.
- [ ] **Step 4: Run** the full suite.
- [ ] **Step 5: Commit** `refactor: move the remaining call sites onto the universe`.

### Task 12: First application and re-measurement (operational)

**Files:**
- Modify: `tests/test_audit_regressions.py` (`TRAINING_ALL_NAN_BY_TICKER`, `WINDOW_ALL_NAN_BY_TICKER`, `REVIVED_BY_SERVING`, re-measured and replaced)
- Create: `docs/measurement-2026-11-23-point-in-time.md`
- Modify: `AGENTS.md` (measurement note, fleet size)

**Interfaces:**
- Consumes: everything above. No new code.

- [ ] **Step 1: Ingest:** `$env:PYTHONUTF8='1'; .\venv\Scripts\python.exe src/ingest.py`. Expected: the 11 new tickers are backfilled from 2020; `stocks.csv` holds every `all_tickers()` ticker.
- [ ] **Step 2: Full feature build** (writes the parquet that training and the backtest read): `.\venv\Scripts\python.exe -c "import sys; sys.path.insert(0,'src'); from universe import get_universe; from features.pipeline import build_feature_set; build_feature_set('data/raw/stocks.csv','data/processed/features.parquet', get_universe().all_tickers(), mode='full')"`. Expected: rows for every listed ticker. Run it in the background; it takes over an hour.
- [ ] **Step 3: Retrain once over everything listed:** `.\venv\Scripts\python.exe src/train.py --parallel --all-listed`. Expected: every ticker with at least 100 rows trained; skipped ones named. Then `.\venv\Scripts\python.exe scripts/build_model_index.py`. Expected: exit 0.
- [ ] **Step 4: Holdout fleet:** `.\venv\Scripts\python.exe src/train.py --parallel --as-of 2025-06-12 --eval-end 2026-06-12 --model-root mlruns/holdout-2025-06-12-pit/models`, then the backtest at 0, 10 and 25 bps with `--start 2025-06-16 --end 2026-06-12 --model-root mlruns/holdout-2025-06-12-pit/models`. The production fleet's index must be byte-unchanged by this step (hash before and after).
- [ ] **Step 5: Write the report** `docs/measurement-2026-11-23-point-in-time.md`, in the same shape as `docs/measurement-2026-10-13.md`: weighted and unweighted headline, per-ticker member days, and a side-by-side with the 2026-10-13 figures. It must state that the two differ in three ways (universe, cross-stock feature definition, schema) and so are not a controlled comparison.
- [ ] **Step 6: Re-measure the audit pins.** Run `tests/test_audit_regressions.py`. Replace the three per-ticker maps with the measured values and update their evidence tables, following the rule written above `WINDOW_ALL_NAN_BY_TICKER`: replace, do not merge.
- [ ] **Step 7: Full suite and restart.** Run the full suite (expected: all pass). Then `docker compose up -d --force-recreate api` and `python cli.py status` (expected: 45 current members, 0 without a model, no missed reviews).
- [ ] **Step 8: Commit** `chore: apply the November 2026 LQ45 universe and re-measure point-in-time`.
