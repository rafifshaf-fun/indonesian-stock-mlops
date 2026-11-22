# Dynamic LQ45 universe: design

Date: 2026-11-23. Status: approved 2026-11-23.

## Why

The ticker universe is a hard-coded list in `src/config.py` ("as of February 2026"). LQ45 is
reviewed every quarter (evaluation in January, April, July and October, effective on the first
trading day of February, May, August and November), and IDX also makes changes between reviews.
On 18 November 2026, for example, MAPI, NCKL and PGEO were replaced by ERAA, GGRM and PWON after
they entered the High Shareholding Concentration list. Nobody updated the list, so it has rotted:
compared with the LQ45 effective 18 November 2026, **11 of the project's 45 tickers are no longer
members and 11 current members are missing.**

| In the project, no longer in LQ45 | In LQ45, missing from the project |
|---|---|
| ARTO, BREN, BRIS, CTRA, JSMR, MAPA, MAPI, PGEO, SIDO, SMRA, TOWR | BUMI, CUAN, DEWA, EMTK, ERAA, ESSA, GGRM, HRTA, INDY, PWON, WIFI |

The list above is from news coverage (Kontan, 12 Nov 2026), not the IDX announcement itself;
step 1 of the build verifies it.

A fixed list causes three problems:

1. Serving predicts stocks that have left the index and has no models for the ones that joined.
2. Each change means hand-editing a Python file in about 20 places' worth of call sites, so it does
   not happen.
3. Backtests run today's (or February's) members over all of history. That is survivorship bias:
   it tests on stocks partly because they did well enough to be in the index later.

## What the user decided

- When a stock leaves LQ45: **stop predicting it, keep its history.**
- When a stock joins: **train a model for it.**
- The file layout and everything else is left to the builder (this document's calls are marked).

## Goals

- Membership is **data with dates**, not code. "Who was in LQ45 on date D" has one answer, read
  from one place.
- Applying a published change is one command plus the existing retrain steps, and it validates
  itself.
- The project notices when the membership file is out of date, instead of rotting silently.
- Backtests and the holdout evaluation use point-in-time membership.

## Non-goals

- Scraping idx.co.id automatically. The site sits behind Cloudflare, and the scrapers that get
  through do it by faking a browser's TLS fingerprint. Changes are entered by hand from the IDX
  announcement, about four times a year.
- Tracking index weights, IDX30 or IDX80.
- Changing the model design (per-ticker XGBoost/LightGBM). A pooled or cross-sectional model is
  a separate project. This one is a prerequisite for it.

## Anti-goals (would be a failure even if it works)

- An ex-member that silently keeps getting predictions, or a new member that silently has none.
  Both must be visible: in the API response, at startup, and in `cli.py status`.
- Deleting an ex-member's price history, features or model. Old models stay on disk and in
  MLflow. They are needed for backtests and for a stock that rejoins.
- A membership file that is wrong without the project noticing. It must validate on every load.

## Design

### 1. Membership as data (my call)

Two committed CSV files under a new `data/universe/` directory. They are small, change by hand
and must be reviewable in a diff, so they go in git, not DVC.

`data/universe/securities.csv`: one row per stock that has ever been a member.

```
ticker,name,sector
GOTO.JK,GoTo Gojek Tokopedia,tech_other
```

`data/universe/lq45_membership.csv`: one row per continuous membership spell.

```
ticker,start,end,source
GOTO.JK,2022-05-??,,<announcement reference>
MAPI.JK,2020-02-03,2026-11-17,<announcement reference>
```

- `start` is the first trading day as a member, `end` the last (inclusive). An empty `end` means
  still a member. A stock that leaves and rejoins has two rows.
- `source` is required. It names the IDX announcement (number or URL), or the news article when
  that is the only source; a news source is flagged so it can be upgraded later.
- `sector` uses the project's existing seven buckets (`banking`, `energy_mining`, `telco`,
  `consumer`, `infra_construction`, `conglomerate_auto`, `tech_other`). Sector belongs to the
  stock, not the spell, which is why it lives in `securities.csv`.

A third file records each review, including reviews that changed nothing. That is what lets the
project tell "nobody checked" apart from "checked, nothing changed":

`data/universe/lq45_reviews.csv`

```
effective,announced,source,changes
2026-11-18,2026-11-11,<ref>,"-MAPI -NCKL -PGEO +ERAA +GGRM +PWON"
```

### 2. One module reads it (my call)

New `src/universe.py`, the only code that reads these files:

- `members_on(date) -> list[str]`: point-in-time members.
- `current_members() -> list[str]`: members on today's WIB trading date. Evaluated per call, not
  cached at startup, so a future-dated change takes effect in a running API on its effective day.
- `members_from(date) -> list[str]`: members on `date` plus every stock with a spell starting
  after it (announced, not yet effective). Training and ingest use this, so incoming members are
  fetched and trained before they are served.
- `members_during(start, end) -> list[str]`: every stock that was a member on any day in the
  range. The holdout evaluation uses this.
- `all_tickers() -> list[str]`: every ticker in `securities.csv`.
- `sector_of(ticker) -> str` and `sector_peers_on(ticker, date) -> list[str]`.
- `membership(ticker) -> list[spell]`, used for error messages ("left LQ45 on 2026-11-17").
- `validate()`, run on every load and raising on failure: spells for one ticker do not overlap;
  every membership ticker is in `securities.csv` with a known sector; **exactly 45 members on
  every trading day from the earliest spell to the latest effective date in the file** (so an
  announced future change is checked too); every review row's changes match the spells.
- `review_staleness(today)`: the expected quarterly effective dates that have passed with no
  review row on or after them.

`config.TICKERS` and `config.SECTORS` stay as names so the 20-odd call sites keep working, but
become derived from `universe` (current members; sector map built from `securities.csv`). Each
call site is then moved to the function it actually means; see the table below. The real
`TICKERS` list and the `SECTORS` dict literals are deleted, so there is one source.

### 3. What each part of the pipeline uses

| Part | Uses | Behaviour change |
|---|---|---|
| `src/ingest.py` | `all_tickers()` | Keeps fetching ex-members' prices (cheap, and a rejoining stock has no gap) (my call). A ticker with no rows yet is backfilled from `START_DATE`; today the incremental fetch would give a new ticker only the days since the last update. |
| Features (`build_feature_set`) | `all_tickers()` | Builds rows for every ticker, so new entrants have training history and ex-members stay available to backtests. |
| Cross-stock features (`features/market.py`) | `members_on(date)`, `sector_peers_on(ticker, date)` | Sector peers **and** `market_breadth` / `market_advance_decline` are computed over the members **on that row's date**, on both the training and the serving path (my call). Today breadth uses whatever ticker list is passed in; with `all_tickers()` that would be a train/serve skew. This changes feature values for everyone, so it needs a full retrain. |
| SHAP feature selection (`select_global_feature_schema`) | member-dated rows | The shared schema is selected from rows where the ticker was a member on that date, restricted to the tickers being trained and, for a holdout, to rows on or before the cutoff (my call). |
| `src/train.py` | `members_from(today)` by default | Current and announced members get models. A ticker below `TRAINING_CONFIG["min_rows"]` of history is skipped with a warning naming it. `--ticker X` still trains anything in `securities.csv`. Routine retrains do not cover ex-members. `--as-of D --eval-end E` trains `members_during(D+1, E)`, so the holdout fleet includes stocks that left during the evaluation window (my call). |
| Model index | unchanged mapping | Keeps entries for every ticker that has a model, ex-members included. The universe decides what is served, not the index. |
| `src/serve.py` | `current_members()` | `/predict` for an ex-member returns 404 with a detail naming its exit date. A ticker never in `securities.csv` stays a plain 404. A current member with no model (new entrant not yet trained, or too little history) returns 404 naming that reason. `/tickers`, warm-up and batch use current members. Startup logs one `warning` listing current members without a model, and one if `review_staleness` is non-empty. |
| `src/backtest.py` and the holdout evaluation | `members_on(date)` | A ticker's rows are only traded on dates it was a member. A position open on a ticker's last membership day is closed at that day's close (my call). The 100-row guard counts the ticker's feature history, not its member days, so a short spell is traded and reported rather than dropped (dropping it would bring survivorship bias back). The headline average weights each ticker by its member days in the window; the unweighted per-ticker mean is printed beside it for comparison with `docs/measurement-2026-10-13.md` (my call). The summary states the date range the membership file covers. A window that starts before the file's earliest verified date is refused unless `--allow-survivorship-bias` is passed, and then says so in the output. |
| `cli.py status` / `list`, `start.bat`, `scripts/seed_metrics.py`, `scripts/quick_predict.py`, `predict.py` | `current_members()` | `status` adds the staleness check and the "members without a model" count. |

### 4. Applying a change (my call)

New `scripts/update_universe.py`:

```powershell
.\venv\Scripts\python.exe scripts/update_universe.py --effective 2027-02-02 --announced 2027-01-27 `
    --source "<IDX announcement ref>" --remove XXXX --add YYYY:consumer --add ZZZZ:banking
.\venv\Scripts\python.exe scripts/update_universe.py --effective 2027-02-02 --announced 2027-01-27 `
    --source "<ref>" --no-change
```

Run it **when the change is announced**, not on the effective day (my call). IDX announces about a
week ahead, so the retrain finishes before the change takes effect and new members never sit at
"no model". Serving switches on the effective day by itself (`current_members()` reads the date).

It closes the leaving spells (`end` = the trading day before `effective`), opens new ones, adds
new stocks to `securities.csv`, writes the review row, runs `validate()`, and refuses to write if
validation fails. It does not fetch or train. It prints the follow-up steps, which are the
existing weekly-retrain commands: ingest (which now backfills the new tickers), features, train,
rebuild the index, restart the API. AGENTS.md's command list gets this as "Universe change".

### 5. Building the history (part of the build)

Point-in-time backtests need membership back to the start of the training data (2020-01-01).
That is about 24 reviews to transcribe. Order of work:

1. Verify the current composition (effective 18 Nov 2026) against the IDX announcement.
2. Enter every change back to at least 2025-06-01, which covers the existing holdout window
   (2025-06-16 to 2026-06-12). This is the minimum to ship.
3. Extend back to 2020-01-01. Until it is done, the earliest verified date is recorded and
   backtests before it need the explicit flag.

### 6. First application

After the module exists, apply the real current state: the 11 departures and 11 arrivals in the
table above, with sectors for the arrivals (my proposal, to be confirmed when entering):
BUMI, CUAN, DEWA, ESSA, INDY `energy_mining`; ERAA, GGRM, HRTA `consumer`; PWON
`infra_construction`; EMTK `tech_other`; WIFI `telco`. Seed the files from the dated history
(section 5), so the 11/11 difference falls out of real review rows rather than one synthetic
change. Then ingest, rebuild features in full mode, and retrain **once over every stock in
`securities.csv` with enough history**, ex-members included (my call). The cross-stock feature
change alters every column's meaning, so this keeps the whole production fleet on one schema and
lets in-sample backtests still run on ex-members. Later routine retrains cover only
`members_from(today)`. Then rebuild the index, retrain the holdout fleet with
`--as-of 2025-06-12 --eval-end 2026-06-12`, and re-run the holdout measurement with
point-in-time membership. That measurement will differ from
`docs/measurement-2026-10-13.md` and is reported alongside it, not over it.

## Tests that will move

- The per-ticker pins in `tests/test_audit_regressions.py` (`TRAINING_ALL_NAN_BY_TICKER`,
  `WINDOW_ALL_NAN_BY_TICKER`, `REVIVED_BY_SERVING`) name tickers. After the retrain they are
  re-measured and replaced, not merged.
- Tests that assume exactly 45 mapped models, or name a ticker that leaves (for example a fixture
  built on `BBCA.JK` is fine; one built on `MAPA.JK` is not), are updated to use current members.
- New tests: `validate()` rejecting each kind of bad file; `members_on` at spell boundaries;
  serving's three distinct 404 reasons; ingest backfilling a new ticker from `START_DATE`;
  backtest refusing a pre-coverage window and closing a position at a member's exit.

## Left to the builder

- Exact column types and CSV parsing details, and whether `universe` caches the parsed files.
- How `config.TICKERS`/`SECTORS` are derived without an import cycle (`config` currently also
  installs logging).
- Function signatures beyond the names above, and the wording of messages.
- How the historical membership is researched, as long as every spell carries a source.

## Order relative to other work

The signal-correctness rescue branch lands first. This work starts on a new branch from `main`.
