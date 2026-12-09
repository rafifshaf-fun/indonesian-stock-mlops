"""Today's BUY/SELL signals in one step: start the stack, refresh prices, ask the API.

    python scripts/daily_signals.py            # or double-click daily_signals.bat

What it does, in order:

1. Starts Docker Desktop if the Docker engine is not answering, and waits for it.
2. Runs ``src/ingest.py`` on the host to append the latest daily prices to
   ``data/raw/stocks.csv``.  A failed ingest is a warning, not a stop: the
   signals are then built on the prices already on disk, and the run says so.
3. Clears today's rows from ``data/prediction_cache.db`` and restarts the API
   container (``docker compose up -d`` then ``--force-recreate api``).  Both are
   needed because the API reads ``stocks.csv`` once per process and, with
   ``restart: always``, comes up with Docker and pre-builds rows from whatever
   prices it had; a row cached today is reused for the rest of the WIB day.
4. Waits for ``/health``, then predicts every current LQ45 member through
   ``POST /predict`` and prints a table.
5. Writes ``data/signals/signals-YYYY-MM-DD-HHMM.csv`` (WIB) with every field,
   including errors and the ``degraded`` components.

When to run it: after the 15:50 WIB close, or before the 09:00 open.  The models
predict the next close from daily bars; during the session Yahoo's latest bar is
unfinished, and the run prints a warning saying so.

Exit codes: 0 every member predicted; 1 Docker or the API never came up (no
signals); 2 signals written but at least one ticker failed.

This prints signals only.  It places no orders.
"""
from __future__ import annotations

import argparse
import csv
import os
import sqlite3
import subprocess
import sys
import time
from datetime import date, datetime
from pathlib import Path
from typing import Callable

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "src"))

from market_calendar import WIB, is_trading_day, sessions_for  # noqa: E402

API = "http://127.0.0.1:8000"
DOCKER_DESKTOP = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) \
    / "Docker" / "Docker" / "Docker Desktop.exe"
CACHE_DB = _REPO / "data" / "prediction_cache.db"
OUT_DIR = _REPO / "data" / "signals"
FIELDS = ["ticker", "signal", "probability_up", "sentiment_score",
          "probability_adjusted", "signal_adjusted", "degraded", "error"]


# ── pure pieces (tested) ──────────────────────────────────────────────────────

def timing(now: datetime) -> tuple[str, str]:
    """Which daily close the signals are built on, as ``(kind, message)``."""
    day = now.date()
    if not is_trading_day(day):
        return ("non_trading",
                f"{day} is not an IDX trading day: signals use the last close and "
                "are for the next trading day.")
    sessions = sessions_for(day)
    if now.time() < sessions[0].start:
        return ("before_open",
                "Before the open: signals use the previous close and are for today.")
    if now.time() > sessions[-1].end:
        return ("after_close",
                "After the close: signals use today's close and are for the next "
                "trading day.")
    return ("in_session",
            "WARNING: the market is open. Yahoo's latest bar is today's unfinished "
            "bar, which the models never saw in training. Run again after 15:50 WIB "
            "for signals on the real close.")


def ensure_docker(daemon_up: Callable[[], bool], start_desktop: Callable[[], None],
                  sleep: Callable[[float], None] = time.sleep,
                  timeout: float = 180, poll: float = 5) -> bool:
    """True once the Docker engine answers, starting Docker Desktop if it does not."""
    if daemon_up():
        return True
    start_desktop()
    waited = 0.0
    while waited < timeout:
        sleep(poll)
        waited += poll
        if daemon_up():
            return True
    return False


def clear_cached_rows(db: Path, day: date) -> int:
    """Delete ``day``'s rows from the prediction cache; return how many went."""
    if not Path(db).is_file():
        return 0
    conn = sqlite3.connect(db)
    try:
        with conn:
            return conn.execute("DELETE FROM cache WHERE date = ?", (str(day),)).rowcount
    except sqlite3.OperationalError:  # no cache table yet
        return 0
    finally:
        conn.close()


def _row(result: dict) -> dict:
    row = {field: result.get(field, "") for field in FIELDS}
    row["degraded"] = ";".join(result.get("degraded") or [])
    return row


def write_signals(results: list[dict], out_dir: Path, now: datetime) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"signals-{now:%Y-%m-%d-%H%M}.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(_row(r) for r in results)
    return path


def format_table(results: list[dict]) -> str:
    lines = [f"{'Ticker':10s} {'Final':5s} {'P(up)':>6s} {'Model':5s} {'Sent':>6s}  Notes",
             "-" * 64]
    for r in results:
        if r.get("error"):
            lines.append(f"{r['ticker']:10s} ERROR  {str(r['error'])[:48]}")
            continue
        notes = "degraded: " + ", ".join(r["degraded"]) if r.get("degraded") else ""
        lines.append(f"{r['ticker']:10s} {r.get('signal_adjusted') or r.get('signal', '?'):5s} "
                     f"{r.get('probability_adjusted', r.get('probability_up', 0)):6.1%} "
                     f"{r.get('signal', '?'):5s} {r.get('sentiment_score', 0):+6.2f}  {notes}")
    buys = sum(1 for r in results if (r.get("signal_adjusted") or r.get("signal")) == "BUY"
               and not r.get("error"))
    errors = sum(1 for r in results if r.get("error"))
    lines.append("-" * 64)
    lines.append(f"{buys} BUY, {len(results) - buys - errors} SELL, {errors} error(s)")
    return "\n".join(lines)


def run(steps, tickers: list[str], out_dir: Path, now: datetime) -> int:
    print(f"[{now:%Y-%m-%d %H:%M} WIB] {timing(now)[1]}")
    if not steps.ensure_docker():
        print("[FAIL] Docker did not start. Open Docker Desktop and run this again.")
        return 1
    print("[OK]   Docker is running")
    if steps.ingest():
        print("[OK]   Prices updated")
    else:
        print("[WARN] ingest failed: signals use the prices already on disk")
    if not steps.refresh_stack():
        print("[FAIL] docker compose could not start the stack")
        return 1
    if not steps.wait_for_api():
        print(f"[FAIL] the API did not answer at {API}/health "
              "(see: docker compose logs api)")
        return 1
    print(f"[OK]   API is up; predicting {len(tickers)} members (a few minutes)...")
    results = steps.predict(tickers)
    path = write_signals(results, out_dir, now)
    print()
    print(format_table(results))
    print(f"\nSaved {path}")
    print("Signals only: nothing was traded. The holdout test lost money after costs.")
    return 2 if any(r.get("error") for r in results) else 0


# ── the real outside world ────────────────────────────────────────────────────

class RealSteps:
    def __init__(self, skip_ingest: bool = False, timeout: int = 180):
        self.skip_ingest = skip_ingest
        self.timeout = timeout

    @staticmethod
    def _quiet(cmd: list[str], timeout: float) -> bool:
        try:
            return subprocess.run(cmd, cwd=_REPO, capture_output=True,
                                  timeout=timeout).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            return False

    def ensure_docker(self) -> bool:
        def start_desktop():
            if DOCKER_DESKTOP.is_file():
                print("[..]   Starting Docker Desktop (up to 3 minutes)...")
                subprocess.Popen([str(DOCKER_DESKTOP)])
            else:
                print(f"[WARN] Docker Desktop not found at {DOCKER_DESKTOP}")
        return ensure_docker(lambda: self._quiet(["docker", "info"], 30), start_desktop)

    def ingest(self) -> bool:
        if self.skip_ingest:
            print("[..]   Skipping ingest (--skip-ingest)")
            return True
        print("[..]   Fetching the latest prices (about a minute)...")
        return subprocess.run([sys.executable, "src/ingest.py"], cwd=_REPO).returncode == 0

    def refresh_stack(self) -> bool:
        from market_calendar import wib_today
        cleared = clear_cached_rows(CACHE_DB, wib_today())
        if cleared:
            print(f"[..]   Cleared {cleared} cached row(s) built earlier today")
        print("[..]   Starting the stack and restarting the API on the new prices...")
        return (self._quiet(["docker", "compose", "up", "-d"], 300)
                and self._quiet(["docker", "compose", "up", "-d", "--force-recreate", "api"], 300))

    def wait_for_api(self) -> bool:
        import requests
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            try:
                if requests.get(f"{API}/health", timeout=5).status_code == 200:
                    return True
            except requests.RequestException:
                pass
            time.sleep(3)
        return False

    def predict(self, tickers: list[str]) -> list[dict]:
        import requests
        results = []
        for i, ticker in enumerate(tickers, 1):
            print(f"\r       {i}/{len(tickers)} {ticker:10s}", end="", flush=True)
            try:
                r = requests.post(f"{API}/predict", json={"ticker": ticker}, timeout=180)
                if r.status_code == 200:
                    results.append(r.json())
                    continue
                try:
                    detail = r.json().get("detail", "")
                except ValueError:
                    detail = r.text[:200]
                results.append({"ticker": ticker, "error": f"HTTP {r.status_code}: {detail}"})
            except requests.RequestException as exc:
                results.append({"ticker": ticker, "error": f"request failed: {exc}"})
        print()
        return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("tickers", nargs="*",
                        help="tickers to predict (default: every current LQ45 member)")
    parser.add_argument("--skip-ingest", action="store_true",
                        help="use the prices already on disk")
    parser.add_argument("--out", type=Path, default=OUT_DIR,
                        help=f"where to write the CSV (default {OUT_DIR})")
    args = parser.parse_args(argv)

    from universe import get_universe
    tickers = args.tickers or get_universe().current_members()
    return run(RealSteps(skip_ingest=args.skip_ingest), tickers, args.out,
               datetime.now(WIB))


if __name__ == "__main__":
    sys.exit(main())
