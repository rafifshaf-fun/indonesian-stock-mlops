import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import requests
import time

from universe import get_universe

# Every current LQ45 member (the universe decides; no hardcoded list to go stale).
tickers = get_universe().current_members()

print(f"Quick Prediction Test - {len(tickers)} Tickers")
print("=" * 50)

for i, ticker in enumerate(tickers):
    try:
        r = requests.post(
            "http://127.0.0.1:8000/predict",
            json={"ticker": ticker},
            timeout=120,
        )
        if r.status_code == 200:
            d = r.json()
            print(f"[{i+1:2d}/{len(tickers)}] {ticker}: {d['signal']:4s} ({d['probability_up']*100:5.1f}%)")
        else:
            print(f"[{i+1:2d}/{len(tickers)}] {ticker}: FAILED (HTTP {r.status_code})")
    except Exception as e:
        print(f"[{i+1:2d}/{len(tickers)}] {ticker}: ERROR - {type(e).__name__}")

    if i < len(tickers) - 1:
        time.sleep(2)

print("=" * 50)
print("Done! Check Grafana at http://localhost:3000")