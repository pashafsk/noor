"""
Fetch options chains with yfinance and save them as data/<TICKER>.json
for options_levels.html to read. Tickers come from tickers.txt (one per line).
"""
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import yfinance as yf

MAX_EXPIRIES = 4   # nearest few expiries are plenty for weekly levels
OUT = Path("data")


def num(x):
    try:
        x = float(x)
        return 0.0 if math.isnan(x) else x
    except (TypeError, ValueError):
        return 0.0


def fetch(ticker: str) -> dict:
    tk = yf.Ticker(ticker)
    spot = float(tk.fast_info["last_price"])
    options = []
    for expiry in tk.options[:MAX_EXPIRIES]:
        chain = tk.option_chain(expiry)
        for df in (chain.calls, chain.puts):
            for _, r in df.iterrows():
                options.append({
                    "option": r["contractSymbol"],          # OCC symbol, e.g. SHOP261204C00110000
                    "open_interest": int(num(r.get("openInterest"))),
                    "volume": int(num(r.get("volume"))),
                    "iv": round(num(r.get("impliedVolatility")), 4),
                })
    return {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "source": "yfinance",
        "data": {"symbol": ticker, "current_price": spot, "options": options},
    }


def main():
    OUT.mkdir(exist_ok=True)
    tickers = [t.strip().upper() for t in Path("tickers.txt").read_text().splitlines() if t.strip()]
    for t in tickers:
        try:
            payload = fetch(t)
            (OUT / f"{t}.json").write_text(json.dumps(payload))
            print(f"{t}: {len(payload['data']['options'])} contracts @ ${payload['data']['current_price']:.2f}")
        except Exception as e:  # keep going if one ticker fails
            print(f"{t}: FAILED - {e}")


if __name__ == "__main__":
    main()
