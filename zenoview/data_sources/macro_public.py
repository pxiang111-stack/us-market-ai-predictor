"""Public macro feeds and clearly labeled market proxies."""
import csv
import io
import requests
import yfinance as yf
from datetime import datetime, timezone

TREASURY = "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/2026/all?type=daily_treasury_yield_curve&field_tdr_date_value=2026&page&_format=csv"


def fetch_macro():
    result = {"treasury_yield_curve": None, "market_proxies": {}, "retrieved_at_utc": datetime.now(timezone.utc).isoformat()}
    errors = []
    try:
        r = requests.get(TREASURY, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        rows = list(csv.DictReader(io.StringIO(r.text)))
        if rows:
            result["treasury_yield_curve"] = {"latest_row": rows[-1], "source": "US Treasury daily yield curve CSV"}
    except Exception as exc:
        errors.append(f"Treasury: {type(exc).__name__}: {exc}")
    for ticker in ("^VIX", "DX-Y.NYB", "^TNX"):
        try:
            frame = yf.Ticker(ticker).history(period="5d", interval="1d")
            if not frame.empty:
                result["market_proxies"][ticker] = {
                    "latest_close": float(frame["Close"].iloc[-1]),
                    "bar_time": str(frame.index[-1]),
                    "source": "Yahoo Finance proxy; not a direct exchange feed"
                }
        except Exception as exc:
            errors.append(f"{ticker}: {type(exc).__name__}: {exc}")
    result["errors"] = errors
    return result
