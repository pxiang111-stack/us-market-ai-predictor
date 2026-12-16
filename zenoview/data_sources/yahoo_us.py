"""Yahoo Finance historical candles, fallback quote context and selected option chains.

Keep requests bounded: Yahoo is a secondary/history source, not the live US quote master.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone, timedelta
import yfinance as yf

OPTION_WATCHLIST = {"SPY", "QQQ", "NVDA", "AMD", "TSLA", "SOXL", "SMH"}


def _one_symbol(ticker):
    item = {"symbol": ticker, "history": {}, "options": None, "errors": []}
    try:
        obj = yf.Ticker(ticker)
        # 15m and 1h candles are for tactical structure; daily is for regime.
        for interval, period in (("15m", "30d"), ("1h", "730d"), ("1d", "2y")):
            try:
                frame = obj.history(period=period, interval=interval, prepost=True, auto_adjust=False)
                if not frame.empty:
                    item["history"][interval] = [
                        {"time": str(idx), "open": float(row["Open"]),
                         "high": float(row["High"]), "low": float(row["Low"]),
                         "close": float(row["Close"]), "volume": float(row["Volume"])}
                        for idx, row in frame.tail(300).iterrows()
                    ]
            except Exception as exc:
                item["errors"].append(f"{interval}: {type(exc).__name__}: {exc}")
        if ticker in OPTION_WATCHLIST:
            try:
                expiries = list(obj.options)
                if expiries:
                    chain = obj.option_chain(expiries[0])
                    cols = ["strike", "openInterest", "volume", "impliedVolatility"]
                    item["options"] = {
                        "expiry": expiries[0],
                        "calls": chain.calls[cols].fillna(0).head(120).to_dict("records"),
                        "puts": chain.puts[cols].fillna(0).head(120).to_dict("records"),
                        "source_note": "Yahoo option chain; OI is not real-time institutional positioning."
                    }
            except Exception as exc:
                item["errors"].append(f"options: {type(exc).__name__}: {exc}")
    except Exception as exc:
        item["errors"].append(f"symbol: {type(exc).__name__}: {exc}")
    return ticker, item


def fetch_history_and_options(tickers):
    result = {}
    # Bounded concurrency prevents serial 29-symbol collection from exceeding job time.
    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = [pool.submit(_one_symbol, ticker) for ticker in tickers]
        for future in as_completed(futures):
            ticker, item = future.result()
            result[ticker] = item
    return {
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "symbols": {ticker: result[ticker] for ticker in tickers if ticker in result},
        "options_watchlist": sorted(OPTION_WATCHLIST),
    }
