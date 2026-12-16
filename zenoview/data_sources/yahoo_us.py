"""Yahoo Finance historical candles, fallback quotes and optional option chains."""
from datetime import datetime, timezone
import yfinance as yf


def fetch_history_and_options(tickers):
    result = {}
    for ticker in tickers:
        item = {"symbol": ticker, "history": {}, "options": None, "errors": []}
        try:
            obj = yf.Ticker(ticker)
            for interval, period in [("15m", "30d"), ("1h", "730d"), ("1d", "2y")]:
                frame = obj.history(period=period, interval=interval, prepost=True, auto_adjust=False)
                if not frame.empty:
                    item["history"][interval] = [
                        {"time": str(idx), "open": float(row["Open"]),
                         "high": float(row["High"]), "low": float(row["Low"]),
                         "close": float(row["Close"]), "volume": float(row["Volume"])}
                        for idx, row in frame.iterrows()
                    ]
            try:
                expiries = list(obj.options)
                if expiries:
                    chain = obj.option_chain(expiries[0])
                    item["options"] = {
                        "expiry": expiries[0],
                        "calls": chain.calls[["strike", "openInterest", "volume", "impliedVolatility"]].fillna(0).to_dict("records"),
                        "puts": chain.puts[["strike", "openInterest", "volume", "impliedVolatility"]].fillna(0).to_dict("records"),
                        "source_note": "Yahoo option chain; OI is not a real-time institutional position feed."
                    }
            except Exception as exc:
                item["errors"].append(f"options: {type(exc).__name__}: {exc}")
        except Exception as exc:
            item["errors"].append(f"history: {type(exc).__name__}: {exc}")
        result[ticker] = item
    return {"retrieved_at_utc": datetime.now(timezone.utc).isoformat(), "symbols": result}
