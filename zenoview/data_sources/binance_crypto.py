"""Binance public Spot and USD-M Futures market data; no trading credentials."""
import time
import requests
from datetime import datetime, timezone

SPOT = "https://data-api.binance.vision"
FUTURES = "https://fapi.binance.com"


def get(base, path, params):
    r = requests.get(base + path, params=params, timeout=20,
                     headers={"User-Agent": "ZenoView/1.0"})
    r.raise_for_status()
    return r.json()


def fetch_spot(symbols):
    output = {}
    for symbol in symbols:
        ticker = get(SPOT, "/api/v3/ticker/24hr", {"symbol": symbol})
        bars = {}
        now_ms = int(time.time() * 1000)
        for interval in ("15m", "1h", "4h", "1d"):
            raw = get(SPOT, "/api/v3/klines",
                      {"symbol": symbol, "interval": interval, "limit": 100})
            # Exclude the currently forming candle; only closed bars enter analysis.
            closed = [x for x in raw if int(x[6]) <= now_ms]
            bars[interval] = [
                {"open_time_ms": int(x[0]), "open": float(x[1]), "high": float(x[2]),
                 "low": float(x[3]), "close": float(x[4]), "volume": float(x[5]),
                 "close_time_ms": int(x[6]), "quote_volume": float(x[7]),
                 "trades": int(x[8]), "taker_buy_base": float(x[9])}
                for x in closed
            ]
        output[symbol] = {
            "last_price": float(ticker["lastPrice"]),
            "change_24h_pct": float(ticker["priceChangePercent"]),
            "quote_volume_24h": float(ticker["quoteVolume"]),
            "high_24h": float(ticker["highPrice"]), "low_24h": float(ticker["lowPrice"]),
            "klines": bars, "source": "Binance Spot public API",
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    return output


def fetch_futures(symbols):
    output = {}
    for symbol in symbols:
        premium = get(FUTURES, "/fapi/v1/premiumIndex", {"symbol": symbol})
        oi = get(FUTURES, "/fapi/v1/openInterest", {"symbol": symbol})
        funding = get(FUTURES, "/fapi/v1/fundingRate", {"symbol": symbol, "limit": 1})
        trades = get(FUTURES, "/fapi/v1/aggTrades", {"symbol": symbol, "limit": 100})
        buy_qty = sum(float(x["q"]) for x in trades if not x["m"])
        sell_qty = sum(float(x["q"]) for x in trades if x["m"])
        output[symbol] = {
            "open_interest_contracts": float(oi["openInterest"]),
            "funding_rate": float(premium["lastFundingRate"]),
            "mark_price": float(premium["markPrice"]),
            "index_price": float(premium["indexPrice"]),
            "recent_agg_trade_buy_qty": buy_qty,
            "recent_agg_trade_sell_qty": sell_qty,
            "source": "Binance USD-M Futures public API",
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    return output
