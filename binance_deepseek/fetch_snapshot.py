#!/usr/bin/env python3
"""Fetch public Binance Spot data through the official data-api mirror."""
import json
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUT = BASE / "snapshot.json"
API = "https://data-api.binance.vision"
SYMBOLS = ("BTCUSDT", "ETHUSDT", "BNBUSDT")
INTERVALS = ("15m", "1h", "4h")


def get_json(path, params):
    url = API + path + "?" + urllib.parse.urlencode(params)
    last_error = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=20) as response:
                if response.status != 200:
                    raise RuntimeError(f"HTTP {response.status} for {path}")
                return json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Binance public data request failed: {url}: {last_error}")


def parse_klines(raw, snapshot_ms):
    rows = []
    for k in raw:
        close_ms = int(k[6])
        if close_ms > snapshot_ms:
            continue
        rows.append({
            "open_time_ms": int(k[0]),
            "open": float(k[1]),
            "high": float(k[2]),
            "low": float(k[3]),
            "close": float(k[4]),
            "base_volume": float(k[5]),
            "close_time_ms": close_ms,
            "quote_volume": float(k[7]),
            "trades": int(k[8]),
            "taker_buy_base": float(k[9]),
            "taker_buy_quote": float(k[10]),
        })
    return rows


def main():
    market = {}
    for symbol in SYMBOLS:
        ticker = get_json("/api/v3/ticker/24hr", {"symbol": symbol})
        intervals = {}
        for interval in INTERVALS:
            intervals[interval] = get_json(
                "/api/v3/klines",
                {"symbol": symbol, "interval": interval, "limit": 100},
            )
        market[symbol] = {"ticker": ticker, "klines": intervals}

    fetched_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    snapshot_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    symbols = []
    for symbol in SYMBOLS:
        item = market[symbol]
        bars = {
            tf: parse_klines(item["klines"][tf], snapshot_ms)
            for tf in INTERVALS
        }
        if any(len(bars[tf]) < 30 for tf in INTERVALS):
            raise RuntimeError(f"{symbol}: insufficient closed candles")
        ticker = item["ticker"]
        symbols.append({
            "symbol": symbol,
            "last_price": float(ticker["lastPrice"]),
            "change_24h_pct": float(ticker["priceChangePercent"]),
            "high_24h": float(ticker["highPrice"]),
            "low_24h": float(ticker["lowPrice"]),
            "quote_volume_24h": float(ticker["quoteVolume"]),
            "trades_24h": int(ticker["count"]),
            "recent_15m_klines": bars["15m"][-16:],
            "klines_by_interval": bars,
        })

    snapshot = {
        "fetched_at_utc": fetched_at,
        "source": "Binance Spot official public market-data mirror (data-api.binance.vision)",
        "api_key_used": False,
        "interval": "15m",
        "symbols": symbols,
    }
    OUT.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "fetched_at_utc": fetched_at,
        "source": snapshot["source"],
        "symbols": [
            {
                "symbol": x["symbol"],
                "last_price": x["last_price"],
                "change_24h_pct": x["change_24h_pct"],
                "closed_bars": {tf: len(x["klines_by_interval"][tf]) for tf in INTERVALS},
            }
            for x in symbols
        ],
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
