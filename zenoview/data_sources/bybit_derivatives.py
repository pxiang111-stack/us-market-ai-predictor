"""Bybit public USDT-perpetual market context; all endpoints are public/no API key."""
import requests
from datetime import datetime, timezone

BASE = "https://api.bybit.com"


def _get(path, params):
    response = requests.get(
        BASE + path, params=params, timeout=20,
        headers={"User-Agent": "ZenoView/1.0"}
    )
    response.raise_for_status()
    payload = response.json()
    if payload.get("retCode") != 0:
        raise RuntimeError(
            f"Bybit retCode={payload.get('retCode')}: {payload.get('retMsg')}"
        )
    return payload.get("result") or {}


def fetch_derivatives(symbols):
    output = {}
    for symbol in symbols:
        ticker_result = _get("/v5/market/tickers", {
            "category": "linear", "symbol": symbol
        })
        ticker_rows = ticker_result.get("list") or []
        if not ticker_rows:
            raise RuntimeError(f"Bybit returned no linear ticker for {symbol}")
        ticker = ticker_rows[0]

        oi_result = _get("/v5/market/open-interest", {
            "category": "linear", "symbol": symbol,
            "intervalTime": "1h", "limit": 2
        })
        oi_rows = oi_result.get("list") or []
        oi_latest = float(oi_rows[0]["openInterest"]) if oi_rows else None
        oi_previous = float(oi_rows[1]["openInterest"]) if len(oi_rows) > 1 else None
        oi_change_pct = (
            (oi_latest / oi_previous - 1) * 100
            if oi_latest is not None and oi_previous else None
        )

        funding_result = _get("/v5/market/funding/history", {
            "category": "linear", "symbol": symbol, "limit": 2
        })
        funding_rows = funding_result.get("list") or []

        trades_result = _get("/v5/market/recent-trade", {
            "category": "linear", "symbol": symbol, "limit": 500
        })
        trades = trades_result.get("list") or []
        buy_qty = sum(float(x.get("size", 0)) for x in trades if x.get("side") == "Buy")
        sell_qty = sum(float(x.get("size", 0)) for x in trades if x.get("side") == "Sell")
        block_qty = sum(float(x.get("size", 0)) for x in trades if x.get("isBlockTrade"))

        output[symbol] = {
            "last_price": float(ticker["lastPrice"]),
            "mark_price": float(ticker["markPrice"]),
            "index_price": float(ticker["indexPrice"]),
            "change_24h_pct": float(ticker["price24hPcnt"]) * 100,
            "turnover_24h": float(ticker["turnover24h"]),
            "volume_24h": float(ticker["volume24h"]),
            "open_interest": oi_latest,
            "open_interest_1h_change_pct": oi_change_pct,
            "funding_rate": float(ticker["fundingRate"]),
            "next_funding_time_ms": int(ticker["nextFundingTime"]),
            "recent_500_trades_buy_qty": buy_qty,
            "recent_500_trades_sell_qty": sell_qty,
            "recent_500_trades_block_qty": block_qty,
            "funding_history": [
                {"funding_rate": float(x["fundingRate"]),
                 "timestamp_ms": int(x["fundingRateTimestamp"])}
                for x in funding_rows
            ],
            "source": "Bybit public V5 linear market API",
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "note": "Open interest is an aggregate contract metric, not proof of institutional positioning; recent trades are exchange-specific."
        }
    return output
