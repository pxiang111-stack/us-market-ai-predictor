"""OKX public SWAP market context. Market/public-data endpoints need no API key."""
import requests
from datetime import datetime, timezone

BASE = "https://www.okx.com"
INSTRUMENTS = {
    "BTCUSDT": "BTC-USDT-SWAP",
    "ETHUSDT": "ETH-USDT-SWAP",
    "SOLUSDT": "SOL-USDT-SWAP",
}


def _get(path, params):
    response = requests.get(
        BASE + path, params=params, timeout=20,
        headers={"User-Agent": "ZenoView/1.0"}
    )
    response.raise_for_status()
    payload = response.json()
    if payload.get("code") != "0":
        raise RuntimeError(f"OKX code={payload.get('code')}: {payload.get('msg')}")
    return payload.get("data") or []


def fetch_derivatives(symbols):
    output = {}
    for symbol in symbols:
        inst_id = INSTRUMENTS.get(symbol)
        if not inst_id:
            continue
        ticker_rows = _get("/api/v5/market/ticker", {"instId": inst_id})
        oi_rows = _get("/api/v5/public/open-interest", {
            "instType": "SWAP", "instId": inst_id
        })
        funding_rows = _get("/api/v5/public/funding-rate", {"instId": inst_id})
        funding_history = _get("/api/v5/public/funding-rate-history", {
            "instId": inst_id, "limit": "2"
        })
        trades = _get("/api/v5/market/trades", {
            "instId": inst_id, "limit": "100"
        })
        if not ticker_rows:
            raise RuntimeError(f"OKX returned no ticker for {inst_id}")
        ticker = ticker_rows[0]
        oi = oi_rows[0] if oi_rows else {}
        funding = funding_rows[0] if funding_rows else {}
        buy_qty = sum(float(x.get("sz", 0)) for x in trades if x.get("side") == "buy")
        sell_qty = sum(float(x.get("sz", 0)) for x in trades if x.get("side") == "sell")
        output[symbol] = {
            "instrument": inst_id,
            "last_price": float(ticker["last"]),
            "bid": float(ticker["bidPx"]) if ticker.get("bidPx") else None,
            "ask": float(ticker["askPx"]) if ticker.get("askPx") else None,
            "volume_24h_contracts": float(ticker["vol24h"]),
            "open_interest_contracts": float(oi["oi"]) if oi.get("oi") else None,
            "open_interest_currency": oi.get("oiCcy"),
            "funding_rate": float(funding["fundingRate"]) if funding.get("fundingRate") else None,
            "next_funding_time_ms": int(funding["nextFundingTime"]) if funding.get("nextFundingTime") else None,
            "funding_history": [
                {"funding_rate": float(x["fundingRate"]), "timestamp_ms": int(x["fundingTime"])}
                for x in funding_history
            ],
            "recent_100_trades_buy_qty": buy_qty,
            "recent_100_trades_sell_qty": sell_qty,
            "source": "OKX public V5 SWAP API",
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "note": "OKX-only derivatives context; open interest and trades are exchange-specific, not total-market positioning."
        }
    if not output:
        raise RuntimeError("No supported OKX SWAP symbols were returned.")
    return output
