# ZenoView

Independent unified market intelligence and quantitative research system.

## Scope
- US equities: Tencent quote feed (primary), Yahoo Finance (historical/fallback).
- Crypto: Binance Spot and USD-M Futures public market data for BTCUSDT, ETHUSDT, SOLUSDT.
- Options: Yahoo Finance option chains as an optional, explicitly-labeled source.
- Macro: public US Treasury yield curve CSV; optional VIX/DXY proxies through Yahoo.
- Analysis: deterministic market snapshot and rule-based feature layer, followed by DeepSeek review.
- No order execution. No trading API keys. Existing committee and Binance experiments remain untouched.

## Data provenance
Every source is timestamped and labeled. Missing/failed feeds are reported as unavailable; no stale quote is represented as live. Tencent quote data is not assumed to provide complete historical candles. Yahoo is used for historical candles and fallback quotes. Optional options and macro feeds never block core market collection.

## Run
```bash
pip install -r zenoview/requirements.txt
python -m zenoview.zenoview
```

Set `DEEPSEEK_API_KEY` only to enable AI review. Collection and deterministic snapshot generation do not require it.

## Initial limitations
- Tencent quote endpoint is a public unofficial interface; field parsing is guarded and raw response is retained.
- Yahoo intraday availability, pre/post-market coverage and delays vary.
- Options open interest is not real-time institutional positioning.
- Futures OI/funding are Binance-specific, not whole-market flows.
- Macro feeds have their own publication schedules and timestamps.
