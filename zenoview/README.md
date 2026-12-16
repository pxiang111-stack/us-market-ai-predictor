# ZenoView

Independent unified market intelligence and quantitative research system.

## Scope
- US equities: Tencent live quote feed plus Yahoo Finance historical candles.
- Crypto: Binance Spot candles/quotes for BTCUSDT, ETHUSDT, SOLUSDT.
- Derivatives context: Binance USD-M Futures where reachable; Bybit public V5 linear endpoints and OKX public V5 SWAP endpoints as independent no-key fallbacks for funding, open interest and recent trades.
- Options: Yahoo Finance option chains as an optional, explicitly-labeled source.
- Macro: public US Treasury yield curve CSV; optional VIX/DXY proxies through Yahoo.
- Analysis: daily + 4h trend agreement, 15m confirmed breakout/breakdown, volume expansion and anti-chase RSI filter; DeepSeek reviews the deterministic report.
- No order execution. No trading API keys. Existing committee and Binance experiments remain untouched.

## Data provenance
Every source is timestamped and labeled. Missing/failed feeds are reported as unavailable; no stale quote is represented as live. Tencent quote data is not assumed to provide complete historical candles. Yahoo is used for historical candles and fallback quotes. US 4h candles are aggregated from Yahoo hourly candles; crypto 4h candles come directly from Binance Spot. Optional options and macro feeds never block core market collection.

## Run
```bash
pip install -r zenoview/requirements.txt
python -m zenoview.zenoview
```

Set `DEEPSEEK_API_KEY` only to enable AI review. Collection and deterministic snapshot generation do not require it. A DeepSeek HTTP 402 response means the key was accepted but the API account has insufficient balance; ZenoView records this separately from network or authentication failures.

## Initial limitations
- Tencent quote endpoint is a public unofficial interface; field parsing is guarded and raw response is retained.
- Yahoo intraday availability, pre/post-market coverage and delays vary.
- Options open interest is not real-time institutional positioning.
- Derivatives OI/funding and recent trades are exchange-specific, not whole-market flows or proof of institutional intent.
- Binance Futures, Bybit and OKX may each be region/network blocked; derivative metrics remain exchange-specific and are never substituted with fabricated values.
- Macro feeds have their own publication schedules and timestamps.
- Signal confidence is a heuristic score, not a calibrated win rate; historical forward testing is required before real-money use.
