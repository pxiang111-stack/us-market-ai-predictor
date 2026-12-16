# ZenoView Private Web App

ZenoView is a private-first, mobile-first PWA for US equities and BTC/ETH/SOL research.

## Included
- Existing independent ZenoView market collector and multi-timeframe signal engine.
- FastAPI backend with password login and signed session cookie.
- iPhone-friendly PWA dashboard: market overview, equities, crypto, signals, source health and history.
- Walk-forward single-timeframe breakout backtest with next-bar-open entries, fees/slippage, conservative stop-first handling and R-based metrics.
- No order execution and no trading credentials.
- Persistent data directory can be configured with `ZENOVIEW_DATA_DIR`.

## Run locally
From the repository root:
```bash
pip install -r zenoview/requirements.txt
export ZENOVIEW_APP_PASSWORD='set-a-long-private-password'
export ZENOVIEW_SESSION_SECRET='set-a-long-random-session-secret'
uvicorn zenoview.web.app:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000`. The collector runs after startup and then at the configured interval. Set `ZENOVIEW_AUTO_REFRESH_MINUTES=0` to disable the background schedule.

## Render deployment
The root `render.yaml` is a deployment blueprint. It defines a private-password web service and a persistent disk for snapshots/history. Before deploying, set `ZENOVIEW_APP_PASSWORD` and provide the same existing DeepSeek API key value in the service environment if AI review is desired. This does not create a new API key. Hosting and persistent disk may incur charges. Do not deploy with a public password or commit secrets.

## Backtest caveats
The included backtest is a research baseline on the selected timeframe, not the production daily+4h+15m signal engine. It uses only historical candles available in the current snapshot, enters at the next bar open, assumes the stop is hit first if stop and target both occur inside one candle, and includes configurable fee/slippage assumptions. It is not a calibrated win probability and does not prove future profitability. Longer-term validation needs archived snapshots/candles and out-of-sample testing.

## Data and privacy
The initial login is a single-owner gate, not a multi-user identity system. Do not expose the service publicly until rate limits, stronger account management, audit logging, backups and abuse controls are added. Market sources can be delayed or blocked by region; unavailable feeds remain explicitly unavailable.

The existing `gemini_committee/` code and legacy workflows are separate and are not modified by this web app.
