"""Transparent, conservative walk-forward breakout research backtest."""
from math import isfinite
from statistics import mean


def _f(value):
    try:
        value = float(value)
        return value if isfinite(value) else None
    except (TypeError, ValueError):
        return None


def extract_candles(snapshot, symbol, timeframe="15m"):
    sections = snapshot.get("sections", {})
    crypto = (sections.get("crypto_spot", {}).get("data") or {}).get(symbol)
    if crypto:
        rows = ((crypto.get("klines") or {}).get(timeframe) or [])
    else:
        us = sections.get("us_yahoo_history_options", {}).get("data") or {}
        item = (us.get("symbols") or {}).get(symbol) or {}
        history = item.get("history") or {}
        if timeframe == "4h":
            from .engines.signal_engine import _normalize, _aggregate_4h
            return _aggregate_4h(_normalize(history.get("1h"), False))
        rows = history.get(timeframe) or []
    result = []
    for row in rows:
        candle = {key: _f(row.get(key)) for key in ("open", "high", "low", "close", "volume")}
        if all(candle[key] is not None for key in candle):
            candle["time"] = row.get("time") or row.get("open_time_ms")
            result.append(candle)
    return result


def run_backtest(candles, fee_bps=5.0, slippage_bps=2.0, max_hold_bars=32):
    """Next-bar-open entries; stop wins if stop and target hit in the same bar."""
    if len(candles) < 60:
        return {"status": "insufficient_data", "bars": len(candles),
                "message": "至少需要60根有效K线；不生成模拟绩效。"}
    trades = []
    i = 25
    while i < len(candles) - 2:
        prior = candles[i-20:i]
        current = candles[i]
        prior_high = max(x["high"] for x in prior)
        prior_low = min(x["low"] for x in prior)
        avg_volume = mean(x["volume"] for x in prior)
        volume_ratio = current["volume"] / avg_volume if avg_volume > 0 else 0
        true_ranges = []
        for j in range(i-14, i):
            prev_close = candles[j-1]["close"]
            bar = candles[j]
            true_ranges.append(max(bar["high"]-bar["low"],
                                   abs(bar["high"]-prev_close),
                                   abs(bar["low"]-prev_close)))
        atr = mean(true_ranges)
        buffer = max(atr * 0.05, current["close"] * 0.0005)
        direction = 1 if current["close"] > prior_high + buffer and volume_ratio >= 1.3 else (
            -1 if current["close"] < prior_low - buffer and volume_ratio >= 1.3 else 0
        )
        if not direction:
            i += 1
            continue
        entry_index = i + 1
        entry = candles[entry_index]["open"]
        risk = max(atr * 1.2, entry * 0.002)
        stop = entry - direction * risk
        target = entry + direction * 2.0 * risk
        exit_index = min(len(candles)-1, entry_index + max_hold_bars)
        exit_price = candles[exit_index]["close"]
        exit_reason = "time"
        for j in range(entry_index, exit_index + 1):
            bar = candles[j]
            stop_hit = bar["low"] <= stop if direction == 1 else bar["high"] >= stop
            target_hit = bar["high"] >= target if direction == 1 else bar["low"] <= target
            if stop_hit:
                exit_index, exit_price, exit_reason = j, stop, "stop"
                break
            if target_hit:
                exit_index, exit_price, exit_reason = j, target, "target"
                break
        gross_r = direction * (exit_price - entry) / risk
        round_trip_cost = entry * (2 * fee_bps + 2 * slippage_bps) / 10000
        net_r = gross_r - round_trip_cost / risk
        trades.append({
            "side": "LONG" if direction == 1 else "SHORT",
            "entry_time": candles[entry_index].get("time"),
            "exit_time": candles[exit_index].get("time"),
            "entry": round(entry, 6), "exit": round(exit_price, 6),
            "stop": round(stop, 6), "target": round(target, 6),
            "gross_r": round(gross_r, 3), "net_r": round(net_r, 3),
            "exit_reason": exit_reason, "volume_ratio": round(volume_ratio, 2),
        })
        i = exit_index + 1
    if not trades:
        return {"status": "ok", "bars": len(candles), "trade_count": 0,
                "message": "测试区间内没有满足突破与成交量条件的交易。", "trades": []}
    wins = [x for x in trades if x["net_r"] > 0]
    losses = [x for x in trades if x["net_r"] < 0]
    gross_profit = sum(x["net_r"] for x in wins)
    gross_loss = abs(sum(x["net_r"] for x in losses))
    equity, peak, max_drawdown = 0.0, 0.0, 0.0
    for trade in trades:
        equity += trade["net_r"]
        peak = max(peak, equity)
        max_drawdown = max(max_drawdown, peak-equity)
    return {
        "status": "ok", "bars": len(candles), "trade_count": len(trades),
        "win_rate_pct": round(len(wins)/len(trades)*100, 2),
        "average_net_r": round(mean(x["net_r"] for x in trades), 3),
        "profit_factor": round(gross_profit/gross_loss, 3) if gross_loss else None,
        "net_total_r": round(sum(x["net_r"] for x in trades), 3),
        "max_drawdown_r": round(max_drawdown, 3),
        "assumptions": {
            "entry": "Signal candle close is known; entry at next candle open.",
            "exit": "Stop/target checked against OHLC; stop is assumed first if both hit.",
            "risk": "1R = 1.2x prior ATR, with a 0.2% minimum stop distance.",
            "costs": f"{fee_bps} bps fee and {slippage_bps} bps slippage per side.",
            "limitations": "Single-timeframe breakout research test; not the production multi-timeframe signal engine and not a forecast."
        },
        "trades": trades[-100:],
    }
