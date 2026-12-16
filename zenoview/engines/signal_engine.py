"""Conservative multi-timeframe signal engine.

Support/resistance levels are observations, never automatic entries. A trade
candidate requires a confirmed close breakout/breakdown and volume expansion.
Confidence is a heuristic score, not a calibrated win probability.
"""
from statistics import mean
from datetime import datetime, timezone


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _ema(values, period):
    if len(values) < period:
        return None
    alpha = 2.0 / (period + 1)
    out = values[0]
    for value in values[1:]:
        out = alpha * value + (1 - alpha) * out
    return out


def _rsi(values, period=14):
    if len(values) <= period:
        return None
    changes = [values[i] - values[i-1] for i in range(1, len(values))]
    gains = [max(x, 0.0) for x in changes[-period:]]
    losses = [max(-x, 0.0) for x in changes[-period:]]
    avg_gain, avg_loss = mean(gains), mean(losses)
    if avg_loss == 0:
        return 100.0
    return 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)


def _atr(candles, period=14):
    if len(candles) <= period:
        return None
    trs = []
    for i in range(1, len(candles)):
        prev_close = candles[i-1]["close"]
        c = candles[i]
        trs.append(max(c["high"] - c["low"], abs(c["high"] - prev_close),
                       abs(c["low"] - prev_close)))
    return mean(trs[-period:])


def _normalize(rows, crypto=False):
    out = []
    for row in rows or []:
        if crypto:
            values = {k: _num(row.get(src)) for k, src in
                      (("open","open"),("high","high"),("low","low"),
                       ("close","close"),("volume","volume"))}
        else:
            values = {k: _num(row.get(k)) for k in
                      ("open","high","low","close","volume")}
        if all(values[k] is not None for k in ("open","high","low","close","volume")):
            if crypto and row.get("open_time_ms") is not None:
                values["time"] = datetime.fromtimestamp(
                    int(row["open_time_ms"]) / 1000, timezone.utc
                ).isoformat()
            else:
                values["time"] = row.get("time")
            out.append(values)
    return out


def _aggregate_4h(hourly):
    """Aggregate timestamped hourly candles into UTC-aligned four-hour bars."""
    buckets = {}
    for candle in hourly:
        stamp = candle.get("time")
        if not stamp:
            continue
        try:
            dt = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            bucket = int(dt.timestamp()) // 14400
        except (TypeError, ValueError, OverflowError):
            continue
        buckets.setdefault(bucket, []).append(candle)
    result = []
    for bucket in sorted(buckets):
        rows = sorted(buckets[bucket], key=lambda x: x.get("time") or "")
        if len(rows) < 4:
            continue
        result.append({
            "time": datetime.fromtimestamp(bucket * 14400, timezone.utc).isoformat(),
            "open": rows[0]["open"], "high": max(x["high"] for x in rows),
            "low": min(x["low"] for x in rows), "close": rows[-1]["close"],
            "volume": sum(x["volume"] for x in rows),
        })
    return result


def _timeframe_features(candles):
    if len(candles) < 30:
        return {"available": False, "bars": len(candles)}
    closes = [x["close"] for x in candles]
    volumes = [x["volume"] for x in candles]
    return {
        "available": True,
        "bars": len(candles),
        "last_close": closes[-1],
        "ema20": _ema(closes[-50:], 20),
        "ema50": _ema(closes[-100:], 50) if len(closes) >= 50 else None,
        "rsi14": _rsi(closes),
        "atr14": _atr(candles),
        "volume_ratio20": (volumes[-1] / mean(volumes[-21:-1])) if len(volumes) >= 21 and mean(volumes[-21:-1]) > 0 else None,
    }


def _levels(candles, atr):
    """Return clustered pivot zones; never translate a level directly into an entry."""
    if len(candles) < 25:
        return {"supports": [], "resistances": []}
    window = candles[-120:]
    lows, highs = [], []
    for i in range(2, len(window)-2):
        if window[i]["low"] <= min(x["low"] for x in window[i-2:i+3]):
            lows.append(window[i]["low"])
        if window[i]["high"] >= max(x["high"] for x in window[i-2:i+3]):
            highs.append(window[i]["high"])
    tolerance = max((atr or 0) * 0.35, window[-1]["close"] * 0.001)
    def cluster(values):
        groups = []
        for value in sorted(values):
            if not groups or abs(value - mean(groups[-1])) > tolerance:
                groups.append([value])
            else:
                groups[-1].append(value)
        return [{"price": round(mean(g), 6), "touches": len(g)} for g in groups if len(g) >= 1]
    current = window[-1]["close"]
    supports = [x for x in cluster(lows) if x["price"] < current]
    resistances = [x for x in cluster(highs) if x["price"] > current]
    supports.sort(key=lambda x: current-x["price"])
    resistances.sort(key=lambda x: x["price"]-current)
    return {"supports": supports[:5], "resistances": resistances[:5],
            "note": "Pivot zones are candidate reaction areas, not automatic buy/sell levels."}


def analyze_series(symbol, source, timeframes):
    d = _timeframe_features(timeframes.get("1d", []))
    h4 = _timeframe_features(timeframes.get("4h", []))
    h1 = _timeframe_features(timeframes.get("1h", []))
    m = _timeframe_features(timeframes.get("15m", []))
    primary = timeframes.get("15m", [])
    level_bars = timeframes.get("1h", []) or timeframes.get("4h", [])
    levels = _levels(level_bars, h1.get("atr14") or h4.get("atr14"))
    base = {"symbol": symbol, "source": source, "timeframes": {"1d": d, "4h": h4, "1h": h1, "15m": m},
            "levels": levels, "action": "WAIT", "entry_range": None, "stop": None,
            "target": None, "confidence_score": 0,
            "confidence_note": "启发式评分，不是历史校准胜率。"}
    if not (d.get("available") and h4.get("available") and m.get("available") and len(primary) >= 25):
        base["reason"] = "有效的日线、4小时、15分钟已收盘K线不足；不产生交易信号。"
        return base
    # Require cross-timeframe trend agreement and a confirmed 15m range break with volume.
    close = primary[-1]["close"]
    prior = primary[-21:-1]
    prior_high = max(x["high"] for x in prior)
    prior_low = min(x["low"] for x in prior)
    vol_ratio = m.get("volume_ratio20") or 0
    atr = m.get("atr14") or h4.get("atr14")
    bullish = d["last_close"] > d["ema20"] and h4["last_close"] > h4["ema20"]
    bearish = d["last_close"] < d["ema20"] and h4["last_close"] < h4["ema20"]
    breakout_buffer = max((atr or 0) * 0.05, close * 0.0005)
    breakout = close > prior_high + breakout_buffer and vol_ratio >= 1.3
    breakdown = close < prior_low - breakout_buffer and vol_ratio >= 1.3
    overheated_long = (m.get("rsi14") or 0) >= 78
    oversold_short = (m.get("rsi14") or 100) <= 22
    if bullish and breakout and atr and not overheated_long:
        risk = max(atr * 1.2, close * 0.002)
        base.update({"action":"LONG_CANDIDATE","entry_range":[round(close-atr*0.15,6),round(close+atr*0.10,6)],
                     "stop":round(close-risk,6),"target":round(close+2*risk,6),
                     "confidence_score":70,"reason":"日线与4小时趋势同向，15分钟有效收盘突破近20根区间高点且量比达到1.3。"})
    elif bearish and breakdown and atr and not oversold_short:
        risk = max(atr * 1.2, close * 0.002)
        base.update({"action":"SHORT_CANDIDATE","entry_range":[round(close-atr*0.10,6),round(close+atr*0.15,6)],
                     "stop":round(close+risk,6),"target":round(close-2*risk,6),
                     "confidence_score":70,"reason":"日线与4小时趋势同向偏空，15分钟有效收盘跌破近20根区间低点且量比达到1.3。"})
    else:
        reasons = []
        if not (bullish or bearish): reasons.append("日线与4小时趋势未同向")
        if not (breakout or breakdown): reasons.append("15分钟尚未确认有效区间突破/跌破")
        if vol_ratio < 1.3: reasons.append("成交量未明显放大")
        if bullish and breakout and overheated_long: reasons.append("15分钟RSI过热，避免追高，等待回踩")
        if bearish and breakdown and oversold_short: reasons.append("15分钟RSI过低，避免追空，等待反抽")
        base["reason"] = "；".join(reasons) or "条件不完整，继续观察。"
        base["confidence_score"] = 35
    base["market_state"] = "BULL_TREND" if bullish else "BEAR_TREND" if bearish else "MIXED"
    base["last_bar_time"] = primary[-1].get("time")
    return base


def run_signal_engine(snapshot):
    results = []
    sections = snapshot.get("sections", {})
    us = sections.get("us_yahoo_history_options", {}).get("data") or {}
    tencent_data = sections.get("us_tencent_quotes", {}).get("data") or {}
    live_quotes = {q.get("symbol"): q for q in tencent_data.get("quotes", [])}
    for ticker, item in (us.get("symbols") or {}).items():
        hist = item.get("history") or {}
        tfs = {k: _normalize(hist.get(k), False) for k in ("15m","1h","1d")}
        tfs["4h"] = _aggregate_4h(tfs["1h"])
        result = analyze_series(ticker, "Yahoo closed candles + Tencent live quote", tfs)
        live = live_quotes.get(ticker)
        if live:
            result["live_reference_price"] = live.get("last_price")
            result["live_quote_time"] = live.get("quote_time")
            result["live_quote_retrieved_at_utc"] = live.get("retrieved_at_utc")
            result["live_quote_source"] = "Tencent qt.gtimg.cn"
            last_close = result.get("timeframes", {}).get("15m", {}).get("last_close")
            live_price = live.get("last_price")
            if last_close and live_price and abs(live_price-last_close)/last_close > 0.005:
                if result["action"] != "WAIT":
                    result["action"] = "WAIT"
                    result["entry_range"] = result["stop"] = result["target"] = None
                result["reason"] += "；腾讯实时价与最近已收盘15分钟K线偏差超过0.5%，等待数据对齐。"
        else:
            if result["action"] != "WAIT":
                result["action"] = "WAIT"
                result["entry_range"] = result["stop"] = result["target"] = None
            result["reason"] += "；缺少腾讯实时报价，暂不发出美股交易候选信号。"
        results.append(result)
    crypto = sections.get("crypto_spot", {}).get("data") or {}
    bybit = sections.get("crypto_derivatives_bybit", {}).get("data") or {}
    okx = sections.get("crypto_derivatives_okx", {}).get("data") or {}
    for symbol, item in crypto.items():
        raw = item.get("klines") or {}
        tfs = {}
        for key in ("15m","1h","4h","1d"):
            # Crypto adapter does not yet include a 1h/daily alias if a feed omits it.
            tfs[key] = _normalize(raw.get(key), True)
        if not tfs.get("1d") and tfs.get("4h"):
            tfs["1d"] = tfs["4h"]
        result = analyze_series(symbol, "Binance Spot public API", tfs)
        result["live_reference_price"] = item.get("last_price")
        result["change_24h_pct"] = item.get("change_24h_pct")
        result["quote_volume_24h"] = item.get("quote_volume_24h")
        result["live_quote_retrieved_at_utc"] = item.get("retrieved_at_utc")
        result["live_quote_source"] = "Binance Spot public API"
        result["derivatives_context"] = bybit.get(symbol) or okx.get(symbol)
        live_price = item.get("last_price")
        last_close = result.get("timeframes", {}).get("15m", {}).get("last_close")
        if live_price and last_close and abs(live_price-last_close)/last_close > 0.01:
            if result["action"] != "WAIT":
                result["action"] = "WAIT"
                result["entry_range"] = result["stop"] = result["target"] = None
            result["reason"] += "；现货实时报价与最近已收盘15分钟K线偏差超过1%，等待数据对齐。"
        results.append(result)
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": "Daily + 4h trend agreement; 15m confirmed breakout/breakdown, volume expansion, and anti-chase RSI filter.",
        "signal_count": sum(x["action"] != "WAIT" for x in results),
        "signals": results,
        "limitations": [
            "Support/resistance zones are context only and never automatic entries.",
            "The engine does not identify actual institutional orders or intent.",
            "Confidence score is not a win rate; historical calibration is not yet available.",
            "Yahoo intraday candles and Binance Spot candles have source-specific delays and coverage.",
            "US 4h candles are aggregated from hourly Yahoo candles; crypto 4h candles come directly from Binance Spot."
        ]
    }
