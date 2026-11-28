#!/usr/bin/env python3
"""Independent, rule-based trade decision layer for Binance Spot snapshots.
Signals are conditional setups, not orders or calibrated win probabilities.
"""
import json, math
from pathlib import Path
from datetime import datetime, timezone

BASE = Path(__file__).resolve().parent
SNAPSHOT = BASE / "snapshot.json"
OUT = BASE / "signal_report.json"
INTERVALS = ("15m", "1h", "4h")

def ema(values, period):
    if len(values) < period:
        return None
    alpha = 2.0 / (period + 1)
    value = sum(values[:period]) / period
    for x in values[period:]:
        value = alpha * x + (1 - alpha) * value
    return value

def atr(candles, period=14):
    if len(candles) < period + 1:
        return None
    trs = []
    for i in range(1, len(candles)):
        c, p = candles[i], candles[i-1]
        trs.append(max(c["high"]-c["low"], abs(c["high"]-p["close"]), abs(c["low"]-p["close"])))
    return sum(trs[-period:]) / period

def rsi(closes, period=14):
    if len(closes) < period + 1:
        return None
    changes = [closes[i]-closes[i-1] for i in range(1, len(closes))]
    gains = [max(x, 0) for x in changes[-period:]]
    losses = [max(-x, 0) for x in changes[-period:]]
    avg_g, avg_l = sum(gains)/period, sum(losses)/period
    if avg_l == 0:
        return 100.0
    return 100 - 100/(1 + avg_g/avg_l)

def trend(candles):
    closes = [x["close"] for x in candles]
    e8, e21 = ema(closes, 8), ema(closes, 21)
    if e8 is None or e21 is None:
        return "unknown", e8, e21
    if closes[-1] > e8 > e21:
        return "bullish", e8, e21
    if closes[-1] < e8 < e21:
        return "bearish", e8, e21
    return "mixed", e8, e21

def normalize_klines(raw):
    rows = []
    for x in raw:
        if isinstance(x, dict):
            rows.append({k: float(x[k]) for k in ("open","high","low","close","base_volume","taker_buy_base")})
        else:
            rows.append({"open":float(x[1]),"high":float(x[2]),"low":float(x[3]),"close":float(x[4]),
                         "base_volume":float(x[5]),"taker_buy_base":float(x[9])})
    return rows

def analyze(item):
    symbol = item["symbol"]
    by_tf = item.get("klines_by_interval", {})
    missing = [tf for tf in INTERVALS if len(by_tf.get(tf, [])) < 30]
    if missing:
        return {"symbol":symbol,"decision":"观望","reason":"多周期历史数据不足："+",".join(missing),
                "data_quality":"insufficient","trade_plan":None}
    candles = {tf: normalize_klines(by_tf[tf]) for tf in INTERVALS}
    # Exclude any candle that is not fully closed according to the snapshot timestamp.
    snap_ms = int(datetime.fromisoformat(item["_snapshot_time"].replace("Z","+00:00")).timestamp()*1000)
    # Snapshot collector already removes unfinished bars; this is a second guard.
    for tf, rows in candles.items():
        source = by_tf[tf]
        candles[tf] = [r for r, raw in zip(rows, source)
                       if (int(raw.get("close_time_ms", raw[6] if not isinstance(raw,dict) else 0)) <= snap_ms)]
    if any(len(candles[tf]) < 30 for tf in INTERVALS):
        return {"symbol":symbol,"decision":"观望","reason":"剔除未收盘K线后，多周期样本不足",
                "data_quality":"insufficient","trade_plan":None}
    t15, e15a, e15b = trend(candles["15m"])
    t1, e1a, e1b = trend(candles["1h"])
    t4, e4a, e4b = trend(candles["4h"])
    c15 = candles["15m"]
    last = c15[-1]
    price = float(item["last_price"])
    a = atr(c15)
    strength = rsi([x["close"] for x in c15])
    avg_vol = sum(x["base_volume"] for x in c15[-21:-1])/20
    rel_vol = last["base_volume"]/avg_vol if avg_vol else 0
    buy_ratio = last["taker_buy_base"]/last["base_volume"] if last["base_volume"] else 0.5
    # Use the prior 8 completed 15m bars as the trigger range.
    prior = c15[-9:-1]
    range_high = max(x["high"] for x in prior)
    range_low = min(x["low"] for x in prior)
    long_score = sum([t4=="bullish", t1=="bullish", t15=="bullish",
                      buy_ratio>=0.53, rel_vol>=1.2, price>range_high])
    short_score = sum([t4=="bearish", t1=="bearish", t15=="bearish",
                       buy_ratio<=0.47, rel_vol>=1.2, price<range_low])
    decision, side, reason = "观望", None, "多周期或量能条件尚未形成共振"
    trigger = stop = target1 = target2 = None
    score = max(long_score, short_score)
    if a and long_score >= 5 and long_score > short_score and price > range_high:
        side, decision = "long", "条件做多"
        trigger = max(range_high, price)
        stop = min(range_low, trigger - 1.2*a)
        risk = trigger-stop
        target1, target2 = trigger+1.5*risk, trigger+2.0*risk
        reason = "4h/1h/15m趋势、主动买入与突破条件共振"
    elif a and short_score >= 5 and short_score > long_score and price < range_low:
        side, decision = "short", "条件做空"
        trigger = min(range_low, price)
        stop = max(range_high, trigger + 1.2*a)
        risk = stop-trigger
        target1, target2 = trigger-1.5*risk, trigger-2.0*risk
        reason = "4h/1h/15m趋势、主动卖出与跌破条件共振"
    elif long_score >= 4 and long_score > short_score:
        decision, side = "等待突破", "long"
        trigger = range_high
        reason = "偏多条件形成，但尚未有效突破前高；不追价"
    elif short_score >= 4 and short_score > long_score:
        decision, side = "等待跌破", "short"
        trigger = range_low
        reason = "偏空条件形成，但尚未有效跌破前低；不追价"
    return {
        "symbol":symbol,"decision":decision,"side":side,"reason":reason,
        "score":score,"score_scale":"0-6规则条件满足数，不是胜率",
        "multi_timeframe":{"15m":t15,"1h":t1,"4h":t4},
        "indicators":{"rsi14_15m":round(strength,2) if strength is not None else None,
                      "atr14_15m":round(a,8) if a is not None else None,
                      "relative_volume_last_bar":round(rel_vol,2),
                      "taker_buy_ratio_last_bar":round(buy_ratio,3)},
        "levels":{"breakout_high":range_high,"breakdown_low":range_low},
        "trade_plan":({"entry_trigger":round(trigger,8),"stop":round(stop,8),
                       "target1_1_5R":round(target1,8),"target2_2R":round(target2,8),
                       "risk_per_unit":round(abs(trigger-stop),8)}
                      if side and trigger is not None and stop is not None and target1 is not None else
                      ({"entry_trigger":round(trigger,8)} if trigger is not None else None)),
        "data_quality":"ok"
    }

def main():
    snap = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    symbols = snap.get("symbols", [])
    for item in symbols:
        item["_snapshot_time"] = snap["fetched_at_utc"]
    report = {"generated_at_utc":datetime.now(timezone.utc).isoformat().replace("+00:00","Z"),
              "source":"Binance Spot public market data","snapshot_time_utc":snap["fetched_at_utc"],
              "disclaimer":"规则信号仅作研究，不自动下单；不是校准胜率；现货数据不代表合约资金费率或完整市场订单流。",
              "decisions":[analyze(x) for x in symbols]}
    OUT.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)

if __name__ == "__main__":
    main()
