#!/usr/bin/env python3
"""Rule-based short-term trade opportunity detector and forward tracker.

Kept lightweight for the 15-minute live pipeline.
"""
import json
from pathlib import Path
from datetime import datetime, timezone

BASE = Path(__file__).resolve().parent
SNAP = BASE / "snapshot.json"
OUT = BASE / "signal_report.json"
HISTORY = BASE / "signal_history.json"
TFS = ("15m", "1h", "4h")
MAX_HOLD_BARS = 16


def ema(xs, n):
    if len(xs) < n:
        return None
    alpha = 2.0 / (n + 1)
    value = sum(xs[:n]) / n
    for x in xs[n:]:
        value = alpha * x + (1 - alpha) * value
    return value


def atr(rows, n=14):
    if len(rows) < n + 1:
        return None
    tr = []
    for i in range(1, len(rows)):
        prev, cur = rows[i - 1], rows[i]
        tr.append(max(
            cur["high"] - cur["low"],
            abs(cur["high"] - prev["close"]),
            abs(cur["low"] - prev["close"]),
        ))
    return sum(tr[-n:]) / n


def trend(rows):
    closes = [x["close"] for x in rows]
    e8, e21 = ema(closes, 8), ema(closes, 21)
    if e8 is None or e21 is None:
        return "unknown"
    if closes[-1] > e8 > e21:
        return "bullish"
    if closes[-1] < e8 < e21:
        return "bearish"
    return "mixed"


def clean_rows(raw, snap_ms):
    out = []
    for x in raw:
        if isinstance(x, dict):
            close_ms = int(x.get("close_time_ms", 0))
            row = {
                "open_time_ms": int(x.get("open_time_ms", 0)),
                "close_time_ms": close_ms,
                **{k: float(x[k]) for k in ("open", "high", "low", "close", "base_volume", "taker_buy_base")},
            }
        else:
            close_ms = int(x[6])
            row = {
                "open_time_ms": int(x[0]),
                "close_time_ms": close_ms,
                "open": float(x[1]), "high": float(x[2]), "low": float(x[3]),
                "close": float(x[4]), "base_volume": float(x[5]),
                "taker_buy_base": float(x[9]),
            }
        if close_ms <= snap_ms:
            out.append(row)
    return out


def analyze(item, snap_ms):
    symbol = item["symbol"]
    raw = item.get("klines_by_interval", {})
    rows = {tf: clean_rows(raw.get(tf, []), snap_ms) for tf in TFS}
    if any(len(rows[tf]) < 30 for tf in TFS):
        return {"symbol": symbol, "decision": "观望", "reason": "至少一个周期已收盘K线不足30根", "data_quality": "insufficient", "setup": None}
    trends = {tf: trend(rows[tf]) for tf in TFS}
    m = rows["15m"]
    last = m[-1]
    prior = m[-9:-1]
    current_atr = atr(m)
    if not current_atr or current_atr <= 0:
        return {"symbol": symbol, "decision": "观望", "reason": "ATR数据不足", "data_quality": "insufficient", "setup": None}
    high = max(x["high"] for x in prior)
    low = min(x["low"] for x in prior)
    avg_volume = sum(x["base_volume"] for x in m[-21:-1]) / 20
    relative_volume = last["base_volume"] / avg_volume if avg_volume else 0
    taker_buy_ratio = last["taker_buy_base"] / last["base_volume"] if last["base_volume"] else 0.5
    price = float(item["last_price"])
    all_bullish = all(trends[tf] == "bullish" for tf in TFS)
    all_bearish = all(trends[tf] == "bearish" for tf in TFS)
    long_confirm = all_bullish and last["close"] > high and relative_volume >= 1.3 and taker_buy_ratio >= 0.55
    short_confirm = all_bearish and last["close"] < low and relative_volume >= 1.3 and taker_buy_ratio <= 0.45
    setup = None
    if long_confirm:
        entry = last["close"]
        stop = min(min(x["low"] for x in m[-8:]), entry - 1.2 * current_atr)
        risk = entry - stop
        setup = {
            "side": "long", "entry_trigger": round(entry, 8), "stop": round(stop, 8),
            "target_1_5R": round(entry + 1.5 * risk, 8), "target_2R": round(entry + 2 * risk, 8),
            "risk_per_unit": round(risk, 8), "signal_bar_open_time_ms": last["open_time_ms"],
            "signal_bar_close_time_ms": last["close_time_ms"],
            "confirmation": "15m收盘突破前8根高点，量能和主动买入确认",
        }
        decision = "做多触发"
    elif short_confirm:
        entry = last["close"]
        stop = max(max(x["high"] for x in m[-8:]), entry + 1.2 * current_atr)
        risk = stop - entry
        setup = {
            "side": "short", "entry_trigger": round(entry, 8), "stop": round(stop, 8),
            "target_1_5R": round(entry - 1.5 * risk, 8), "target_2R": round(entry - 2 * risk, 8),
            "risk_per_unit": round(risk, 8), "signal_bar_open_time_ms": last["open_time_ms"],
            "signal_bar_close_time_ms": last["close_time_ms"],
            "confirmation": "15m收盘跌破前8根低点，量能和主动卖出确认",
        }
        decision = "做空触发"
    elif trends["4h"] == "bullish" and trends["1h"] == "bullish" and trends["15m"] != "bearish":
        decision = "等待突破"
        setup = {"side": "long", "entry_trigger": round(high, 8), "cancel_below": round(low, 8), "note": "等待15m收盘有效突破前8根高点，当前不追价"}
    elif trends["4h"] == "bearish" and trends["1h"] == "bearish" and trends["15m"] != "bullish":
        decision = "等待跌破"
        setup = {"side": "short", "entry_trigger": round(low, 8), "cancel_above": round(high, 8), "note": "等待15m收盘有效跌破前8根低点，当前不追价"}
    else:
        decision = "观望"
    return {
        "symbol": symbol, "decision": decision,
        "reason": "多周期趋势、15m结构突破、相对成交量及主动买卖成交占比联合判断",
        "multi_timeframe": trends,
        "indicators": {
            "atr14_15m": round(current_atr, 8),
            "relative_volume": round(relative_volume, 3),
            "taker_buy_ratio": round(taker_buy_ratio, 3),
            "last_closed_15m_close": last["close"],
            "latest_spot_price": price,
        },
        "levels": {"prior_8bar_high": round(high, 8), "prior_8bar_low": round(low, 8)},
        "setup": setup, "data_quality": "ok",
        "score_note": "规则条件状态，不是胜率或收益概率",
    }


def load_history():
    if not HISTORY.exists():
        return {"version": 1, "trades": []}
    obj = json.loads(HISTORY.read_text(encoding="utf-8"))
    if not isinstance(obj.get("trades"), list):
        raise RuntimeError("signal_history.json结构错误")
    return obj


def update_forward_history(history, decisions, bars_by_symbol):
    existing = {x["signal_id"] for x in history["trades"]}
    for d in decisions:
        setup = d.get("setup") or {}
        if d.get("decision") not in ("做多触发", "做空触发"):
            continue
        side = setup.get("side")
        signal_ms = setup.get("signal_bar_open_time_ms")
        if side not in ("long", "short") or signal_ms is None:
            continue
        signal_id = f"{d['symbol']}|{side}|{signal_ms}"
        if signal_id not in existing:
            history["trades"].append({
                "signal_id": signal_id, "symbol": d["symbol"], "side": side,
                "signal_time_utc": datetime.fromtimestamp(signal_ms / 1000, timezone.utc).isoformat().replace("+00:00", "Z"),
                "signal_bar_close_time_ms": setup["signal_bar_close_time_ms"],
                "entry_after_open_time_ms": setup["signal_bar_close_time_ms"] + 1,
                "stop": float(setup["stop"]), "status": "pending_entry",
            })
            existing.add(signal_id)

    for trade in history["trades"]:
        if trade["status"] not in ("pending_entry", "open"):
            continue
        bars = bars_by_symbol.get(trade["symbol"], [])
        if trade["status"] == "pending_entry":
            candidates = [b for b in bars if b["open_time_ms"] >= trade["entry_after_open_time_ms"]]
            if not candidates:
                continue
            entry_bar = candidates[0]
            entry = float(entry_bar["open"])
            stop = float(trade["stop"])
            invalid = entry <= stop if trade["side"] == "long" else entry >= stop
            if invalid:
                trade.update({"status": "invalid_entry_gap", "entry_price": entry, "entry_time_ms": entry_bar["open_time_ms"]})
                continue
            risk = entry - stop if trade["side"] == "long" else stop - entry
            target = entry + 1.5 * risk if trade["side"] == "long" else entry - 1.5 * risk
            trade.update({
                "status": "open", "entry_price": entry, "entry_time_ms": entry_bar["open_time_ms"],
                "risk_per_unit": risk, "target_1_5R": target, "bars_held": 0,
                "last_processed_open_time_ms": entry_bar["open_time_ms"],
            })
            process = [entry_bar]
        else:
            process = [b for b in bars if b["open_time_ms"] > trade["last_processed_open_time_ms"]]

        for bar in process:
            if trade["status"] != "open":
                break
            side = trade["side"]
            stop = trade["stop"]
            target = trade["target_1_5R"]
            stop_hit = bar["low"] <= stop if side == "long" else bar["high"] >= stop
            target_hit = bar["high"] >= target if side == "long" else bar["low"] <= target
            trade["bars_held"] += 1
            trade["last_processed_open_time_ms"] = bar["open_time_ms"]
            if stop_hit:
                # Stop-market orders can fill worse than the stop after a gap.
                if side == "long" and bar["open"] < stop:
                    exit_price = bar["open"]
                elif side == "short" and bar["open"] > stop:
                    exit_price = bar["open"]
                else:
                    exit_price = stop
                reason = "stop"
            elif target_hit:
                # A resting limit target is conservatively credited at the target, not
                # at a potentially better gap-open price.
                exit_price, reason = target, "target_1_5R"
            elif trade["bars_held"] >= MAX_HOLD_BARS:
                exit_price, reason = bar["close"], "time"
            else:
                continue
            entry = trade["entry_price"]
            risk = trade["risk_per_unit"]
            gross_r = (exit_price - entry) / risk if side == "long" else (entry - exit_price) / risk
            # 0.1% taker fee on entry notional plus 0.1% on exit notional.
            fee_r = 0.001 * (entry + exit_price) / risk
            trade.update({
                "status": "closed", "exit_price": exit_price, "exit_reason": reason,
                "exit_time_ms": bar["close_time_ms"], "gross_R": round(gross_r, 4),
                "fee_R": round(fee_r, 4), "net_R": round(gross_r - fee_r, 4),
            })
            break

    closed = [x for x in history["trades"] if x["status"] == "closed"]
    wins = [x for x in closed if x["net_R"] > 0]
    losers = [x for x in closed if x["net_R"] < 0]
    gains = sum(x["net_R"] for x in wins)
    losses = -sum(x["net_R"] for x in losers)
    history["updated_at_utc"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    summary = {
        "signals_total": len(history["trades"]),
        "pending_entry": sum(x["status"] == "pending_entry" for x in history["trades"]),
        "open": sum(x["status"] == "open" for x in history["trades"]),
        "closed": len(closed),
        "wins": len(wins),
        "win_rate_pct": round(100 * len(wins) / len(closed), 2) if closed else None,
        "net_R_total": round(sum(x["net_R"] for x in closed), 3),
        "profit_factor": round(gains / losses, 3) if losses else None,
        "fee_assumption": "入场与出场分别按成交名义金额0.1%计费；未计滑点、价差与资金费率",
        "status_note": "前向实盘模拟记录，不是历史回测；样本不足时不计算胜率",
    }
    return summary


def main():
    data = json.loads(SNAP.read_text(encoding="utf-8"))
    stamp = datetime.fromisoformat(data["fetched_at_utc"].replace("Z", "+00:00"))
    snap_ms = int(stamp.timestamp() * 1000)
    bars_by_symbol = {}
    decisions = []
    for item in data.get("symbols", []):
        result = analyze(item, snap_ms)
        decisions.append(result)
        bars_by_symbol[item["symbol"]] = clean_rows(item.get("klines_by_interval", {}).get("15m", []), snap_ms)
    history = load_history()
    forward_stats = update_forward_history(history, decisions, bars_by_symbol)
    HISTORY.write_text(json.dumps(history, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "snapshot_time_utc": data["fetched_at_utc"], "source": data.get("source"),
        "purpose": "短线机会筛选；不是自动下单或胜率预测",
        "decisions": decisions, "forward_test": forward_stats,
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
