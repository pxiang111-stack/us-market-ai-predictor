#!/usr/bin/env python3
import json, os, sys, hashlib
from pathlib import Path
from datetime import datetime, timezone
from openai import OpenAI

BASE = Path(__file__).resolve().parent
HISTORY_PATH = BASE / "forecast_history.json"
HORIZONS = (1, 4, 24)
DIRECTION_THRESHOLD_PCT = 0.15

def iso_now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

def parse_time(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))

def validate_snapshot(data):
    allowed_sources = {
        "Binance Spot public market-data connector",
        "Binance Spot official public market-data mirror (data-api.binance.vision)",
    }
    if data.get("source") not in allowed_sources or data.get("api_key_used") is not False:
        raise RuntimeError("快照来源或无API Key标记校验失败")
    if len(data.get("symbols", [])) != 3:
        raise RuntimeError("快照标的数量不完整")
    if not data.get("fetched_at_utc"):
        raise RuntimeError("快照缺少抓取时间")
    snapshot_ms = int(parse_time(data["fetched_at_utc"]).timestamp() * 1000)
    for item in data["symbols"]:
        if not item.get("symbol") or not isinstance(item.get("last_price"), (int, float)):
            raise RuntimeError("快照标的字段不完整")
        # 未收盘的15分钟K线不参与判断，避免把未完成K线当成确认信号。
        item["recent_15m_klines"] = [
            candle for candle in item.get("recent_15m_klines", [])
            if int(candle.get("close_time_ms", 0)) <= snapshot_ms
        ]
        if len(item["recent_15m_klines"]) < 10:
            raise RuntimeError(f"{item['symbol']} 的已收盘15分钟K线数量不足")
    return {x["symbol"]: x for x in data["symbols"]}

def request_forecast(data, client, signal_report):
    schema = {
        "market_bias": "bullish|neutral|neutral_bearish|bearish",
        "summary": "简短中文总结",
        "forecasts": [
            {
                "symbol": "BTCUSDT",
                "horizon_hours": 1,
                "direction": "up|down|sideways",
                "confidence": 55,
                "reference_price": 59293.57,
                "target_price": 59450.0,
                "invalidation_price": 58970.11,
                "rationale": "简短依据"
            }
        ],
        "trade_reviews": [
            {
                "symbol": "BTCUSDT",
                "quant_signal": "做多触发|做空触发|等待突破|等待跌破|观望",
                "ai_verdict": "通过|否决|等待",
                "main_risk": "指出量化信号最重要的反面风险",
                "reason": "简短审查理由"
            }
        ]
    }
    prompt = """你是谨慎的短线加密市场分析员。只根据输入的Binance现货快照预测，不得引用快照之外的实时信息。
请返回严格JSON对象，不要Markdown，不要代码围栏，结构参考：
""" + json.dumps(schema, ensure_ascii=False) + """
要求：
1. 对 BTCUSDT、ETHUSDT、BNBUSDT 每个标的分别给出 1、4、24 小时预测，共9条。
2. direction只能是up、down、sideways；confidence是0-100的主观信心评分，不是经过校准的胜率，不能称为真实概率。
3. reference_price必须等于输入快照对应标的last_price。
4. target_price和invalidation_price只能使用输入快照中出现过的价格/高低点；如果没有合理价位，填null，不得编造。
5. 每条rationale简述依据；summary用中文；market_bias使用指定枚举值。
6. 分析最近16根15分钟K线、24小时变化和成交活跃度；taker买入占比只能解释为Binance现货主动买入成交比例，不等于完整订单流。
7. 数据仅代表Binance加密现货，不代表美股；不保证预测。
8. 必须逐一审查量化引擎给出的3个交易信号，trade_reviews每个标的恰好一条。AI只能通过、否决或等待，不得自行创造入场价、止损价或目标价。
9. 如果量化信号是观望，AI不得把它升级成可交易信号。
行情快照JSON：
""" + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + """
独立量化交易信号JSON：
""" + json.dumps(signal_report, ensure_ascii=False, separators=(",", ":"))
    response = client.chat.completions.create(
        model="deepseek-flash",
        messages=[
            {"role": "system", "content": "你只依据给定行情快照做谨慎预测，必须返回符合要求的JSON，不得编造价格。"},
            {"role": "user", "content": prompt}
        ],
        temperature=0.2,
        max_tokens=2600,
        response_format={"type": "json_object"},
        extra_body={"thinking": {"type": "disabled"}}
    )
    content = (response.choices[0].message.content or "").strip()
    if not content:
        raise RuntimeError("DeepSeek返回空预测")
    result = json.loads(content)
    return result

def load_history():
    if not HISTORY_PATH.exists():
        return {"version": 1, "forecasts": [], "evaluations": []}
    obj = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    if not isinstance(obj.get("forecasts"), list) or not isinstance(obj.get("evaluations"), list):
        raise RuntimeError("预测历史文件结构损坏")
    return obj

def sanitize_forecast_prices(forecast, data):
    """Null out unverified model levels; retain only exact snapshot price anchors.
    This keeps strict price provenance while allowing the forecast run to finish safely."""
    allowed = {}
    for item in data["symbols"]:
        vals = {float(item["last_price"]), float(item["high_24h"]), float(item["low_24h"])}
        for candle in item["recent_15m_klines"]:
            vals.update(float(candle[k]) for k in ("open", "high", "low", "close"))
        allowed[item["symbol"]] = vals
    changes = []
    for row in forecast.get("forecasts", []):
        symbol = row.get("symbol")
        if symbol not in allowed:
            continue
        for field in ("target_price", "invalidation_price"):
            value = row.get(field)
            if value is None:
                continue
            if not isinstance(value, (int, float)):
                row[field] = None
                changes.append({"symbol": symbol, "horizon_hours": row.get("horizon_hours"), "field": field, "action": "set_null_non_numeric"})
                continue
            ref = float(row.get("reference_price", 0) or 0)
            exact = any(abs(float(value) - p) <= max(1e-8, abs(p) * 1e-8) for p in allowed[symbol])
            direction = row.get("direction")
            side_ok = True
            if field == "target_price" and direction == "up":
                side_ok = float(value) > ref
            elif field == "target_price" and direction == "down":
                side_ok = float(value) < ref
            elif field == "invalidation_price" and direction == "up":
                side_ok = float(value) < ref
            elif field == "invalidation_price" and direction == "down":
                side_ok = float(value) > ref
            if not exact or not side_ok:
                row[field] = None
                changes.append({"symbol": symbol, "horizon_hours": row.get("horizon_hours"), "field": field, "action": "set_null_unverified_or_wrong_side"})
    forecast["price_sanitization"] = {
        "policy": "仅保留快照中精确出现且方向合理的价位；模型自行估算的价位置为null，不阻断整份预测",
        "changes": changes
    }
    return forecast

def validate_forecast(forecast, data, prices):
    allowed_prices = {}
    for item in data["symbols"]:
        values = {float(item["last_price"]), float(item["high_24h"]), float(item["low_24h"])}
        for candle in item["recent_15m_klines"]:
            values.update(float(candle[k]) for k in ("open", "high", "low", "close"))
        allowed_prices[item["symbol"]] = values
    expected = {(s, h) for s in prices for h in HORIZONS}
    rows = forecast.get("forecasts", [])
    actual = set()
    for row in rows:
        symbol = row.get("symbol")
        horizon = row.get("horizon_hours")
        if symbol not in prices or horizon not in HORIZONS:
            raise RuntimeError(f"DeepSeek返回了非法标的/周期：{symbol}/{horizon}")
        key = (symbol, horizon)
        if key in actual:
            raise RuntimeError(f"DeepSeek重复返回预测：{key}")
        actual.add(key)
        if row.get("direction") not in ("up", "down", "sideways"):
            raise RuntimeError(f"非法方向：{row.get('direction')}")
        confidence = row.get("confidence")
        if not isinstance(confidence, (int, float)) or not 0 <= confidence <= 100:
            raise RuntimeError("confidence必须为0到100")
        if abs(float(row.get("reference_price", -1)) - prices[symbol]) > max(1e-8, prices[symbol] * 1e-8):
            raise RuntimeError(f"{symbol} reference_price与输入快照不一致")
        for field in ("target_price", "invalidation_price"):
            value = row.get(field)
            if value is not None and not isinstance(value, (int, float)):
                raise RuntimeError(f"{field}必须是数字或null")
            if value is not None and not any(abs(float(value) - allowed) <= max(1e-8, abs(allowed) * 1e-8) for allowed in allowed_prices[symbol]):
                raise RuntimeError(f"{symbol} 的{field}不在输入快照实际价位中")
    if actual != expected:
        raise RuntimeError(f"预测条数不完整：期望{len(expected)}，实际{len(actual)}")

def evaluate_due(history, data, price_map):
    snapshot_time = parse_time(data["fetched_at_utc"])
    current_by_symbol = {x["symbol"]: float(x["last_price"]) for x in data["symbols"]}
    already = {x["forecast_id"] for x in history["evaluations"]}
    new_evals = []
    for forecast in history["forecasts"]:
        fid = forecast["forecast_id"]
        if fid in already:
            continue
        target_time = parse_time(forecast["forecast_time_utc"])
        horizon = int(forecast["horizon_hours"])
        elapsed = (snapshot_time - target_time).total_seconds() / 3600
        if elapsed < horizon:
            continue
        symbol = forecast["symbol"]
        if symbol not in current_by_symbol:
            continue
        start = float(forecast["reference_price"])
        end = current_by_symbol[symbol]
        ret = (end / start - 1.0) * 100.0
        actual_dir = "up" if ret > DIRECTION_THRESHOLD_PCT else "down" if ret < -DIRECTION_THRESHOLD_PCT else "sideways"
        predicted = forecast["direction"]
        new_evals.append({
            "forecast_id": fid,
            "symbol": symbol,
            "horizon_hours": horizon,
            "forecast_time_utc": forecast["forecast_time_utc"],
            "evaluation_time_utc": data["fetched_at_utc"],
            "elapsed_hours": round(elapsed, 3),
            "reference_price": start,
            "actual_price": end,
            "actual_return_pct": round(ret, 5),
            "predicted_direction": predicted,
            "actual_direction": actual_dir,
            "correct": predicted == actual_dir,
            "confidence_score": forecast["confidence"]
        })
    history["evaluations"].extend(new_evals)
    return new_evals

def make_stats(history):
    rows = history["evaluations"]
    stats = []
    for symbol in ("BTCUSDT", "ETHUSDT", "BNBUSDT"):
        for horizon in HORIZONS:
            group = [x for x in rows if x["symbol"] == symbol and x["horizon_hours"] == horizon]
            n = len(group)
            stats.append({
                "symbol": symbol,
                "horizon_hours": horizon,
                "samples": n,
                "correct": sum(1 for x in group if x["correct"]),
                "accuracy_pct": round(100 * sum(1 for x in group if x["correct"]) / n, 2) if n else None,
                "avg_abs_return_pct": round(sum(abs(x["actual_return_pct"]) for x in group) / n, 5) if n else None
            })
    return stats

def main():
    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise RuntimeError("缺少DEEPSEEK_API_KEY")
    data = json.loads((BASE / "snapshot.json").read_text(encoding="utf-8"))
    price_map = {k: float(v["last_price"]) for k, v in validate_snapshot(data).items()}
    client = OpenAI(api_key=key, base_url="https://api.deepseek.com", timeout=120, max_retries=0)
    signal_report_path = BASE / "signal_report.json"
    if not signal_report_path.exists():
        raise RuntimeError("缺少独立量化信号报告，禁止只凭AI预测生成交易决策")
    signal_report = json.loads(signal_report_path.read_text(encoding="utf-8"))
    try:
        forecast = request_forecast(data, client, signal_report)
    finally:
        client.close()
    forecast = sanitize_forecast_prices(forecast, data)
    validate_forecast(forecast, data, price_map)

    history = load_history()
    new_evaluations = evaluate_due(history, data, price_map)
    forecast_time = data["fetched_at_utc"]
    added = 0
    for row in forecast["forecasts"]:
        fid_source = f"{forecast_time}|{row['symbol']}|{row['horizon_hours']}"
        fid = hashlib.sha256(fid_source.encode()).hexdigest()[:20]
        if any(x["forecast_id"] == fid for x in history["forecasts"]):
            continue
        history["forecasts"].append({
            "forecast_id": fid,
            "forecast_time_utc": forecast_time,
            "symbol": row["symbol"],
            "horizon_hours": row["horizon_hours"],
            "direction": row["direction"],
            "confidence": row["confidence"],
            "reference_price": row["reference_price"],
            "target_price": row.get("target_price"),
            "invalidation_price": row.get("invalidation_price"),
            "rationale": row.get("rationale", "")
        })
        added += 1
    history["updated_at_utc"] = iso_now()
    history["stats"] = make_stats(history)
    HISTORY_PATH.write_text(json.dumps(history, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    result = {
        "snapshot": data,
        "model": "deepseek-flash",
        "forecast": forecast,
        "independent_trade_signals": signal_report,
        "ai_trade_reviews": forecast.get("trade_reviews", []),
        "new_forecasts_added": added,
        "new_evaluations": new_evaluations,
        "performance": history["stats"],
        "total_forecasts": len(history["forecasts"]),
        "total_evaluations": len(history["evaluations"])
    }
    (BASE / "deepseek_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("===== DEEPSEEK STRUCTURED FORECAST =====", flush=True)
    print(json.dumps(forecast, ensure_ascii=False, indent=2), flush=True)
    print("===== NEW EVALUATIONS =====", flush=True)
    print(json.dumps(new_evaluations, ensure_ascii=False, indent=2), flush=True)
    print("===== PERFORMANCE =====", flush=True)
    print(json.dumps(history["stats"], ensure_ascii=False, indent=2), flush=True)
    print(f"TOTAL_FORECASTS={len(history['forecasts'])} TOTAL_EVALUATIONS={len(history['evaluations'])}", flush=True)

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FATAL: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
