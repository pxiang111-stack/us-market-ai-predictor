#!/usr/bin/env python3
"""Fetch public Binance market data (no Binance API key) and ask DeepSeek for a short-term read."""
import json, os, sys
from datetime import datetime, timezone
import requests
from openai import OpenAI

BASE = "https://api.binance.com"
SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT"]
TIMEOUT = 15

def get_json(path, params):
    url = BASE + path
    try:
        r = requests.get(url, params=params, timeout=TIMEOUT,
                         headers={"User-Agent": "market-data-check/1.0"})
        if not r.ok:
            raise RuntimeError(f"HTTP {r.status_code} {r.reason}; url={r.url}; body={r.text[:1000]}")
        return r.json()
    except requests.RequestException as e:
        raise RuntimeError(f"{type(e).__name__}: {e}; url={url}") from e
    except ValueError as e:
        raise RuntimeError(f"JSON解析失败: {e}; url={url}; body={r.text[:1000]}") from e

def fetch_symbol(symbol):
    ticker = get_json("/api/v3/ticker/24hr", {"symbol": symbol})
    price = get_json("/api/v3/ticker/price", {"symbol": symbol})
    klines = get_json("/api/v3/klines", {"symbol": symbol, "interval": "15m", "limit": 16})
    if not isinstance(klines, list) or not klines:
        raise RuntimeError(f"{symbol}: Binance K线返回为空或格式异常: {klines!r}")
    bars = [{
        "time_utc": datetime.fromtimestamp(k[0] / 1000, timezone.utc).isoformat(),
        "open": float(k[1]), "high": float(k[2]), "low": float(k[3]),
        "close": float(k[4]), "base_volume": float(k[5]),
        "close_time_utc": datetime.fromtimestamp(k[6] / 1000, timezone.utc).isoformat(),
        "closed": int(k[6]) < int(datetime.now(timezone.utc).timestamp() * 1000)
    } for k in klines]
    return {
        "symbol": symbol,
        "last_price": float(price["price"]),
        "price_change_24h_pct": float(ticker["priceChangePercent"]),
        "high_24h": float(ticker["highPrice"]),
        "low_24h": float(ticker["lowPrice"]),
        "quote_volume_24h": float(ticker["quoteVolume"]),
        "trades_24h": int(ticker["count"]),
        "recent_15m_klines": bars
    }

def main():
    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise RuntimeError("缺少 DEEPSEEK_API_KEY；未调用 DeepSeek")
    print("开始请求 Binance 公共现货行情接口（不使用 Binance API Key）", flush=True)
    data = []
    for symbol in SYMBOLS:
        item = fetch_symbol(symbol)
        data.append(item)
        print(f"{symbol}: price={item['last_price']} 24h={item['price_change_24h_pct']:+.3f}% "
              f"24h_high={item['high_24h']} 24h_low={item['low_24h']} "
              f"15m_bars={len(item['recent_15m_klines'])}", flush=True)

    snapshot = {
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "provider": "Binance public REST API",
        "api_key_used": False,
        "symbols": data
    }
    compact = json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"))
    prompt = """你是短线加密市场分析员。仅依据下面刚刚从 Binance 公共接口抓取的数据给出简洁中文结论。
逐个判断 BTC、ETH、BNB 的短线波动结构（15分钟K线）、24小时动量、成交活跃度和市场情绪。
明确给出：整体情绪（偏多/中性/偏空）、短线波动状态、每个标的的关键观察位/风险、未来数小时的条件式情景。
不得声称拥有订单流/链上/新闻数据；不得编造概率、价格或指标。数据不足就明确说不足。
只做分析，不给自动下单指令。先说明数据抓取时间（UTC）及数据来源。\n\nBinance snapshot:\n""" + compact
    client = OpenAI(api_key=key, base_url="https://api.deepseek.com", timeout=90, max_retries=0)
    try:
        resp = client.chat.completions.create(
            model="deepseek-flash",
            messages=[
                {"role": "system", "content": "你是谨慎的短线市场分析员，只依据输入数据，不得虚构。"},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2,
            max_tokens=1800
        )
        conclusion = resp.choices[0].message.content or ""
        if not conclusion.strip():
            raise RuntimeError("DeepSeek 返回空结论")
    finally:
        client.close()
    result = {"snapshot": snapshot, "deepseek_model": "deepseek-flash", "deepseek_conclusion": conclusion}
    out = os.path.join(os.path.dirname(__file__), "latest_result.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("\n========== DeepSeek 短线结论 ==========", flush=True)
    print(conclusion, flush=True)
    print(f"\n结果文件: {out}", flush=True)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"FATAL: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        sys.exit(1)
