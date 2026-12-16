"""Tencent public US-equity quote adapter.

Tencent's qt.gtimg.cn feed is a public unofficial interface. The raw payload is
preserved and numeric fields are parsed defensively; field meanings can change.
"""
import re
import requests
from datetime import datetime, timezone

BASE = "https://qt.gtimg.cn/q="


def fetch_quotes(tickers):
    symbols = [f"us{x.upper()}" for x in tickers]
    response = requests.get(
        BASE + ",".join(symbols),
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=20,
    )
    response.raise_for_status()
    text = response.content.decode("gbk", errors="replace")
    rows = {}
    for line in text.splitlines():
        match = re.search(r'v_(us\w+)="(.*?)";?', line)
        if not match:
            continue
        code, raw = match.group(1), match.group(2)
        fields = raw.split("~")
        def number(index):
            try:
                return float(fields[index]) if fields[index] else None
            except (IndexError, ValueError):
                return None
        rows[code.upper()] = {
            "symbol": code[2:],
            "name": fields[1] if len(fields) > 1 else None,
            "last_price": number(3),
            "change": number(4),
            "change_pct": number(5),
            "volume": number(6),
            "high": number(9),
            "low": number(10),
            "open": number(11),
            "previous_close": number(12),
            "source": "Tencent qt.gtimg.cn",
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "raw_fields": raw,
        }
    missing = [s for s in symbols if s.upper() not in rows]
    return {"quotes": list(rows.values()), "requested": tickers, "missing": missing}
