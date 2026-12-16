"""Tencent public US-equity quote adapter.

qt.gtimg.cn is an unofficial public interface. Tencent quote field positions are
parsed using the common US quote layout and guarded by minimum field count.
"""
import re
import requests
from datetime import datetime, timezone

BASE = "https://qt.gtimg.cn/q="


def _float(fields, index):
    try:
        value = float(fields[index])
        return value if value == value else None
    except (IndexError, TypeError, ValueError):
        return None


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
        match = re.search(r'v_(us\\w+)="(.*?)";?', line)
        if not match:
            continue
        code, raw = match.group(1), match.group(2)
        fields = raw.split("~")
        # At least through intraday low [34] is required for a usable quote.
        if len(fields) < 35:
            continue
        price = _float(fields, 3)
        if price is None or price <= 0:
            continue
        rows[code.upper()] = {
            "symbol": code[2:],
            "name": fields[1] or None,
            "vendor_symbol": fields[2] or None,
            "last_price": price,
            "previous_close": _float(fields, 4),
            "open": _float(fields, 5),
            "volume_hands": _float(fields, 6),
            "change": _float(fields, 31),
            "change_pct": _float(fields, 32),
            "high": _float(fields, 33),
            "low": _float(fields, 34),
            "currency": fields[35] if len(fields) > 35 else None,
            "quote_time": fields[30] if len(fields) > 30 else None,
            "source": "Tencent qt.gtimg.cn",
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "raw_fields": raw,
        }
    missing = [s for s in symbols if s.upper() not in rows]
    if not rows:
        raise RuntimeError("Tencent returned no parseable US equity quotes.")
    return {"quotes": list(rows.values()), "requested": tickers, "missing": missing}
