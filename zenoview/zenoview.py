#!/usr/bin/env python3
"""Unified ZenoView collector. Collection is independent from the legacy committee."""
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from config import DATA_DIR, US_TICKERS, CRYPTO_SYMBOLS
from data_sources.tencent_us import fetch_quotes
from data_sources.yahoo_us import fetch_history_and_options
from data_sources.binance_crypto import fetch_spot, fetch_futures
from data_sources.bybit_derivatives import fetch_derivatives\nfrom data_sources.okx_derivatives import fetch_derivatives as fetch_okx_derivatives
from data_sources.macro_public import fetch_macro
from engines.signal_engine import run_signal_engine
from ai.deepseek_review import review_signals


def utc_now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def safe_call(name, fn):
    try:
        result = fn()
        return {"status": "ok", "source": name, "data": result, "error": None}
    except Exception as exc:
        return {"status": "unavailable", "source": name, "data": None,
                "error": f"{type(exc).__name__}: {exc}"}


def main():
    started = utc_now()
    sections = {
        "us_tencent_quotes": safe_call("Tencent", lambda: fetch_quotes(US_TICKERS)),
        "us_yahoo_history_options": safe_call(
            "Yahoo Finance", lambda: fetch_history_and_options(US_TICKERS)
        ),
        "crypto_spot": safe_call("Binance Spot", lambda: fetch_spot(CRYPTO_SYMBOLS)),
        "crypto_futures": safe_call("Binance USD-M Futures", lambda: fetch_futures(CRYPTO_SYMBOLS)),
        "crypto_derivatives_bybit": safe_call("Bybit public derivatives", lambda: fetch_derivatives(CRYPTO_SYMBOLS)),
        "crypto_derivatives_okx": safe_call("OKX public derivatives", lambda: fetch_okx_derivatives(CRYPTO_SYMBOLS)),
        "macro": safe_call("Public macro sources", fetch_macro),
    }
    snapshot = {
        "schema_version": 1,
        "system": "ZenoView",
        "generated_at_utc": started,
        "completed_at_utc": utc_now(),
        "api_keys_used_for_market_data": False,
        "sections": sections,
        "data_quality": {
            "available_sections": [k for k, v in sections.items() if v["status"] == "ok"],
            "unavailable_sections": {
                k: v["error"] for k, v in sections.items() if v["status"] != "ok"
            },
            "stale_data_policy": "No stale quote is relabeled as live; source timestamps are retained.",
        },
    }
    signal_report = safe_call("ZenoView Quant Engine", lambda: run_signal_engine(snapshot))
    snapshot["quantitative_analysis"] = signal_report
    if signal_report["status"] == "ok":
        snapshot["deepseek_review"] = review_signals(snapshot, signal_report["data"])
    else:
        snapshot["deepseek_review"] = {"status": "skipped", "reason": "quant engine unavailable"}
    out = DATA_DIR / "market_snapshot.json"
    out.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "generated_at_utc": started,
        "output": str(out),
        "sections": {k: v["status"] for k, v in sections.items()},
        "errors": snapshot["data_quality"]["unavailable_sections"],
        "quant_status": snapshot["quantitative_analysis"]["status"],
        "signal_count": (snapshot["quantitative_analysis"].get("data") or {}).get("signal_count"),
        "deepseek_status": snapshot["deepseek_review"].get("status"),
    }, ensure_ascii=False, indent=2))
    # Core crypto + equity feeds are expected; optional macro/options may be unavailable.
    if sections["us_tencent_quotes"]["status"] != "ok" and sections["us_yahoo_history_options"]["status"] != "ok":
        sys.exit("Both Tencent and Yahoo US equity feeds failed.")
    if sections["crypto_spot"]["status"] != "ok":
        sys.exit("Binance Spot feed failed; no crypto placeholder data will be emitted.")


if __name__ == "__main__":
    main()
