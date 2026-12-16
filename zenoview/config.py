"""Central configuration for the independent ZenoView system."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
REPORT_DIR = ROOT / "reports"
DATA_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

US_TICKERS = [
    "SPY", "QQQ", "IWM", "SMH", "SOXX", "SOXL",
    "NVDA", "AMD", "AVGO", "MU", "TSM", "ARM", "ASML",
    "MSFT", "AAPL", "AMZN", "META", "GOOGL", "ORCL", "CRM",
    "PLTR", "SMCI", "APP", "MSTR", "COIN", "HOOD",
    "TLT", "GLD", "SLV", "XLE",
]
CRYPTO_SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
CRYPTO_INTERVALS = ["15m", "1h", "4h", "1d"]
YAHOO_INTERVALS = ["15m", "1h", "1d"]
