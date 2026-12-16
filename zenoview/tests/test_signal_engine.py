import unittest
from datetime import datetime, timezone, timedelta
from engines.signal_engine import _ema, _rsi, _atr, _aggregate_4h, analyze_series


class SignalEngineTests(unittest.TestCase):
    def test_ema_returns_none_for_short_series(self):
        self.assertIsNone(_ema([1,2,3], 5))

    def test_rsi_flat_series_is_100_by_convention(self):
        self.assertEqual(_rsi([10.0]*20), 100.0)

    def test_atr_is_positive(self):
        candles = [{"high":i+2.0,"low":i,"close":i+1.0} for i in range(20)]
        self.assertGreater(_atr(candles, 14), 0)

    def test_aggregate_four_hour_ohlcv(self):
        start = datetime(2026, 12, 1, tzinfo=timezone.utc)
        hourly = []
        for i in range(4):
            hourly.append({
                "time": (start + timedelta(hours=i)).isoformat(),
                "open": 100+i, "high": 105+i, "low": 98+i,
                "close": 102+i, "volume": 10
            })
        bars = _aggregate_4h(hourly)
        self.assertEqual(len(bars), 1)
        self.assertEqual(bars[0]["open"], 100)
        self.assertEqual(bars[0]["high"], 108)
        self.assertEqual(bars[0]["low"], 98)
        self.assertEqual(bars[0]["close"], 105)
        self.assertEqual(bars[0]["volume"], 40)

    def test_insufficient_data_waits(self):
        result = analyze_series("TEST","unit",{"1d":[],"4h":[],"1h":[],"15m":[]})
        self.assertEqual(result["action"],"WAIT")
        self.assertIn("4小时", result["reason"])


if __name__ == "__main__":
    unittest.main()
