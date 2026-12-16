import unittest
from engines.signal_engine import _ema, _rsi, _atr, analyze_series


class SignalEngineTests(unittest.TestCase):
    def test_ema_returns_none_for_short_series(self):
        self.assertIsNone(_ema([1,2,3], 5))

    def test_rsi_flat_series_is_100_by_convention(self):
        self.assertEqual(_rsi([10.0]*20), 100.0)

    def test_atr_is_positive(self):
        candles = [{"high":i+2.0,"low":i,"close":i+1.0} for i in range(20)]
        self.assertGreater(_atr(candles, 14), 0)

    def test_insufficient_data_waits(self):
        result = analyze_series("TEST","unit",{"1d":[],"1h":[],"15m":[]})
        self.assertEqual(result["action"],"WAIT")


if __name__ == "__main__":
    unittest.main()
