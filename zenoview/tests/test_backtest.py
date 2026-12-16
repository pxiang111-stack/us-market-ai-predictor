import unittest
from backtest import run_backtest


class BacktestTests(unittest.TestCase):
    def test_requires_sufficient_history(self):
        result = run_backtest([])
        self.assertEqual(result["status"], "insufficient_data")

    def test_no_trade_when_no_breakout(self):
        candles = []
        for i in range(100):
            candles.append({"open":100.0,"high":101.0,"low":99.0,"close":100.0,
                            "volume":1000.0,"time":str(i)})
        result = run_backtest(candles)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["trade_count"], 0)


if __name__ == "__main__":
    unittest.main()
