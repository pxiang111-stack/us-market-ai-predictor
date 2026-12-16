import unittest
from unittest.mock import patch
from data_sources.tencent_us import fetch_quotes


class FakeResponse:
    def __init__(self, content):
        self.content = content
    def raise_for_status(self):
        return None


class TencentParserTests(unittest.TestCase):
    @patch("data_sources.tencent_us.requests.get")
    def test_us_quote_field_mapping(self, mocked_get):
        fields = [""] * 36
        fields[1] = "NVIDIA"
        fields[2] = "NVDA.OQ"
        fields[3] = "145.50"
        fields[4] = "140.00"
        fields[5] = "141.00"
        fields[6] = "12345"
        fields[30] = "16:00:00"
        fields[31] = "5.50"
        fields[32] = "3.93"
        fields[33] = "146.00"
        fields[34] = "139.50"
        fields[35] = "USD"
        payload = 'v_usNVDA="' + "~".join(fields) + '";'
        mocked_get.return_value = FakeResponse(payload.encode("gbk"))

        result = fetch_quotes(["NVDA"])
        quote = result["quotes"][0]
        self.assertEqual(quote["last_price"], 145.5)
        self.assertEqual(quote["previous_close"], 140.0)
        self.assertEqual(quote["open"], 141.0)
        self.assertEqual(quote["change"], 5.5)
        self.assertEqual(quote["change_pct"], 3.93)
        self.assertEqual(quote["high"], 146.0)
        self.assertEqual(quote["low"], 139.5)
        self.assertEqual(quote["quote_time"], "16:00:00")
        self.assertEqual(quote["currency"], "USD")


if __name__ == "__main__":
    unittest.main()
