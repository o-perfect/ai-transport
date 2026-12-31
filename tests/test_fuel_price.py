"""Daily fuel price: cache, fallbacks and use in compare_routes, without the internet."""
import os
import pathlib
import tempfile
import time
import unittest
from unittest import mock

import requests

from agent import tools
from core import costs, fuel_price

FIXED = costs.load_assumptions()["fuel_price_usd_per_t"]


def answer(price="779.50", day="2026-12-16T00:00:00.000"):
    r = mock.Mock()
    r.json.return_value = [{"day": day, fuel_price.VLSFO: price}]
    return r


class FuelPrice(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = pathlib.Path(tmp.name) / ".cache" / "fuel_price.json"
        for p in (mock.patch.dict(os.environ, {"LIVE_FUEL_PRICE": ""}),
                  mock.patch.object(fuel_price, "CACHE_FILE", self.cache),
                  mock.patch.object(fuel_price, "_last_failure", 0.0)):
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.object(fuel_price.requests, "get", return_value=answer())
        self.get = p.start()
        self.addCleanup(p.stop)

    def age_cache(self):
        old = time.time() - 2 * fuel_price.MAX_AGE_S
        os.utime(self.cache, (old, old))

    def test_fetched_once_a_day(self):
        for _ in range(3):
            self.assertEqual(fuel_price.current(), {"usd_per_t": 779.5, "date": "2026-12-16"})
        self.assertEqual(self.get.call_count, 1)
        self.age_cache()
        self.get.return_value = answer("800", "2026-12-17T00:00:00.000")
        self.assertEqual(fuel_price.current()["usd_per_t"], 800)

    def test_outage_uses_last_price_and_waits_before_retrying(self):
        fuel_price.current()
        self.age_cache()
        self.get.side_effect = requests.ConnectionError
        self.assertEqual(fuel_price.current()["usd_per_t"], 779.5)
        self.assertEqual(fuel_price.current()["usd_per_t"], 779.5)
        self.assertEqual(self.get.call_count, 2)  # first fetch + one failed one

    def test_bad_answers_and_damaged_cache_give_none(self):
        self.cache.parent.mkdir()
        self.cache.write_text("{broken")
        empty = mock.Mock()
        empty.json.return_value = []
        for bad in (answer("0"), answer("nan"), answer("abc"), answer(day="soon"), empty):
            with self.subTest(bad=bad.json()), mock.patch.object(fuel_price, "_last_failure", 0.0):
                self.get.return_value = bad
                self.assertIsNone(fuel_price.current())

    def test_switched_off(self):
        with mock.patch.dict(os.environ, {"LIVE_FUEL_PRICE": "off"}):
            self.assertIsNone(fuel_price.current())
        self.get.assert_not_called()

    def compare(self, **kw):
        return tools.compare_routes("Shanghai", "Rotterdam", blocked_chokepoints=["Suez Canal"], **kw)

    def test_compare_routes_uses_and_cites_live_price(self):
        r = self.compare()
        for route in (r["baseline_route"], *r["alternatives"]):
            self.assertAlmostEqual(route["cost_usd"]["fuel"] / route["fuel_t"], 779.5, delta=0.2)
        self.assertEqual(r["assumptions"]["fuel_price_usd_per_t"], 779.5)
        self.assertEqual(r["assumptions"]["fuel_price_date"], "2026-12-16")
        self.assertIn("USDA", r["assumptions"]["sources"]["fuel_price_usd_per_t"])
        self.assertEqual(r["assumptions"]["sources"]["as_of"], "fuel price 2026-12-16, all other costs 2026-11-18")
        self.assertNotIn("USDA", costs.load_assumptions()["sources"]["fuel_price_usd_per_t"])  # not overwritten

    def test_price_in_the_question_wins(self):
        r = self.compare(fuel_price_usd_per_t=900)
        self.assertEqual(r["assumptions"]["fuel_price_usd_per_t"], 900)
        self.assertNotIn("fuel_price_date", r["assumptions"])
        self.get.assert_not_called()

    def test_outage_without_cache_equals_fixed_price(self):
        self.get.side_effect = requests.ConnectionError
        r = self.compare()
        self.assertEqual(r["assumptions"]["fuel_price_usd_per_t"], FIXED)
        with mock.patch.dict(os.environ, {"LIVE_FUEL_PRICE": "off"}):
            self.assertEqual(r, self.compare())


if __name__ == "__main__":
    unittest.main()
