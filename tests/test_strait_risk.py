"""strait_risk: PortWatch download/caching and near-empty straits. Offline, no network.

Run:  python -m unittest discover -s tests -t .
"""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from strait_risk import api, data, features
from strait_risk.hmm import DiagGaussianHMM


class FakeResponse:
    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self.body


def rows(start, n):
    days = pd.date_range(start, periods=n, freq="D")
    return [{"date": str(d.date()), "n_total": 10, "n_container": 3, "n_tanker": 4,
             "n_dry_bulk": 3, "capacity": 1000} for d in days]


class LoadTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        patcher = mock.patch.object(data, "CACHE", Path(tmp.name))
        patcher.start()
        self.addCleanup(patcher.stop)

    def get(self, *bodies):
        return mock.patch.object(data._session, "get", side_effect=[FakeResponse(b) for b in bodies])

    def test_error_body_raises_and_writes_no_cache(self):
        # ArcGIS reports errors as HTTP 200 with an "error" body.
        with self.get({"error": {"code": 400, "message": "Invalid query"}}):
            with self.assertRaises(RuntimeError):
                data.load("chokepoint99")
        self.assertFalse((data.CACHE / "chokepoint99.csv").exists())

    def test_empty_result_raises(self):
        with self.get({"features": []}):
            with self.assertRaises(RuntimeError):
                data.load("chokepoint99")
        self.assertFalse((data.CACHE / "chokepoint99.csv").exists())

    def test_pages_until_server_says_done(self):
        # A server capping pages at 1000 must still give the whole history.
        first = {"features": [{"attributes": r} for r in rows("2019-01-01", 1000)],
                 "exceededTransferLimit": True}
        last = {"features": [{"attributes": r} for r in rows("2021-09-27", 500)]}
        with self.get(first, last) as get:
            df = data.load("chokepoint99")
        self.assertEqual(get.call_count, 2)
        self.assertEqual(len(df), 1500)

    def test_failed_refresh_falls_back_to_old_cache(self):
        page = {"features": [{"attributes": r} for r in rows("2019-01-01", 30)]}
        with self.get(page):
            data.load("chokepoint99")
        with self.get({"error": {"code": 500, "message": "down"}}):
            df = data.load("chokepoint99", max_age_hours=0)
        self.assertEqual(df.attrs["data_through"], "2019-01-30")


class NearEmptyStraitTest(unittest.TestCase):
    """A strait whose normal traffic is close to zero (Bering in winter)."""

    def setUp(self):
        days = pd.date_range("2019-01-01", "2024-12-31", freq="D")
        rng = np.random.default_rng(0)
        winter = np.cos(2 * np.pi * days.dayofyear / 365.25) > 0
        n = np.where(winter, 0, rng.poisson(6, len(days)))
        df = pd.DataFrame({"n_total": n, "n_container": n // 3, "n_tanker": n // 3,
                           "n_dry_bulk": 0, "capacity": n * 1000}, index=days)
        df.attrs["data_through"] = "2024-12-31"
        self.weeks = features.weekly(features.daily(df))

        # Any fitted model will do: three clear clusters of (level, gap).
        means = np.array([[0.0, 0.0], [-0.5, 0.4], [-2.8, -0.6]])
        X = np.vstack([means[k] + 0.1 * rng.standard_normal((40, 2)) for k in range(3)])
        labels = np.repeat(np.arange(3), 40)
        self.model = DiagGaussianHMM().fit([X], [labels])
        api.annotate(self.model, self.weeks)

    def test_expected_traffic_is_never_negative(self):
        self.assertGreaterEqual(self.weeks.exp_total.min(), 0)

    def test_assess_reports_counts_instead_of_crashing(self):
        winter_week = self.weeks.index[self.weeks.exp_total < api.MIN_EXPECTED_FOR_SHARE][-1]
        table = self.weeks.loc[:winter_week]
        with mock.patch.object(api, "weekly_table", return_value=table), \
                mock.patch.object(api, "get_model", return_value=(self.model, {})):
            r = api.assess("Bering Strait")
        self.assertNotIn("error", r)
        self.assertIsNone(r["traffic_per_day"]["total_share_of_normal_pct"])
        self.assertIn("transits/day", r["summary"])


if __name__ == "__main__":
    unittest.main()
