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


def synthetic_model(seed=0):
    """A model set up like api.fit, on made-up weekly levels: Normal weeks with
    a few surges, a long Reduced spell and a short closure."""
    rng = np.random.default_rng(seed)
    parts = [(0.0, 300, 0), (np.log(0.55), 80, 1), (np.log(0.05), 20, 2), (0.0, 100, 0)]
    level = np.concatenate([m + 0.15 * rng.standard_normal(n) for m, n, _ in parts])
    level[50:55] += 0.6  # a diversion surge, far above normal
    labels = np.concatenate([np.full(n, k) for _, n, k in parts])
    return DiagGaussianHMM(tied=(0,), trans_floor=api.TRANS_FLOOR,
                           fixed_means=np.log(api.STATE_SHARE)[:, None]).fit([level[:, None]], [labels])


class StatesFollowTrafficTest(unittest.TestCase):
    """States are bands of traffic level: less traffic never gives a milder state."""

    def setUp(self):
        self.model = synthetic_model()

    def test_state_centres_stay_as_defined(self):
        np.testing.assert_allclose(np.exp(self.model.means[:, 0]), api.STATE_SHARE)

    def test_one_variance_for_all_states(self):
        self.assertTrue(np.allclose(self.model.vars[:, 0], self.model.vars[0, 0]))

    def test_this_weeks_state_is_monotone_in_traffic(self):
        share = np.geomspace(0.01, 5, 400)
        states = self.model.log_emission_parts(np.log(share)[:, None]).sum(-1).argmax(1)
        self.assertTrue(np.all(np.diff(states) <= 0), "more traffic gave a worse state")
        self.assertEqual(states[-1], 0, "a surge far above normal must read as Normal")

    def test_cutoffs_split_the_bands(self):
        lo, hi = np.exp(self.model.cutoffs())
        self.assertAlmostEqual(lo, np.sqrt(1.0 * 0.5))  # tied variance: geometric midpoints
        self.assertAlmostEqual(hi, np.sqrt(0.5 * 0.1))

    def test_no_state_change_is_ruled_out(self):
        off = ~np.eye(3, dtype=bool)
        self.assertTrue(np.all(self.model.A[off] >= api.TRANS_FLOOR * 0.99))

    def test_explanation_adds_up_to_the_posterior_odds(self):
        x = np.log([[1.0], [0.9], [0.4], [0.35], [0.03]])
        post, prior = self.model.filter(x)
        t = len(x) - 1
        memory, parts = self.model.explain(x[t], prior[t], a="Closed", b="Reduced")
        self.assertAlmostEqual(memory + parts.sum(), np.log(post[t, 2] / post[t, 1]), places=6)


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
        self.model = synthetic_model()
        api.annotate(self.model, self.weeks)

    def test_expected_traffic_is_never_negative(self):
        self.assertGreaterEqual(self.weeks.exp_total.min(), 0)

    def assess(self, table):
        with mock.patch.object(api, "weekly_table", return_value=table), \
                mock.patch.object(api, "get_model", return_value=(self.model, {})):
            return api.assess("Bering Strait")

    def test_assess_reports_counts_instead_of_crashing(self):
        winter_week = self.weeks.index[self.weeks.exp_total < api.MIN_EXPECTED_FOR_SHARE][-1]
        r = self.assess(self.weeks.loc[:winter_week])
        self.assertNotIn("error", r)
        self.assertIsNone(r["traffic_per_day"]["total_share_of_normal_pct"])
        self.assertIn("transits/day", r["summary"])
        self.assertIn("too few", r["ship_mix"])

    def test_assess_describes_states_from_the_model(self):
        r = self.assess(self.weeks)
        bands = " ".join(r["notes"])
        self.assertIn("Normal above about 71%", bands)
        self.assertIn("Closed below 22%", bands)
        self.assertIn("runner-up", r["explanation"]["compares"])
        self.assertTrue(any(k.startswith("P_") and "_at_week_" in k for k in r["outlook"]))


if __name__ == "__main__":
    unittest.main()
