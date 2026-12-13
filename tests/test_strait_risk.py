"""strait_risk: PortWatch download/caching and near-empty straits. Offline, no network.

Run:  python -m unittest discover -s tests -t .
"""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from strait_risk import api, baseline, data, features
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


class RecentLevelTest(unittest.TestCase):
    """The recent normal level follows calm traffic and freezes during a disruption."""

    def setUp(self):
        self.index = pd.date_range("2019-01-01", "2024-12-31", freq="D")
        t = np.arange(len(self.index))
        self.resid = 0.1 * t / len(t)  # traffic slowly grows by 10% (log) over the period
        self.calm = np.ones(len(t), bool)

    def level(self, calm):
        return pd.Series(features.recent_level(self.index, self.resid, calm), index=self.index)

    def test_follows_growth(self):
        lv = self.level(self.calm)
        self.assertGreater(lv["2024-12"].mean(), lv["2020-12"].mean() + 0.05)

    def test_freezes_while_no_calm_days_arrive(self):
        calm = self.calm.copy()
        calm[self.index >= "2023-01-01"] = False  # a long disruption from 2023
        lv = self.level(calm)
        frozen = lv["2023-03-01":]  # after the 8-week gap, nothing new can come in
        self.assertAlmostEqual(frozen.min(), frozen.max())

    def test_first_weeks_get_the_first_level(self):
        # Until 60 calm days lie before the 8-week gap (late April 2019) there is no
        # history; those weeks take the first level computed, not zero.
        lv = self.level(self.calm)
        start = lv[:"2019-04-15"]
        self.assertNotEqual(start.iloc[0], 0)
        self.assertAlmostEqual(start.min(), start.max())
        self.assertAlmostEqual(start.iloc[0], lv["2019-05-05"], delta=0.005)


class EarlyWarningTest(unittest.TestCase):
    """Trend and early warning: evidence that traffic is moving toward a worse state."""

    def test_cusum_builds_up_and_resets(self):
        np.testing.assert_allclose(api._cusum(np.array([-1, 0.5, 0.7, -2, 3])), [0, 0.5, 1.2, 0, 3])

    def test_evidence_grows_as_traffic_slides(self):
        model = synthetic_model()
        share = [1.0] * 20 + [0.8, 0.72, 0.66, 0.6]  # a gradual drop, like Suez in Jan 2024
        idx = pd.date_range("2024-01-07", periods=len(share), freq="W-SUN")
        w = api.annotate(model, pd.DataFrame({"level": np.log(share)}, index=idx))
        ev = w.evidence_Reduced.to_numpy()
        self.assertEqual(ev[19], 0)
        self.assertTrue(np.all(np.diff(ev[21:]) > 0), "evidence must keep growing while traffic falls")
        self.assertGreater(ev[-1], api.WARNING_EVIDENCE)
        self.assertGreater(w.alone_Reduced.iloc[-1], 0.5)  # this week alone already looks Reduced
        self.assertEqual(w.hmm_state.iloc[21], "Normal")  # while memory still says Normal


class CalmWeeksTest(unittest.TestCase):
    """Which weeks a strait's normal traffic is learned from."""

    def table(self, states, p_normal=None):
        idx = pd.date_range("2024-01-07", periods=len(states), freq="W-SUN")
        p = np.where(np.array(states) == "Normal", 0.99, 0.0) if p_normal is None else p_normal
        return pd.DataFrame({"hmm_state": states, "P_Normal": p}, index=idx)

    def test_disruption_and_its_buffer_are_not_calm(self):
        states = ["Normal"] * 10 + ["Reduced"] * 3 + ["Normal"] * 10
        calm = baseline.calm_weeks(self.table(states)).to_numpy()
        b = baseline.BUFFER_WEEKS
        self.assertFalse(calm[10 - b:13 + b].any())
        self.assertTrue(calm[:10 - b].all() and calm[13 + b:].all())

    def test_unsure_weeks_are_not_calm(self):
        p = np.full(12, 0.99)
        p[5] = 0.8  # Normal, but not sure enough
        calm = baseline.calm_weeks(self.table(["Normal"] * 12, p)).to_numpy()
        self.assertFalse(calm[5])
        self.assertEqual(calm.sum(), 11)

    def test_weekly_flags_map_onto_days(self):
        calm = pd.Series([True, False], index=pd.DatetimeIndex(["2024-01-07", "2024-01-14"]))
        days = pd.date_range("2024-01-01", "2024-01-21", freq="D")  # Mon 1 Jan .. Sun 21 Jan
        flags = baseline.to_days(calm, days)
        self.assertTrue(flags[:7].all())      # week ending Sun 7 Jan
        self.assertFalse(flags[7:].any())     # week ending 14 Jan, and 21 Jan (unknown)

    def test_saved_calm_weeks_round_trip(self):
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(baseline, "CALM_FILE", Path(d) / "calm_weeks.csv"):
            calm = baseline.calm_weeks(self.table(["Normal"] * 8 + ["Closed"] * 2 + ["Normal"] * 8))
            baseline.save({"Suez Canal": calm})
            baseline.save({"Panama Canal": calm})  # merges, keeps Suez
            back = baseline.load_saved()
        self.assertEqual(set(back), {"Suez Canal", "Panama Canal"})
        self.assertTrue(baseline.same(back["Suez Canal"], calm))

    def test_which_straits_keep_the_fixed_baseline(self):
        days = pd.date_range("2019-01-01", "2023-12-31", freq="D")
        rng = np.random.default_rng(1)

        def strait(per_day):
            n = rng.poisson(per_day, len(days))
            return pd.DataFrame({"n_total": n, "n_container": n // 3, "n_tanker": n // 3,
                                 "n_dry_bulk": 0, "capacity": n * 1000}, index=days)
        with mock.patch.dict(baseline._fixed, clear=True):
            self.assertTrue(baseline.fixed_baseline("Cape of Good Hope", strait(60))[0])  # diversion route
            self.assertTrue(baseline.fixed_baseline("Torres Strait", strait(8))[0])       # too little traffic
            self.assertFalse(baseline.fixed_baseline("Suez Canal", strait(60))[0])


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
        self.assertEqual(len(r["trend"]["traffic_pct"]), api.TREND_WEEKS)
        self.assertEqual(set(r["trend"]["this_week_alone"]), set(api.STATES))
        if r["state"] != "Closed":
            self.assertIsInstance(r["early_warning"]["warning"], bool)
        self.assertTrue(any(k.startswith("P_") and "_at_week_" in k for k in r["outlook"]))


if __name__ == "__main__":
    unittest.main()
