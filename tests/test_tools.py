"""Agent tools, routing network and cost model, without the LLM.

Run:  python -m unittest discover -s tests -t .
Tests that need the internet (PortWatch, Google News) skip themselves when it is unreachable.
"""
import json
import math
import pathlib
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor

import httpx2
import requests

import strait_risk
from agent import network as net
from agent import tools
from unittest import mock

from agent import core
from agent.core import run_tool
from core import costs

SHIPS = costs.ship_types()


def route_cards(r):
    return [r["baseline_route"], *(r["alternatives"] if isinstance(r["alternatives"], list) else [])]


class NameResolution(unittest.TestCase):
    def test_chokepoint_aliases(self):
        for raw, want in [("suez", "Suez Canal"), ("red sea", "Bab el-Mandeb Strait"),
                          ("Hormuz", "Strait of Hormuz"), ("Cape", "Cape of Good Hope")]:
            with self.subTest(raw=raw):
                self.assertEqual(net.resolve(raw), want)

    def test_port_names_aliases_and_locodes(self):
        self.assertEqual(net.resolve_port("rotterdam"), "Rotterdam")
        self.assertEqual(net.resolve("NYC"), "New York")
        for raw in ["Sydney", "Sydney, Australia", "AUSYD", "Antwerp", "Cape Town", "Oslo"]:
            with self.subTest(raw=raw):
                self.assertIsNotNone(net.resolve_port(raw))

    def test_unknown_or_blank_port_is_none(self):
        for raw in ["Xyzabcq", "", "   "]:
            with self.subTest(raw=raw):
                self.assertIsNone(net.resolve_port(raw))

    def test_suggestions_for_typos(self):
        self.assertTrue(any("Rotterdam" in (s or "") for s in net.suggest_ports("Rotterdm")))

    def test_port_country(self):
        self.assertEqual(net.port_country("Piraeus"), "GR")
        self.assertEqual(net.port_country(net.resolve_port("Antwerp")), "BE")
        self.assertEqual(net.port_country(net.resolve_port("Oslo")), "NO")


class CostModel(unittest.TestCase):
    ulcv = SHIPS["ulcv"]

    def test_eight_ship_types_and_size_limits(self):
        self.assertEqual(len(SHIPS), 8)
        expected = {"ulcv": {"Panama Canal"}, "capesize": {"Panama Canal"},
                    "vlcc": {"Suez Canal", "Panama Canal"}}
        for sid, ship in SHIPS.items():
            with self.subTest(ship=sid):
                self.assertEqual(set(costs.too_big_for(ship, tools.PASSAGES)), expected.get(sid, set()))

    def test_total_is_sum_of_parts(self):
        c = costs.voyage_cost(10000, ["Suez Canal", "Bab el-Mandeb Strait"], self.ulcv, ets_share=0.5)
        self.assertTrue(math.isclose(c.total, c.fuel + c.charter_time + c.canal_tolls
                                     + c.war_risk_insurance + c.eu_ets))

    def test_tolls_war_risk_and_waiting(self):
        c = costs.voyage_cost(10000, ["Suez Canal", "Bab el-Mandeb Strait"], self.ulcv)
        self.assertAlmostEqual(c.canal_tolls, 700_000 * self.ulcv.toll_factor)
        self.assertAlmostEqual(c.war_risk_insurance, 0.01 * self.ulcv.hull_value_usd)
        self.assertEqual(c.canal_waiting_days, 1.0)

    def test_war_risk_override_and_flagging(self):
        c = costs.voyage_cost(10000, ["Bab el-Mandeb Strait"], self.ulcv, war_risk_premium_pct=0)
        self.assertEqual(c.war_risk_insurance, 0)
        c = costs.voyage_cost(10000, ["Malacca Strait"], self.ulcv, flagged_war_risk=("Malacca Strait",))
        self.assertAlmostEqual(c.war_risk_insurance, 0.007 * self.ulcv.hull_value_usd)

    def test_faster_burns_more_fuel(self):
        fast = costs.voyage_cost(10000, [], self.ulcv, speed_knots=20)
        slow = costs.voyage_cost(10000, [], self.ulcv, speed_knots=12)
        self.assertGreater(fast.fuel, slow.fuel)
        self.assertLess(fast.sea_days, slow.sea_days)

    def test_eu_ets_shares(self):
        self.assertEqual([costs.eu_ets_share(*p) for p in (("NL", "DE"), ("NL", "CN"), ("CN", "US"))], [1.0, 0.5, 0.0])

    def test_non_positive_speed_rejected(self):
        with self.assertRaises(ValueError):
            costs.voyage_cost(10000, [], self.ulcv, speed_knots=-5)


class CompareRoutes(unittest.TestCase):
    def test_suez_closure(self):
        r = tools.compare_routes("Shanghai", "Rotterdam", blocked_chokepoints=["Suez Canal"])
        self.assertIn("Suez Canal", r["baseline_route"]["chokepoints"])
        self.assertTrue(r["alternatives"])
        for a in r["alternatives"]:
            self.assertNotIn("Suez Canal", a["chokepoints"])
            self.assertEqual(a["extra_vs_baseline"]["cost_usd"],
                             a["cost_usd"]["total"] - r["baseline_route"]["cost_usd"]["total"])
        self.assertTrue(any("Cape of Good Hope" in a["chokepoints"] for a in r["alternatives"]))
        self.assertEqual(len(r["_geometry"]["features"]), 1 + len(r["alternatives"]))

    def test_cost_parts_add_up(self):
        r = tools.compare_routes("Shanghai", "Rotterdam", blocked_chokepoints=["Suez Canal"])
        for card in route_cards(r):
            c = card["cost_usd"]
            self.assertLessEqual(abs(c["total"] - (c["fuel"] + c["charter_time"] + c["canal_tolls"]
                                                   + c["war_risk_insurance"] + c["eu_ets"])), 3)

    def test_unblocked_baseline_not_repeated(self):
        r = tools.compare_routes("Shanghai", "Rotterdam")
        alts = r["alternatives"] if isinstance(r["alternatives"], list) else []
        self.assertFalse([a for a in alts if a["chokepoints"] == r["baseline_route"]["chokepoints"]])

    def test_every_ship_respects_size_limits(self):
        for sid in SHIPS:
            with self.subTest(ship=sid):
                r = tools.compare_routes("Singapore", "Rotterdam", vessel_type=sid)
                self.assertNotIn("error", r)
                for card in route_cards(r):
                    self.assertFalse(set(card["chokepoints"]) & set(r["vessel_cannot_use"]))

    def test_no_feasible_route(self):
        r = tools.compare_routes("Ras Tanura", "Rotterdam", blocked_chokepoints=["Strait of Hormuz"],
                                 vessel_type="vlcc")
        self.assertEqual(r["alternatives"], "No feasible route with these blockages")

    def test_cape_horn_is_named(self):
        r = tools.compare_routes("Shanghai", "Rotterdam", blocked_chokepoints=["Suez Canal", "Cape of Good Hope"])
        self.assertIn("Cape Horn", r["alternatives"][0]["other_passages"])

    def test_bad_inputs_give_errors(self):
        cases = [
            dict(origin="Atlantis", destination="Rotterdam"),
            dict(origin="Shanghai", destination="Rotterdam", vessel_type="submarine"),
            dict(origin="Rotterdam", destination="Rotterdam"),
            dict(origin="Shanghai", destination="Rotterdam", speed_knots=-5),
            dict(origin="Shanghai", destination="Rotterdam", speed_knots="fast"),
            dict(origin="Shanghai", destination="Rotterdam", war_risk_premium_pct=99),
        ]
        for args in cases:
            with self.subTest(args=args):
                self.assertIn("error", tools.compare_routes(**args))

    def test_lenient_inputs_are_accepted(self):
        r = tools.compare_routes("Shanghai", "Rotterdam", blocked_chokepoints="Suez Canal", speed_knots="14")
        self.assertEqual(r["blocked"], ["Suez Canal"])
        self.assertEqual(r["assumptions"]["speed_knots"], 14.0)
        r = tools.compare_routes("Shanghai", "Rotterdam", blocked_chokepoints=["Taiwan Strait"])
        self.assertEqual(r["unrecognised_blocked"], ["Taiwan Strait"])
        r = tools.compare_routes("Shanghai", "Rotterdam", war_risk_chokepoints=["Red Sea"])
        self.assertIn("Bab el-Mandeb Strait", r["_geometry"]["scenario"]["war_risk"])

    def test_eu_ets_share_from_ports(self):
        self.assertEqual(tools.compare_routes("Antwerp", "Rotterdam")["eu_ets_share_of_co2"], 1.0)
        self.assertEqual(tools.compare_routes("Shanghai", "Rotterdam")["eu_ets_share_of_co2"], 0.5)


class AffectedRoutes(unittest.TestCase):
    def test_every_chokepoint(self):
        for cp in net.CHOKEPOINTS:
            with self.subTest(chokepoint=cp):
                r = tools.find_affected_routes(cp)
                self.assertNotIn("error", r)
                self.assertEqual(r["links_total"], 231)
                days = [row.get("extra_days", 1e9) for row in r["affected"]]
                self.assertEqual(days, sorted(days, reverse=True))

    def test_known_figures(self):
        self.assertEqual(tools.find_affected_routes("Strait of Hormuz")["links_cut"], 40)
        self.assertEqual(tools.find_affected_routes("Suez Canal")["links_affected"], 84)

    def test_errors(self):
        self.assertIn("error", tools.find_affected_routes("Taiwan Strait"))
        self.assertIn("error", tools.find_affected_routes("Suez Canal", speed_knots=-1))


class ToolDispatch(unittest.TestCase):
    def test_errors_go_back_to_the_model(self):
        self.assertTrue(run_tool("teleport", {})["error"].startswith("Unknown tool"))
        self.assertIn("Bad arguments", run_tool("compare_routes", {"origin": "Shanghai"})["error"])
        self.assertIn("Bad arguments", run_tool("compare_routes", {"origin": "A", "destination": "B", "x": 1})["error"])


class LiveData(unittest.TestCase):
    """Needs the internet; skipped when the services can't be reached."""

    def _call(self, name, args):
        r = run_tool(name, args)
        if "error" in r and any(s in r["error"] for s in ("Connection", "Timeout", "unavailable", "HTTPError")):
            self.skipTest(f"{name}: {r['error'][:80]}")
        return r

    def test_portwatch_traffic(self):
        r = self._call("get_chokepoint_traffic", {"chokepoint": "suez canal", "days": 7})
        self.assertNotIn("error", r)
        self.assertEqual(len(r["_series"]["date"]), 7)
        self.assertGreater(r["daily_averages"]["n_total"]["recent_avg"], 0)

    def test_unknown_chokepoint(self):
        self.assertIn("Known", tools.get_chokepoint_traffic("Narnia Strait")["error"])

    def test_port_disruption_with_trade_partner(self):
        r = self._call("assess_port_disruption", {"port": "Rotterdam", "trade_partner": "Shanghai"})
        self.assertEqual(r["portwatch_port"], "Rotterdam, The Netherlands")
        self.assertIn(r["status"], ("normal", "reduced activity", "severely disrupted"))
        self.assertTrue(r["alternative_ports"])
        for a in r["alternative_ports"]:
            self.assertLessEqual(a["distance_from_disrupted_port_km"], 500)
            self.assertIn("extra_vs_disrupted_port", a["voyage_from_trade_partner"])
        self.assertEqual(r["voyage"]["to_disrupted_port"]["distance_nm"],
                         tools.compare_routes("Shanghai", "Rotterdam")["baseline_route"]["distance_nm"])

    def test_port_matching_and_events(self):
        try:
            ports = tools._portwatch_ports()
        except (RuntimeError, requests.RequestException) as e:  # PortWatch rate limit, outage or offline
            self.skipTest(str(e)[:80])
        if not ports:
            self.skipTest("PortWatch ports database unreachable")
        for ours, theirs in [("Rotterdam", "Rotterdam, The Netherlands"), ("Los Angeles", "Los Angeles-Long Beach, United States"),
                             ("Ende, Indonesia (IDENE)", "Ende, Indonesia"), ("Antwerpen, Belgium (BEANR)", "Antwerp, Belgium")]:
            with self.subTest(port=ours):
                self.assertEqual(tools._match_portwatch_port(ours, ports)["fullname"], theirs)
        r = self._call("assess_port_disruption", {"port": "Ende, Indonesia (IDENE)"})
        self.assertTrue(any("Earthquake" in e["event"] for e in r["disruption_events_last_12_months"]))

    def test_port_disruption_errors(self):
        self.assertIn("Unknown port", tools.assess_port_disruption("Atlantis")["error"])
        self.assertIn("days must be", tools.assess_port_disruption("Rotterdam", days="abc")["error"])
        r = self._call("assess_port_disruption", {"port": "Rotterdam", "trade_partner": "Atlantis"})
        self.assertIn("Unknown port", r["error"])

    def test_news(self):
        r = self._call("get_news", {"query": "Suez Canal shipping", "days": 99})
        self.assertEqual(r["days"], 30)


class ParallelRouting(unittest.TestCase):
    """The agent runs its tools in parallel, so queries with different closures overlap."""

    def test_closures_hold_when_queries_overlap(self):
        gulf = [(p, "Ningbo", ("Strait of Hormuz",)) for p in ("Ras Tanura", "Jebel Ali", "Ras Laffan")]
        suez = [("Shanghai", q, b) for q in ("Rotterdam", "Hamburg", "Piraeus")
                for b in ((), ("Suez Canal",), ("Suez Canal", "Cape of Good Hope"))]
        queries = [(net.resolve_port(a), net.resolve_port(b), closed) for a, b, closed in gulf + suez]
        net._searoute.cache_clear()
        alone = [net.route(*q) for q in queries]
        self.assertEqual(alone[:3], [None] * 3)  # there is no other way out of the Gulf
        self.addCleanup(sys.setswitchinterval, sys.getswitchinterval())
        sys.setswitchinterval(1e-5)  # switch threads often, so an overlap shows up every time
        for _ in range(3):
            net._searoute.cache_clear()
            with ThreadPoolExecutor(max_workers=8) as pool:
                self.assertEqual(list(pool.map(lambda q: net.route(*q), queries)), alone)


class NamedPassages(unittest.TestCase):
    def test_kanmon_is_named_when_the_korea_strait_is_closed(self):
        r = tools.compare_routes("Busan", "Shanghai", blocked_chokepoints=["Korea Strait"])
        alt = r["alternatives"][0]
        self.assertNotIn("Korea Strait", alt["chokepoints"])
        self.assertEqual(alt["other_passages"], ["Kanmon Strait"])
        self.assertEqual(r["baseline_route"]["other_passages"], [])


class PortWatchOutage(unittest.TestCase):
    """While PortWatch rate-limits, the agent must not burn its steps retrying it."""

    def test_portwatch_tools_are_not_retried_and_routes_still_run(self):
        replies = iter([
            ("", [{"id": "1", "name": "assess_chokepoint_risk", "arguments": '{"chokepoints": ["Suez Canal"]}'}], None),
            ("", [{"id": "5", "name": "get_news", "arguments": '{"query": "suez"}'},
                  {"id": "2", "name": "get_chokepoint_traffic", "arguments": '{"chokepoint": "Suez Canal"}'},
                  {"id": "3", "name": "compare_routes",
                   "arguments": '{"origin": "Shanghai", "destination": "Rotterdam"}'}], None),
            ("", [{"id": "4", "name": "decide_route", "arguments": json.dumps({
                "comparison_id": "C1", "recommended_route_id": "baseline", "rationale": "ok",
                "route_risks": [{"route_id": r, "risk": "Low", "reason": "news"}
                                for r in ("baseline", "option_1", "option_2", "option_3")]})}], None),
            ("answer", [], None),
        ])
        calls = []

        def down(*a, **k):
            calls.append(1)
            raise RuntimeError("PortWatch error for chokepoint1: {'code': 429, 'message': 'Too many requests.'}")

        fns = {**core.FUNCTIONS, "get_news": lambda query: {"maritime": []}, "assess_chokepoint_risk": down, "get_chokepoint_traffic": down}
        with (mock.patch.object(core, "_stream_completion", lambda *a: next(replies)),
              mock.patch.object(core, "FUNCTIONS", fns),
              mock.patch.object(strait_risk, "assess_many", down)):
            out = core.run_agent([{"role": "user", "content": "x"}], client=object())
        tools_run = [e for e in out["trace"] if e["type"] == "tool"]
        by_name = {e["name"]: e["result"] for e in tools_run}
        self.assertEqual(len(calls), 1)  # the later PortWatch calls were answered without a request
        self.assertTrue(all("not answering" in by_name[n]["error"]
                            for n in ("assess_chokepoint_risk", "get_chokepoint_traffic")))
        self.assertIn("baseline_route", by_name["compare_routes"])
        self.assertIn("unavailable", by_name["compare_routes"]["risk_evidence"])
        self.assertEqual(by_name["decide_route"]["recommended"]["route_id"], "baseline")
        self.assertEqual(out["answer"], "answer")

    def test_other_errors_do_not_trip_the_guard(self):
        self.assertFalse(core._portwatch_down("get_chokepoint_traffic", {"error": "Unknown chokepoint 'X'"}))
        self.assertFalse(core._portwatch_down("compare_routes", {"error": "PortWatch error 429"}))
        self.assertTrue(core._portwatch_down("assess_port_disruption", {
            "error": "ReadTimeout: HTTPSConnectionPool(host='services9.arcgis.com')"}))


class ModelFallback(unittest.TestCase):
    """A model that hangs is swapped for its FALLBACK at once, and skipped on the next turn."""

    def setUp(self):
        core._model_down_until.clear()
        self.addCleanup(core._model_down_until.clear)

    def run_with(self, hanging, model, events=None):
        import openai

        def read(client, kwargs, emit, content):
            self.asked.append(kwargs["model"])
            if kwargs["model"] in hanging:
                raise openai.APITimeoutError(request=httpx2.Request("POST", core.BASE_URL))
            return "answer", [], None

        with mock.patch.object(core, "_read_stream", read), mock.patch.object(core.time, "sleep"):
            return core.run_agent([{"role": "user", "content": "x"}], model=model,
                                  on_event=[].append if events is None else events.append, client=object())

    def test_timeout_switches_model_and_remembers_it(self):
        self.asked, events = [], []
        out = self.run_with({"deepseek-chat"}, "deepseek-chat", events)
        self.assertEqual(self.asked, ["deepseek-chat", "qwen"])
        self.assertEqual(out["model"], "qwen")
        self.assertIn("switching to qwen", next(e for e in events if e["type"] == "retry")["reason"])
        self.run_with({"deepseek-chat"}, "deepseek-chat")
        self.assertEqual(self.asked[2:], ["qwen"])  # no 30 s wait on deepseek-chat again

    def test_switches_only_once_when_both_hang(self):
        import openai
        self.asked = []
        with self.assertRaises(openai.APITimeoutError):
            self.run_with({"deepseek-chat", "qwen"}, "deepseek-chat")
        self.assertEqual(self.asked, ["deepseek-chat", "qwen", "qwen"])  # MAX_ATTEMPTS, no ping-pong


class StreamParsing(unittest.TestCase):
    def test_markup_leaked_into_a_tool_name_is_cut_off(self):
        import contextlib
        import json
        from types import SimpleNamespace
        chunk = {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "1", "function": {
            "name": 'get_chokepoint_traffic" string="false', "arguments": '{"chokepoint": "Panama Canal"}'}}]}}]}
        resp = SimpleNamespace(iter_lines=lambda: ["data: " + json.dumps(chunk), "data: [DONE]"])
        def create(**kw):
            return contextlib.nullcontext(resp)
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            with_streaming_response=SimpleNamespace(create=create))))
        _, calls, _ = core._read_stream(client, {}, lambda e: None, [])
        self.assertEqual(calls[0]["name"], "get_chokepoint_traffic")


class AffectedLinksCache(unittest.TestCase):
    def test_second_call_is_read_from_disk(self):
        import tempfile
        from agent import network as net
        real, calls = net.route, []

        def route(a, b, no_go=()):
            calls.append((a, b))
            return real(a, b, no_go)

        with (tempfile.TemporaryDirectory() as d, mock.patch.object(tools, "CACHE_DIR", pathlib.Path(d)),
              mock.patch.object(net, "route", route)):
            first = tools.find_affected_routes("Panama Canal")
            n = len(calls)
            again = tools.find_affected_routes("Panama Canal", speed_knots=10)
        self.assertGreater(n, 0)
        self.assertEqual(len(calls), n)  # no routing the second time
        self.assertEqual(first["links_affected"], again["links_affected"])
        self.assertEqual(again["speed_knots"], 10)  # sea days still follow the speed


if __name__ == "__main__":
    unittest.main()
