"""The agent's route decision: validation, the agent loop around it, and that the UI
shows exactly that decision. Scripted model replies, no LLM, no network.

Run:  python -m unittest discover -s tests -t .
"""
import json
import unittest
from unittest import mock

from agent import core, decision, tools
from app_chat import latest_geometry, tool_tables_markdown
from eval.baseline_eval import numeric_values
from eval.requirements_suite import decision_checks, no_route_offered
from ui import components as ui

NEWS = {"type": "tool", "name": "get_news", "result": {"maritime": [], "general": []}}


def comparison(cid="C1", **kw):
    r = tools.compare_routes(kw.pop("origin", "Shanghai"), kw.pop("destination", "Rotterdam"), **kw)
    return {**r, "comparison_id": cid}


def event(r, name="compare_routes"):
    return {"type": "tool", "name": name, "result": r}


def rate_all(r, risk="Medium"):
    return [{"route_id": rid, "risk": risk, "reason": "evidence"} for rid in decision.routes_of(r)]


class Options(unittest.TestCase):
    def test_a_route_around_the_war_risk_area_is_always_offered(self):
        r = comparison()  # nothing closed; the three nearest options all pass the Red Sea
        self.assertTrue(any("Bab el-Mandeb Strait" not in x["chokepoints"] for x in r["alternatives"]))
        self.assertLessEqual(len(r["alternatives"]), 3)

    def test_shortest_and_cheapest_safe_routes_are_offered(self):
        r = comparison(origin="Oslo", destination="Shanghai", vessel_type="panamax_box")  # Panama is shorter, the Cape cheaper
        via = [c for x in r["alternatives"] for c in x["chokepoints"]]
        self.assertIn("Panama Canal", via)
        self.assertIn("Cape of Good Hope", via)

    def test_unavoidable_war_risk_still_gives_routes(self):
        r = comparison(origin="Ras Tanura")  # every route leaves through Hormuz
        self.assertTrue(all("Strait of Hormuz" in x["chokepoints"] for x in decision.routes_of(r).values()))
        self.assertTrue(any("Bab el-Mandeb Strait" not in x["chokepoints"] for x in r["alternatives"]))

    def test_closed_strait_is_not_also_war_risk(self):
        s = comparison(blocked_chokepoints=["Bab el-Mandeb Strait"])["_geometry"]["scenario"]
        self.assertFalse(set(s["blocked"]) & set(s["war_risk"]))


class DecideRoute(unittest.TestCase):
    def setUp(self):
        self.r = comparison(blocked_chokepoints=["Suez Canal"])
        self.trace = [NEWS, event(self.r)]

    def decide(self, trace=None, **kw):
        args = dict(comparison_id="C1", route_risks=rate_all(self.r), recommended_route_id="option_1",
                    rationale="Best balance.") | kw
        return decision.decide_route(self.trace if trace is None else trace, **args)

    def test_valid_decision(self):
        d = self.decide(alternative_route_id="option_2")
        self.assertEqual(d["recommended"]["route_id"], "option_1")
        self.assertEqual(d["_geometry"]["decision"]["alternative"], "option_2")
        self.assertEqual(d["recommended"]["cost_usd"], self.r["alternatives"][0]["cost_usd"]["total"])

    def test_rejected(self):
        cases = {
            "unknown comparison": dict(comparison_id="C9"),
            "unknown route": dict(recommended_route_id="option_9"),
            "passes a closure": dict(recommended_route_id="baseline"),
            "same alternative": dict(alternative_route_id="option_1"),
            "alternative only": dict(recommended_route_id="none", alternative_route_id="option_1"),
            "route not rated": dict(route_risks=rate_all(self.r)[:2]),
            "bad rating": dict(route_risks=rate_all(self.r, "Fine")),
            "no news": dict(trace=[event(self.r)]),
        }
        for label, kw in cases.items():
            with self.subTest(case=label):
                self.assertIn("error", self.decide(**kw))

    def test_closed_route_is_critical_whatever_the_model_says(self):
        d = self.decide(route_risks=rate_all(self.r, "Low"))
        self.assertEqual(d["route_risks"]["baseline"]["risk"], "Critical")

    def test_a_strait_the_model_sees_as_closed_is_at_least_high_risk(self):
        self.r["risk_evidence"] = {"Cape of Good Hope": {"state": "Closed"}}
        self.r["flagged_war_risk"] = ["Cape of Good Hope"]  # the user says it is open
        d = self.decide(route_risks=rate_all(self.r, "Low"))
        self.assertEqual(d["route_risks"]["option_1"]["risk"], "High")
        d = self.decide(route_risks=rate_all(self.r, "Critical"))
        self.assertEqual(d["route_risks"]["option_1"]["risk"], "Critical")  # never lowered

    def test_a_strait_the_model_sees_as_closed_cannot_be_recommended(self):
        self.r["risk_evidence"] = {"Sunda Strait": {"state": "Closed"}}
        via = {rid: x["chokepoints"] for rid, x in decision.routes_of(self.r).items() if rid != "baseline"}
        through = next(rid for rid, c in via.items() if "Sunda Strait" in c)
        around = next(rid for rid, c in via.items() if "Sunda Strait" not in c)
        self.assertIn("Closed", self.decide(recommended_route_id=through)["error"])
        self.assertIn("error", self.decide(recommended_route_id=around, alternative_route_id=through))
        self.assertNotIn("error", self.decide(recommended_route_id=around))
        self.r["flagged_war_risk"] = ["Sunda Strait"]  # the user says it is risky but open
        self.assertNotIn("error", self.decide(recommended_route_id=through))

    def test_cost_verdict_says_which_route_is_cheaper(self):
        for x in self.r["alternatives"]:
            word = "cheaper" if x["extra_vs_baseline"]["cost_usd"] < 0 else "more expensive"
            self.assertIn(word, x["cost_verdict"])
        self.assertIn("cheaper", self.decide()["recommended"]["cost_verdict"])

    def test_no_acceptable_route(self):
        d = self.decide(recommended_route_id="none")
        self.assertIsNone(ui.decided_index(d["_geometry"], "recommended"))

    def test_pending_per_lane(self):
        other = comparison("C2", destination="Hamburg")
        trace = [*self.trace, event(other)]
        self.assertEqual(decision.pending(trace), ["C1", "C2"])
        trace.append(event(self.decide(), "decide_route"))
        self.assertEqual(decision.pending(trace), ["C2"])


class Interface(unittest.TestCase):
    def test_ui_shows_the_decision_not_the_cheapest(self):
        r = comparison(blocked_chokepoints=["Suez Canal"])
        ids = list(decision.routes_of(r))
        costs = {rid: x["cost_usd"]["total"] for rid, x in decision.routes_of(r).items() if rid != "baseline"}
        dearest = max(costs, key=costs.get)
        trace = [NEWS, event(r)]
        self.assertIsNone(ui.decided_index(latest_geometry(trace), "recommended"))  # undecided: UI picks nothing
        trace.append(event(decision.decide_route(trace, "C1", rate_all(r, "High"), dearest, "Safest."), "decide_route"))
        geo = latest_geometry(trace)
        i = ui.decided_index(geo, "recommended")
        self.assertEqual(i, ids.index(dearest))
        self.assertEqual(ui.route_risk(geo["features"][i]["properties"], geo)[0], "High risk")


    def test_route_table_and_export_carry_the_verdict(self):
        r = comparison(blocked_chokepoints=["Suez Canal"])
        trace = [NEWS, event(r)]
        self.assertIn("not rated", "\n".join(tool_tables_markdown(trace)))
        trace.append(event(decision.decide_route(trace, "C1", rate_all(r, "Medium"), "option_1", "ok", "option_2"),
                           "decide_route"))
        table = "\n".join(tool_tables_markdown(trace))
        self.assertRegex(table, r"Baseline: [^|]*\| Critical \|")  # passes the closed canal
        self.assertRegex(table, r"Option 1: [^|]*\(recommended\) \| Medium \|")
        self.assertRegex(table, r"Option 2: [^|]*\(alternative\) \| Medium \|")


class Evaluation(unittest.TestCase):
    """The requirements suite checks that the answer repeats the submitted decision."""

    def test_decision_checks(self):
        r = comparison(blocked_chokepoints=["Suez Canal"])
        trace = [NEWS, event(r)]
        self.assertEqual(decision_checks(trace, "Cape, Medium"), {"route decision submitted": False})
        trace.append(event(decision.decide_route(trace, "C1", rate_all(r), "option_1", "costs 987654321"),
                           "decide_route"))
        via = trace[-1]["result"]["recommended"]["via"][-1]
        self.assertTrue(all(decision_checks(trace, f"Go via {via}: Medium risk").values()))
        self.assertFalse(decision_checks(trace, f"Go via {via}: Low risk")["answer matches the decision"])

    def test_an_alternative_that_was_not_submitted_fails_the_suite(self):
        r = comparison(blocked_chokepoints=["Suez Canal"])
        label = "alternative matches the decision"
        for submitted, text, ok in (("None", "**Alternative:** Malacca, High", False),
                                    ("none", "**Alternative:** none", True), ("none", "", True),
                                    ("option_2", "Alternative – Malacca, High", True), ("option_2", "", False)):
            with self.subTest(submitted=submitted, text=text):
                trace = [NEWS, event(r)]
                trace.append(event(decision.decide_route(trace, "C1", rate_all(r), "option_1", "ok", submitted),
                                   "decide_route"))
                answer = f"1. **Recommended route** - Cape, Medium. {text}\n2. **Situation** - alternative: x"
                self.assertEqual(decision_checks(trace, answer)[label], ok)

    def test_a_route_out_of_a_closed_gulf_fails_the_suite(self):
        r = comparison(origin="Ras Tanura", destination="Ningbo", vessel_type="vlcc",
                       blocked_chokepoints=["Strait of Hormuz"])
        self.assertTrue(no_route_offered([event(r)]))
        self.assertFalse(no_route_offered([event(comparison(blocked_chokepoints=["Suez Canal"]))]))
        self.assertFalse(no_route_offered([]))

    def test_the_agents_own_words_do_not_back_figures(self):
        self.assertEqual(numeric_values({"rationale": "costs 987654", "risks": {"reason": "555"}, "nm": 12}), [12.0])


class Loop(unittest.TestCase):
    """run_agent with scripted model replies: (text, [(tool, args), ...])."""

    def play(self, script):
        offered = []

        def reply(client, kwargs, emit):
            offered.append([t["function"]["name"] for t in kwargs.get("tools", [])])
            text, calls = script[min(len(offered), len(script)) - 1]
            return text, [{"id": f"{len(offered)}-{i}", "name": n, "arguments": json.dumps(a)}
                          for i, (n, a) in enumerate(calls)], None

        with mock.patch.object(core, "_stream_completion", reply), \
                mock.patch.object(decision, "risk_evidence", return_value={}), \
                mock.patch.dict(core.FUNCTIONS, get_news=lambda query, days=7: {"maritime": [], "general": []}):
            return core.run_agent([{"role": "user", "content": "q"}], client=object()), offered

    news = ("", [("get_news", {"query": "red sea"})])
    compare = ("", [("compare_routes", {"origin": "Shanghai", "destination": "Rotterdam"})])
    decide = ("", [("decide_route", {"comparison_id": "C1", "route_risks": rate_all(comparison()),
                                     "recommended_route_id": "baseline", "rationale": "ok"})])

    def test_normal_turn(self):
        out, _ = self.play([self.news, self.compare, self.decide, ("Report", [])])
        self.assertEqual(out["answer"], "Report")
        self.assertEqual(latest_geometry(out["trace"])["decision"]["recommended"], "baseline")
        self.assertEqual(out["usage"]["llm_calls"], 4)

    def test_answer_without_decision_is_held_back(self):
        out, _ = self.play([self.news, self.compare, ("Draft", []), self.decide, ("Report", [])])
        self.assertEqual(out["answer"], "Report")
        self.assertIn("decision", latest_geometry(out["trace"]))

    def test_decision_step_is_reserved(self):
        out, offered = self.play([self.news, self.news, self.news, self.compare, self.decide, ("Report", [])])
        self.assertEqual(offered[4:], [["decide_route"], []])
        self.assertEqual(out["answer"], "Report")
        self.assertIn("decision", latest_geometry(out["trace"]))

    def test_model_that_never_decides_still_answers(self):
        out, offered = self.play([self.news, self.compare, ("Draft", [])])
        self.assertEqual(out["answer"], "Draft")
        self.assertNotIn("decision", latest_geometry(out["trace"]))

    def test_question_without_routes_needs_no_decision(self):
        out, offered = self.play([self.news, ("Quiet.", [])])
        self.assertEqual((out["answer"], len(offered)), ("Quiet.", 2))


if __name__ == "__main__":
    unittest.main()
