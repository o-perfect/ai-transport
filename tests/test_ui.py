"""Streamlit pages rendered headless (AppTest) with real tool results in many shapes,
plus the voice input's audio handling. No browser, no LLM.

Run:  python -m unittest discover -s tests -t .
"""
import io
import pathlib
import unittest
import warnings
from unittest import mock
import wave
from unittest import mock

import numpy as np
from streamlit.testing.v1 import AppTest

from agent import decision, tools
from ui import components as ui
from ui import speech

REPO = pathlib.Path(__file__).resolve().parent.parent
warnings.filterwarnings("ignore")


def setUpModule():  # the pages start tools.warm_up in a thread; not wanted in tests
    patcher = mock.patch.object(tools, "warm_up", lambda: None)
    patcher.start()
    unittest.addModuleCleanup(patcher.stop)


def run(page, state=None):
    at = AppTest.from_file(str(REPO / page), default_timeout=90)
    for k, v in (state or {}).items():
        at.session_state[k] = v
    return at.run()


def setUpModule():  # no background model loading (it may download data) while testing pages
    patcher = mock.patch.object(tools, "warm_up")
    patcher.start()
    unittest.addModuleCleanup(patcher.stop)


class Pages(unittest.TestCase):
    def assertNoException(self, at):
        self.assertEqual([e.value for e in at.exception], [])

    def test_empty_pages(self):
        for page in ("app.py", "app_chat.py"):
            with self.subTest(page=page):
                at = run(page)
                self.assertNoException(at)
                self.assertGreaterEqual(len(at.button), 4)  # example prompts

    def test_route_shapes(self):
        cases = {
            "suez blocked": dict(origin="Shanghai", destination="Rotterdam", blocked_chokepoints=["Suez Canal"]),
            "nothing blocked": dict(origin="Shanghai", destination="Rotterdam"),
            "no feasible route": dict(origin="Ras Tanura", destination="Rotterdam",
                                      blocked_chokepoints=["Strait of Hormuz"], vessel_type="vlcc"),
            "single route": dict(origin="Rotterdam", destination="Hamburg"),
            "cape horn": dict(origin="Shanghai", destination="Rotterdam",
                              blocked_chokepoints=["Suez Canal", "Cape of Good Hope"]),
        }
        for label, args in cases.items():
            with self.subTest(case=label):
                geo = tools.compare_routes(**args)["_geometry"]
                self.assertNoException(run("app.py", {"agent_routes": geo}))  # no decision yet
                ids = [f["properties"]["route_id"] for f in geo["features"]]
                risks = {i: {"risk": "High", "reason": "attacks <reported>"} for i in ids}
                for rec, alt in ((ids[-1], ids[0] if len(ids) > 1 else None), (None, None)):
                    decided = {**geo, "decision": {"recommended": rec, "alternative": alt, "risks": risks,
                                                   "rationale": "Safer & cheaper"}}
                    self.assertNoException(run("app.py", {"agent_routes": decided}))

    def test_clear_map(self):
        geo = tools.compare_routes("Shanghai", "Rotterdam", blocked_chokepoints=["Suez Canal"])["_geometry"]
        at = run("app.py", {"agent_routes": geo})
        [b for b in at.button if b.label == "Clear map"][0].click().run()
        self.assertNotIn("agent_routes", at.session_state)
        self.assertNoException(at)

    def test_history_with_every_tool_type(self):
        r = tools.compare_routes("Shanghai", "Rotterdam", blocked_chokepoints=["Suez Canal"])
        trace = [
            {"type": "thought", "step": 0, "text": "Checking."},
            {"type": "tool", "step": 0, "name": "get_chokepoint_traffic", "args": {}, "seconds": 0.1,
             "result": {"error": "PortWatch unavailable"}},
            {"type": "tool", "step": 1, "name": "compare_routes", "args": {}, "seconds": 0.1, "result": r},
            {"type": "tool", "step": 1, "name": "compare_routes", "args": {}, "seconds": 0.1,
             "result": tools.compare_routes("Constanta", "Piraeus", ["Bosporus"])},
            {"type": "tool", "step": 1, "name": "find_affected_routes", "args": {}, "seconds": 0.1,
             "result": tools.find_affected_routes("Suez Canal")},
            {"type": "tool", "step": 1, "name": "assess_port_disruption", "args": {}, "seconds": 0.1,
             "result": {"portwatch_port": "Rotterdam, The Netherlands", "status": "normal",
                        "_series": {"date": ["2026-11-01", "2026-11-02"], "portcalls": [80, 82],
                                    "year_ago_portcalls": [84, 85]},
                        "alternative_ports": [{"port": "Antwerpen, Belgium (BEANR)",
                                               "distance_from_disrupted_port_km": 72, "vessel_count_per_year": 22760,
                                               "voyage_from_trade_partner": {"extra_vs_disrupted_port":
                                                                             {"distance_nm": 4, "cost_usd": 2139}}}]}},
            {"type": "tool", "step": 1, "name": "assess_chokepoint_risk", "args": {}, "seconds": 0.1,
             "result": {"assessments": [{"chokepoint": "Bab el-Mandeb Strait", "state": "Reduced",
                                         "risk_index": 48, "weeks_in_state": 12},
                                        {"error": "Unknown chokepoint 'Atlantis'"}],
                        "_series": {"Bab el-Mandeb Strait": {"week": ["2026-11-01", "2026-11-08"],
                                                             "total_per_day": [30.1, 28.4],
                                                             "expected_per_day": [70.0, 71.2]}}}},
            {"type": "answer", "step": 2, "seconds": 1.0},
        ]
        msgs = [{"role": "user", "content": "Suez closed?", "voice": {"language": "en", "seconds": 4.0}},
                {"role": "assistant", "content": "| a | b |\n|---|---|\n| 1 | 2 |", "trace": trace,
                 "usage": {"prompt_tokens": 1000, "completion_tokens": 200, "llm_calls": 3},
                 "model": "qwen", "tools": True}]
        for page in ("app.py", "app_chat.py"):
            with self.subTest(page=page):
                at = run(page, {"messages": msgs, "agent_routes": r["_geometry"]})
                self.assertNoException(at)
                captions = " ".join(c.value for c in at.caption)
                self.assertIn("transcribed locally", captions)
                self.assertIn("3 LLM calls, 1,200 tokens", captions)
                self.assertIn("normal for that time of year", captions)
                self.assertNotIn("·", " ".join(m.value for m in at.markdown))
                self.assertTrue(any("No alternative route" in w.value for w in at.warning))

    def test_decision_is_shown_before_the_report(self):
        r = {**tools.compare_routes("Shanghai", "Rotterdam", blocked_chokepoints=["Suez Canal"]),
             "comparison_id": "C1"}
        trace = [{"type": "tool", "step": 0, "name": n, "args": {}, "seconds": 0.1, "result": res}
                 for n, res in (("get_news", {"query": "q", "days": 7}), ("compare_routes", r))]
        d = decision.decide_route(trace, "C1", [{"route_id": i, "risk": "Low", "reason": "calm"}
                                                for i in decision.routes_of(r)], "option_1", "Best balance.")
        trace.append({**trace[0], "name": "decide_route", "result": d})
        drawn = []

        def agent(history, on_event, **kw):
            for e in trace:
                on_event(e)
            drawn.append(cards.call_count)  # cards drawn while the report is still unwritten
            on_event({"type": "delta", "text": "Report"})
            return {"answer": "Report", "trace": trace, "usage": {}}

        with mock.patch("agent.core.run_agent", agent), mock.patch("app_chat.run_agent", agent), \
                mock.patch.object(ui, "route_cards", wraps=ui.route_cards) as cards:
            for old in ({}, {"agent_routes": r["_geometry"]}):  # empty map, and one with earlier routes
                with self.subTest(had_routes=bool(old)):
                    cards.reset_mock()
                    drawn.clear()
                    at = run("app.py", old)
                    before = cards.call_count
                    at.chat_input[0].set_value("Suez closed?").run()
                    self.assertNoException(at)
                    self.assertEqual([e.value for e in at.error], [])
                    self.assertEqual(drawn[0] - before, 1 + bool(old))
                    self.assertEqual(at.session_state["agent_routes"]["decision"]["recommended"], "option_1")
                    self.assertIn("Report", [m.value for m in at.markdown])

    def test_error_and_stale_states(self):
        at = run("app.py", {"agent_error": "APITimeoutError: Request timed out."})
        self.assertTrue(any("timed out" in e.value for e in at.error))
        at = run("app.py", {"agent_busy": True})  # a reload mid-turn must unfreeze the page
        self.assertFalse(at.session_state["agent_busy"])


class Export(unittest.TestCase):
    """The exported report carries the tool figures the answer leaves to the app's tables."""

    def test_report_has_route_table_affected_links_and_risk(self):
        import app_chat
        trace = [
            {"type": "tool", "name": "compare_routes", "args": {"origin": "Singapore"},
             "result": tools.compare_routes("Singapore", "Rotterdam", ["Bab el-Mandeb"])},
            {"type": "tool", "name": "compare_routes", "args": {},
             "result": tools.compare_routes("Constanta", "Piraeus", ["Bosporus"])},
            {"type": "tool", "name": "find_affected_routes", "args": {},
             "result": tools.find_affected_routes("Bab el-Mandeb")},
            {"type": "tool", "name": "assess_chokepoint_risk", "args": {},
             "result": {"assessments": [{"chokepoint": "Bab el-Mandeb Strait", "state": "Reduced"},
                                        {"error": "Unknown chokepoint 'Atlantis'"}]}},
            {"type": "tool", "name": "get_chokepoint_traffic", "args": {}, "result": {"error": "PortWatch down"}},
        ]
        md = app_chat.report_markdown([{"role": "user", "content": "Red Sea closed?"},
                                       {"role": "assistant", "content": "Answer.", "trace": trace}])
        self.assertIn("### Route options: Singapore → Rotterdam", md)
        self.assertIn("| Option 1: Sunda Strait / Cape of Good Hope | not rated | 11,858 |", md)
        self.assertIn("Constanta → Piraeus", md)
        self.assertIn("No alternative route: No feasible route", md)
        self.assertIn("hub links affected", md)
        self.assertIn("Bab el-Mandeb Strait: **Reduced**", md)
        self.assertIn("`get_chokepoint_traffic({})`", md)  # failed tools still listed in the trace


class Components(unittest.TestCase):
    def test_route_names_use_arrows_not_dots(self):
        props = {"chokepoints": ["Malacca Strait", "Suez Canal"], "other_passages": []}
        self.assertEqual(ui.route_name(props), "via Malacca → Suez Canal")
        self.assertEqual(ui.route_name({"chokepoints": [], "other_passages": ["Cape Horn"]}), "via Cape Horn")
        self.assertNotIn("·", ui.route_name(props))


def wav(samples, rate=16000, channels=1, width=2):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        data = (np.clip(samples, -1, 1) * 32767).astype("<i2") if width == 2 else \
            (np.clip(samples, -1, 1) * 127 + 128).astype("u1")
        w.writeframes(data.tobytes())
    return buf.getvalue()


class SpeechAudio(unittest.TestCase):
    def test_wav_decoding(self):
        a = speech._samples(wav(np.zeros(48000 * 2 * 2), rate=48000, channels=2))
        self.assertEqual(len(a), 16000 * 2)  # resampled to 16 kHz mono
        with self.assertRaises(ValueError):
            speech._samples(wav(np.zeros(16000), width=1))

    @unittest.skipUnless(speech.AVAILABLE, "faster-whisper not installed")
    def test_silence_and_noise_give_no_text(self):
        noise = (np.random.default_rng(0).standard_normal(16000 * 3) * 0.05).astype(np.float32)
        for name, samples in (("silence", np.zeros(16000 * 3, dtype=np.float32)), ("noise", noise)):
            with self.subTest(audio=name):
                self.assertEqual(speech.transcribe(wav(samples))["text"], "")


if __name__ == "__main__":
    unittest.main()
