"""Korea and Tsugaru straits: searoute has no passage for them, so agent/network.py blocks
them with gate lines (GATES). Run: python -m unittest discover -s tests -t .
"""
import unittest

from agent import network as net
from agent import tools

KOREA, TSUGARU = "Korea Strait", "Tsugaru Strait"


def route(a, b, blocked=()):
    return net.route(net.resolve_port(a), net.resolve_port(b), blocked)


class GatedStraits(unittest.TestCase):
    def test_registered_like_other_chokepoints(self):
        for name in (KOREA, TSUGARU):
            self.assertIn(name, net.CHOKEPOINTS)
            self.assertIn(name, tools.PORTWATCH_CHOKEPOINTS)  # same name as PortWatch uses
        self.assertEqual(net.resolve("tsushima"), KOREA)
        self.assertEqual(net.resolve("tsugaru"), TSUGARU)

    def test_gates_tag_only_a_few_edges(self):
        tagged = {}
        for u, v, d in net._network().edges(data=True):
            if d.get("passage") in net.GATES:
                tagged.setdefault(d["passage"], set()).add(frozenset((u, v)))
        self.assertEqual(set(tagged), set(net.GATES))
        self.assertLessEqual(len(tagged["korea"]), 6)
        self.assertLessEqual(len(tagged["tsugaru"]), 2)

    def test_shanghai_los_angeles_uses_both_in_order(self):
        r = route("Shanghai", "Los Angeles")
        self.assertEqual(r["chokepoints"], [KOREA, TSUGARU])

    def test_closing_either_reroutes_south_of_japan(self):
        base = route("Shanghai", "Los Angeles")["distance_nm"]
        for closed in ((KOREA,), (TSUGARU,), (KOREA, TSUGARU)):
            r = route("Shanghai", "Los Angeles", closed)
            self.assertIsNotNone(r)
            self.assertFalse(set(closed) & set(r["chokepoints"]))
            self.assertGreater(r["distance_nm"], base)

    def test_ports_along_the_straits_stay_reachable(self):
        for a, b, closed in [("Busan", "Shanghai", KOREA), ("Masan", "Busan", KOREA),
                             ("Shimonoseki", "Shanghai", KOREA), ("Gwangyang", "Busan", KOREA),
                             ("Hakodate", "Vladivostok", TSUGARU), ("Otaru", "Tokyo", TSUGARU)]:
            with self.subTest(a=a, b=b):
                r = route(a, b, (closed,))
                self.assertIsNotNone(r)
                self.assertNotIn(closed, r["chokepoints"])

    def test_busan_is_on_the_sea_of_japan_side(self):
        # Busan - Tokyo never crosses the gate, so closing the strait changes nothing
        self.assertNotIn(KOREA, route("Busan", "Tokyo")["chokepoints"])
        self.assertIn(KOREA, route("Busan", "Shanghai")["chokepoints"])

    def test_compare_routes_accepts_them(self):
        r = tools.compare_routes("Shanghai", "Los Angeles", blocked_chokepoints=["Tsugaru Strait"])
        self.assertEqual(r["blocked"], [TSUGARU])
        self.assertEqual(r["unrecognised_blocked"], [])
        self.assertTrue(all(TSUGARU not in a["chokepoints"] for a in r["alternatives"]))


if __name__ == "__main__":
    unittest.main()
