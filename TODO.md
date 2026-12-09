# TODO

Known bugs, hardcoded assumptions, and data that should be fetched or checked
instead of typed in. Found in a review of the codebase in November 2026 and
re-checked against `main` on 2026-12-09 (after the UI redesign, tests and port
disruption tool).

Note: the app no longer uses `core/routing.py` or `core/chokepoints.py`. The agent
routes on `agent/network.py`, and the map only draws the agent's results. Items
about those two files matter only if they get reused (see 3.1 / 3.2).

Done:

- **Taiwan Strait closure cut off 8+ coastal ports**, and closing a custom
  chokepoint leaked. Fixed in `core/` with gate lines (`fix/taiwan-strait-gate`).
- **Routes around South America were not named** (was 1.6). The agent now labels
  them "Cape Horn" in `other_passages` (not blockable).
- **Two separate cost models** (was the first point of 2.2). The agent now uses
  `core/costs.py` with `data/ships.json`, and the inputs carry sources and an
  `as_of` date in `data/cost_assumptions.json`.
- *(Fixed by the move to `searoute`.)* The old hand-drawn agent graph sent
  New York → Los Angeles via Asia when Panama was closed.

Still open in a separate branch: **runtime switch flips are written into the
tracked `data/chokepoints.json`** (`fix/chokepoint-runtime-state`).

## 1. Bugs

### 1.1 Malacca allows a fully laden VLCC
`data/chokepoints.json:61` sets Malacca's `max_draft_m` to **25.0**. The
commonly cited "Malaccamax" draft is about 20.5–21 m. The VLCC in
`data/ships.json` has a 22.5 m draft, so `core/` routes it through Malacca. In
reality, deep-laden VLCCs usually go via Lombok/Makassar, and neither is in
either chokepoint set. Check the real limit (Singapore Strait under-keel
clearance rules), set it, and consider adding Lombok.

### 1.2 The agent's "Risk assessment" rating comes from no tool
`agent/core.py` (report format) asks the LLM for a Low/Medium/High/Critical rating, but no
tool returns a risk score. The `risk_score` values in `data/chokepoints.json` aren't
exposed to the agent. This goes against the system prompt's rule that numbers
must come from tools. Either add a tool that computes a rating from evidence
(see 2.1), or label the rating as the model's qualitative judgement. PR #2
(strait openness HMM, `assess_chokepoint_risk`) adds such a tool.

### 1.3 The "2023 pre-crisis" baseline can include the crisis
`agent/tools.py` (`chokepoint_traffic`) compares against the same window in 2023. Houthi attacks on
shipping began around 19 Nov 2023, and Red Sea traffic fell sharply from
December. A window that reaches into late Nov/Dec therefore compares against
crisis-hit data while calling it "pre-crisis". Use a fixed pre-crisis period
(e.g. the same window in 2022, or "up to 2023-11-15"), and make the cutoff a
named constant.

### 1.4 No per-vessel speed limit, so fuel figures can blow up
`compare_routes` / `find_affected_routes` now reject speeds outside 3-30 kn, but
the limit is the same for every ship. Fuel scales with (speed/ref)³, so a
Capesize at 25 kn still gives roughly 320 t/day. Give each vessel a maximum speed
in `data/ships.json` and either clamp to it or return an error.

### 1.5 `core/`: closing the Cape of Good Hope does nothing
In `core/routing.py`, the `south_africa` passage can be bypassed at 40°S, so
Shanghai → Rotterdam with Suez *and* Cape closed still goes around Africa
(13,517 nm). `agent/network.py:143` (`_network`) already works around this, but
`core/` uses `searoute`'s stock network. Move `core/` onto the same fixed
network (see 3.1). Only matters if `core/routing.py` is used again.

## 2. Values that should be fetched, derived, or at least dated

Cost inputs now have sources and an `as_of` date in
`data/cost_assumptions.json`. Chokepoint data and per-ship figures still don't.

### 2.1 Chokepoint status and risk (`data/chokepoints.json`)
| Field | Now | Better |
|---|---|---|
| `status` | Set by hand; only open/closed | Derive from PortWatch transits vs. baseline (the agent already fetches this) plus PortWatch disruption events; allow "reduced" / "convoy" states |
| `risk_score` | 0.05–0.7, guessed | Compute from transit drop, ACLED conflict events within X km, Lloyd's Joint War Committee listed areas, and active UKMTO / MARAD advisories |
| `war_risk_premium_pct` | Dated (Nov 2026) in `cost_assumptions.json`: Bab 1.0, Hormuz 3.0, Bosporus 0.1, default 0.7 | Rates change weekly; let the JWC listing decide whether a premium applies at all |
| `base_toll_usd` | Suez 700k, Panama 600k × `toll_factor`, rough estimates | Implement the Suez (SCNT) and Panama (PC/UMS / TEU) tariff formulas from ship GT / TEU |
| `max_draft_m` etc. | Single values | Suez draft depends on beam (a table); Panama draft is cut in droughts (~13.4 m in 2023), so read Panama Canal Authority advisories |
| `lat` / `lon` / `radius_km` | Hand-placed | Take positions from PortWatch's chokepoint layer; Malacca differs between `core/` (2.5, 101.2) and the agent (3.2, 100.6) |

### 2.2 Ships (`data/ships.json`)
- `daily_cost_usd`: charter rates are very volatile. Containers are based on
  HARPEX (Sep 2026); bulk and tankers are rough values. Use an index (Baltic
  Exchange for bulk / tankers).
- `hull_value_usd`: guesses; e.g. the LNG carrier's 200M is below current
  newbuild prices. Valuation sources (VesselsValue, Clarksons) are paid, so label
  these as assumptions.
- Fuel model: the cube law also scales auxiliary engine burn, and ignores
  laden vs. ballast and weather. Fuel type isn't modelled: the LNG carrier is
  costed on bunker fuel.

### 2.3 Market and emissions inputs
- Bunker price: one global, dated VLSFO price ($750/t, Nov 2026). Ideally per
  bunkering port.
- `co2_t_per_t_fuel = 3.151` is IMO's factor for LFO. HFO is 3.114, MGO 3.206,
  LNG 2.750. Make it depend on fuel type.
- Not modelled: port time and the cost of cargo sitting in transit. (Canal waiting
  days are now charged as charter time.)

### 2.4 External-source constants
- PortWatch layer IDs `chokepoint1..28` and the ArcGIS org URL
  (top of `agent/tools.py`): read them from PortWatch's chokepoint metadata
  layer at startup.
- `MODELS` (`agent/core.py`): could be read from the endpoint's `/models`
  list.

## 3. Consistency and modelling

### 3.1 Two routing setups on the same network
`core/routing.py` and `agent/network.py` both wrap `searoute`, each with its own
fixes. `agent/` copies passage tags to both edge directions and fixes the
Cape. `core/` now also copies tags to both directions, but only for custom
chokepoints (once `fix/taiwan-strait-gate` is merged). Build the fixed network
in one place and use it from both.

### 3.2 Different chokepoint sets
`core/` has 10 (including Bosporus and a custom Taiwan Strait), the agent has 12
(including Bering and the gated Korea and Tsugaru straits, with no Taiwan), and
PortWatch has 28. The agent can't block Taiwan, Dover, Lombok, etc. The agent's
gates (`GATES` in `agent/network.py`) and `core/`'s gate for Taiwan should end up
in the same registry. Its names also differ from `core/`'s ("Bab el-Mandeb
Strait" vs "Bab-el-Mandeb (Red Sea / Yemen)"). Key a single registry by PortWatch
ID, with an optional `searoute` passage and an optional gate.

### 3.2a Kanmon Strait has no size limit
With the Korea Strait closed, ships between the East China Sea and the Sea of Japan
can still go through the Kanmon Strait and Japan's Seto Inland Sea. For example,
Shanghai - Busan becomes 840 nm instead of 458, for any ship. Kanmon is narrow and
shallow, so a large container ship or tanker would really have to go round via
Tsugaru (or the Pacific). Tag Kanmon as a passage with a draft / size limit in
`data/chokepoints.json`, so `costs.too_big_for` keeps large ships out.

### 3.3 Ports
- The ports are `searoute`'s bundled list, with no depth or size limits, so a VLCC
  can be routed into a shallow port. The NGA World Port Index (free) has channel
  and berth depths.
- `core/ports.py` says ~3,700 ports and the README says ~3,900; the actual count is 3,917.
- `find_affected_routes` gives every hub pair equal weight. "Which trade lanes
  are hit" should be weighted by trade volume (PortWatch daily port data, UN
  Comtrade).
- `agent/network.py` aliases and substring matching can quietly replace the place
  the user asked about. For example, "red sea" resolves to Bab el-Mandeb Strait.
  Report the substitution back in the tool result.

### 3.4 Smaller items
- Northwest Passage is always blocked (`core/routing.py`,
  `agent/network.py`). That's reasonable, but the season isn't considered.
  The Northern Sea Route isn't considered at all.
- Custom chokepoints without a `gate` still block every edge within their
  radius, which cuts off ports inside the circle (`registry.add()` creates these).
  Consider requiring a gate, or warning when a circle contains ports.
- Tests: `tests/` covers the tools, cost model, both UI pages and custom
  chokepoints (`python -m unittest discover -s tests -t .`). Worth adding: route
  distances vs. published port-to-port tables, chokepoint positions vs. PortWatch,
  every vessel × canal limit.
