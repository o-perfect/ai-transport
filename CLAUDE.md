# shipping-route-planner

## What this is

A course project (TE8315, Topic 5) building an intelligent agent for **risk assessment and
safeguard decision-making on international transport corridors facing geopolitical shocks**
(canal/strait closures, conflicts, sanctions, port disruptions).

Concretely, this means: when a chokepoint like Suez, Bab-el-Mandeb, or Hormuz closes or gets
risky, figure out which trade lanes are hit, what the rerouting costs in distance/time/money,
and recommend mitigations.

## The app

One Streamlit page (`app.py`), natural-language input only:

- **Chat** (right, `app_chat.py`; also `chat_cli.py`): an LLM tool-calling agent (SJTU
  OpenAI-compatible endpoint) that calls tools for live PortWatch traffic, news, route + cost
  comparison, affected trade lanes and port disruptions. Every quantitative claim must trace back
  to a tool call, not model invention.
- **Map** (left, `ui/map.py`) and route cards below it (`ui/components.py`): draw the routes and
  chokepoint scenario from the agent's latest `compare_routes` call and its `decide_route` verdict. Chat and map meet in
  `st.session_state` (keys in `shared_state.py`). There is no manual route planner any more.

## Key modules

| File | Role |
|---|---|
| `agent/core.py` | Agent loop (`run_agent`), system prompt, final-report format, tool dispatch |
| `agent/tools.py` | Tool implementations + OpenAI function schemas |
| `agent/decision.py` | `decide_route`: the agent rates every compared route from the risk model + news and picks the recommended/alternative route. The only source of "recommended"; the UI must never pick a route itself |
| `agent/network.py` | Agent routing on the `searoute` network, port table, PortWatch → passage map |
| `core/costs.py` | The one voyage cost model (fuel, charter time, tolls, war risk, EU ETS) |
| `core/fuel_price.py` | Daily VLSFO price (USDA open data, cached a day); falls back to the fixed price in `data/cost_assumptions.json`. Off in tests and evals (`LIVE_FUEL_PRICE=off`) |
| `core/ships.py`, `core/ports.py` | Ship types (`data/ships.json`); ~3,900 world ports from `searoute` |
| `core/chokepoints.py`, `core/routing.py` | The earlier route planner's registry and routing; not used by the app now, kept with tests (custom chokepoints with a `gate` line) |
| `data/` | `ships.json`, `chokepoints.json` (size limits, state), `cost_assumptions.json` (with sources and dates) |
| `ui/` | `styles.css`, `components.py`, `map.py`, `speech.py` (local Whisper voice input) |
| `strait_risk/` | Strait openness model: PortWatch transits → features → HMM states and a risk index; behind the agent's `assess_chokepoint_risk` tool (`python -m strait_risk`). Normal traffic is learned from each strait's calm weeks (`baseline.py`, saved in `.cache/strait_risk/calm_weeks.csv`) |
| `tests/`, `eval/` | Unit + headless UI tests; agent-vs-plain-LLM baseline experiment |

## Running it

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
echo "SJTU_API_KEY=sk-..." > .env       # never commit this

streamlit run app.py                    # map + agent chat
streamlit run app_chat.py               # chat only
python chat_cli.py                      # terminal chat
python chat_cli.py --no-tools -m qwen   # baseline comparison: plain LLM, no tools
python -m unittest discover -s tests -t .   # tests, no LLM (pytest isn't installed)
```

## Things to know before touching code

- Agent endpoint is `https://models.sjtu.edu.cn/api/v1`, rate-limited to 10 req/min; one agent
  turn uses about 3-5 requests. Keep that in mind when testing changes to `agent/core.py`.
- `MAX_STEPS = 6` caps the agent's tool-calling loop (`agent/core.py`); the second-last step is reserved for
  `decide_route` if a comparison has no decision yet, the last for the answer.
- `run_turn(on_decision=...)` redraws the map as soon as `decide_route` succeeds, before the report is
  written (`app.py`, `app_chat.py`).
- PortWatch responses are cached 6 h and news 30 min in `.cache/`.
- The agent's system prompt forbids inventing traffic/distance/cost/CO2 numbers; they must come
  from a tool result. Preserve this constraint in any prompt edits.
- Known bugs and hardcoded values are listed in `TODO.md`.
