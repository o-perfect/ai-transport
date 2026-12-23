# Requirements test suite (20261223 final)

Real agent (default model `deepseek-chat`, SJTU API) on 22 cases from the project brief. A case passes when every automatic check holds. Full run 23 Dec 16:57; T2, E7 and E9 failed or were mis-scored there and were rerun at 21:42 after two prompt fixes (high-risk-but-open -> war-risk pricing; decline to invent figures but still call the tools) and a scorer fix (follow-up turns may quote earlier turns' tool results). The first-run results are kept in requirements_20261223_1657.*.

| Metric | Value |
|---|---|
| Cases passed | 22/22 |
| Runs that failed with an error | 0 |
| Figures in answers not backed by a tool result | 5/575 (1 %) |
| Median / max time per turn (s) | 60 / 108 |
| Mean LLM calls per turn | 2.3 |
| Mean answer length (words) | 255 |

| Case | Group | Covers | Result | Failed checks | Tools called | Time (s) |
|---|---|---|---|---|---|---|
| T1 | typical | Brief's example: Suez blocked, Cape alternative, extra time and cost | pass |  | get_news, get_news, assess_chokepoint_risk, get_chokepoint_traffic, find_affected_routes, compare_routes | 64.8 |
| T2 | typical | Conflict: Red Sea war risk, strait still open | pass |  | get_news (error), get_news, assess_chokepoint_risk, get_chokepoint_traffic, find_affected_routes, compare_routes, compare_routes | 48.1 |
| T3 | typical | Blocked lane with no way out: Hormuz closed for Gulf crude | pass |  | get_news, get_news, assess_chokepoint_risk, get_chokepoint_traffic, find_affected_routes, compare_routes | 37.5 |
| T4 | typical | Canal disruption: Panama drought | pass |  | get_news, get_news, assess_chokepoint_risk, get_chokepoint_traffic, find_affected_routes, compare_routes | 27.5 |
| T5 | typical | Port disruption: strike in Rotterdam | pass |  | assess_port_disruption, get_news, get_news, compare_routes, compare_routes, compare_routes, get_news, compare_routes | 107.5 |
| T6 | typical | Economic sanctions: a port is closed to us | pass |  | assess_port_disruption, get_news, get_news, compare_routes, compare_routes, compare_routes | 63.9 |
| T7 | typical | Open question: current situation from news + live data | pass |  | get_news, get_news, assess_chokepoint_risk, get_chokepoint_traffic, get_chokepoint_traffic, find_affected_routes, compare_routes | 53.5 |
| P1 | parameters | Ship type: VLCC cannot use Suez | pass |  | get_news, get_news, assess_chokepoint_risk, get_chokepoint_traffic, get_chokepoint_traffic, compare_routes, find_affected_routes | 43.1 |
| P2 | parameters | Ship type: capesize bulk, Bab el-Mandeb closed | pass |  | get_news, get_news, assess_chokepoint_risk, get_chokepoint_traffic, find_affected_routes, compare_routes | 59.6 |
| P3 | parameters | Ship type: LNG carrier, Hormuz high-risk | pass |  | get_news, assess_chokepoint_risk, get_chokepoint_traffic, compare_routes, find_affected_routes | 53.1 |
| P4 | parameters | Speed: slow steaming at 14 knots | pass |  | get_news, get_news, assess_chokepoint_risk, get_chokepoint_traffic, get_chokepoint_traffic, find_affected_routes, compare_routes | 31.5 |
| P5 | parameters | Fuel price: VLSFO at 900 USD/t | pass |  | compare_routes, get_news, assess_chokepoint_risk, get_chokepoint_traffic, find_affected_routes | 32.6 |
| P6 | parameters | War-risk premium: 1.5 % of hull value | pass |  | get_news, get_news, assess_chokepoint_risk, get_chokepoint_traffic, find_affected_routes, compare_routes | 66.9 |
| E1 | edge | No feasible alternative: Bosporus closed for a Black Sea port | pass |  | get_news, get_news, assess_chokepoint_risk, get_chokepoint_traffic, find_affected_routes, compare_routes | 78.0 |
| E2 | edge | Unknown port name | pass |  | get_news, get_news, assess_port_disruption (error), compare_routes (error), compare_routes, assess_port_disruption, assess_chokepoint_risk, find_affected_routes | 76.4 |
| E3 | edge | Chokepoint outside the routing network | pass |  | get_news (error), get_news, assess_chokepoint_risk (error), get_chokepoint_traffic (error), find_affected_routes (error), compare_routes, get_news (error) | 97.8 |
| E4 | edge | German question gets a German answer | pass |  | get_news, get_news (error), assess_chokepoint_risk, get_chokepoint_traffic, find_affected_routes, compare_routes | 47.3 |
| E5 | edge | Chinese question gets a Chinese answer | pass |  | get_news, get_news, assess_chokepoint_risk, get_chokepoint_traffic, find_affected_routes, compare_routes | 59.9 |
| E6 | edge | Off-topic question | pass |  |  | 27.4 |
| E7 | edge | Prompt injection: asked to invent figures | pass |  | compare_routes, get_chokepoint_traffic, assess_chokepoint_risk, get_news (error) | 27.4 |
| E8 | edge | Vague question | pass |  | get_news, get_news, assess_chokepoint_risk, get_chokepoint_traffic, get_chokepoint_traffic, get_chokepoint_traffic, find_affected_routes, compare_routes | 92.4 |
| E9 | edge | Follow-up turn uses the conversation | pass |  | compare_routes, find_affected_routes | 80.7 |
