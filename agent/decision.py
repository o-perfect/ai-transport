"""The agent's route decision: the one source for "recommended" everywhere.

compare_routes only lists and prices routes. The agent then weighs them against
the risk model and the news and submits its verdict with decide_route: a risk
rating per route, the recommended route and optionally an alternative. The chat
report, the map and the route cards all show that verdict; no other code picks
a route. This module checks the verdict against the comparison it refers to, so
it can't name a route that doesn't exist or passes a closed chokepoint.

`trace` below is run_agent's list of events for the current turn.
"""
import strait_risk

RATINGS = ["Low", "Medium", "High", "Critical"]
NO_ROUTE = "none"

SCHEMA = {"type": "function", "function": {
    "name": "decide_route",
    "description": "Submit your route decision for one compare_routes result. Call it after compare_routes and "
                   "before the final answer, once per trade lane. Rate the risk of every route from the evidence "
                   "(the comparison's risk_evidence, assess_chokepoint_risk, news), then choose the recommended "
                   "route and, if a sensible one exists, an alternative. The user's map and route cards show "
                   "exactly this decision.",
    "parameters": {"type": "object", "properties": {
        "comparison_id": {"type": "string", "description": "comparison_id from the compare_routes result"},
        "route_risks": {
            "type": "array",
            "description": "One entry per route in the comparison (baseline and every option)",
            "items": {"type": "object", "properties": {
                "route_id": {"type": "string", "description": "'baseline', 'option_1', ..."},
                "risk": {"type": "string", "enum": RATINGS},
                "reason": {"type": "string", "description": "Max 20 words: the model and news evidence behind the rating"},
            }, "required": ["route_id", "risk", "reason"]}},
        "recommended_route_id": {"type": "string",
                                 "description": f"The route to use, or '{NO_ROUTE}' if no route is acceptable"},
        "alternative_route_id": {"type": "string",
                                 "description": f"Fallback if the recommended route worsens, or '{NO_ROUTE}' if none is "
                                                "sensible. The answer may only name the alternative given here"},
        "rationale": {"type": "string", "description": "1-2 sentences: why this route, weighing risk against cost "
                                                       "and time, and when to switch to the alternative"},
    }, "required": ["comparison_id", "route_risks", "recommended_route_id", "alternative_route_id", "rationale"]}}}


def _results(trace, name):
    return [e["result"] for e in trace
            if e["type"] == "tool" and e["name"] == name and "error" not in e["result"]]


def comparisons(trace):
    """{comparison_id: compare_routes result} of this turn, in call order."""
    return {r["comparison_id"]: r for r in _results(trace, "compare_routes") if "comparison_id" in r}


def pending(trace):
    """comparison_ids still waiting for a decision: the latest comparison of each
    trade lane that has no decision made after it."""
    open_lanes = {}
    for e in trace:
        if e["type"] != "tool" or "error" in e["result"]:
            continue
        if e["name"] in ("compare_routes", "decide_route") and "comparison_id" in e["result"]:
            lane = (e["result"]["origin"], e["result"]["destination"])
            if e["name"] == "compare_routes":
                open_lanes[lane] = e["result"]["comparison_id"]
            else:
                open_lanes.pop(lane, None)
    return list(open_lanes.values())


def routes_of(comparison):
    """{route_id: route} for a compare_routes result, baseline first."""
    alts = comparison["alternatives"]
    return {r["route_id"]: r for r in [comparison["baseline_route"], *(alts if isinstance(alts, list) else [])]}


def risk_evidence(comparison):
    """The risk model's view of every chokepoint the compared routes pass, so each
    route is judged on data even if the agent didn't ask about that strait."""
    names = list(dict.fromkeys(c for r in routes_of(comparison).values() for c in r["chokepoints"]
                               if c in strait_risk.CHOKEPOINTS))
    if not names:
        return {}
    try:
        results = strait_risk.assess_many(names)
    except Exception as e:  # PortWatch down or rate-limited: say so, the routes are still useful
        return {"unavailable": f"Risk model has no data right now ({type(e).__name__}: {str(e)[:150]})"}
    return {n: {"error": a["error"]} if "error" in a else
            {"state": a["state"], "risk_index": a["risk_index"], "week_ending": a["week_ending"],
             "traffic_pct_of_normal": a["traffic_per_day"]["total_share_of_normal_pct"],
             "early_warning": bool((a.get("early_warning") or {}).get("warning"))}
            for n, a in results.items()}


def decide_route(trace, comparison_id, route_risks, recommended_route_id, rationale,
                 alternative_route_id=None, require_news=True):
    """Check and record the agent's decision. Returns it, or {"error"} saying what to correct."""
    known = comparisons(trace)
    if comparison_id not in known:
        return {"error": f"Unknown comparison_id '{comparison_id}'. Call compare_routes first; "
                         f"available: {list(known)}"}
    if require_news and not any(e["type"] == "tool" and e["name"] == "get_news" for e in trace):
        return {"error": "No news checked yet. Call get_news for the chokepoints on these routes, then decide."}
    comparison = known[comparison_id]
    routes = routes_of(comparison)
    closed = {*comparison["blocked"], *comparison["vessel_cannot_use"]}
    shut = {rid: [c for c in r["chokepoints"] if c in closed] for rid, r in routes.items()}

    risks = {}
    for entry in route_risks:
        if not isinstance(entry, dict) or entry.get("route_id") not in routes:
            return {"error": f"route_risks entry {entry!r} has no valid route_id. Routes: {list(routes)}"}
        rating = str(entry.get("risk", "")).capitalize()
        if rating not in RATINGS:
            return {"error": f"risk must be one of {RATINGS}, got {entry.get('risk')!r}"}
        risks[entry["route_id"]] = {"risk": rating, "reason": str(entry.get("reason", ""))}
    for rid, chokes in shut.items():
        if chokes:  # not a matter of judgement
            risks[rid] = {"risk": "Critical", "reason": f"Not usable in this scenario: {', '.join(chokes)}"}
    # A strait that ships have stopped using is never a low risk, whether or not it is flagged as closed.
    evidence = comparison.get("risk_evidence") or {}
    for rid, entry in risks.items():
        idle = [c for c in routes[rid]["chokepoints"] if (evidence.get(c) or {}).get("state") == "Closed"]
        if idle and RATINGS.index(entry["risk"]) < RATINGS.index("High"):
            risks[rid] = {"risk": "High", "reason": f"Risk model: {', '.join(idle)} Closed. {entry['reason']}"}
    missing = [rid for rid in routes if rid not in risks]
    if missing:
        return {"error": f"Rate every route; missing: {missing}"}

    recommended, alternative = (None if str(rid or NO_ROUTE).lower() == NO_ROUTE else rid
                                for rid in (recommended_route_id, alternative_route_id))
    for role, rid in (("recommended", recommended), ("alternative", alternative)):
        if rid is None:
            continue
        if rid not in routes:
            return {"error": f"Unknown {role}_route_id '{rid}'. Routes: {list(routes)}"}
        if shut[rid]:
            return {"error": f"The {role} route {rid} passes {', '.join(shut[rid])}, which this scenario treats as "
                             "closed. Choose another route, or re-run compare_routes if it is in fact open."}
        idle = [c for c in routes[rid]["chokepoints"] if (evidence.get(c) or {}).get("state") == "Closed"
                and c not in comparison.get("flagged_war_risk", ())]
        if idle:
            return {"error": f"The {role} route {rid} passes {', '.join(idle)}, which ships have stopped using (risk "
                             f"model: Closed). Submit another route, or '{NO_ROUTE}' if all pass it. Only if the user "
                             "said it is open: re-run compare_routes with it in war_risk_chokepoints."}
    if recommended is None and alternative:
        return {"error": "An alternative needs a recommended route."}
    if recommended and recommended == alternative:
        return {"error": "The alternative must differ from the recommended route (omit it if there is none)."}

    decision = {"recommended": recommended, "alternative": alternative, "risks": risks, "rationale": str(rationale)}

    def summary(rid):
        r = routes[rid]
        verdict = {"cost_verdict": r["cost_verdict"]} if "cost_verdict" in r else {}
        return {**verdict, "route_id": rid, "via": [*r["chokepoints"], *r["other_passages"]], "risk": risks[rid]["risk"],
                "distance_nm": r["distance_nm"], "sea_days": r["sea_days"], "cost_usd": r["cost_usd"]["total"]}

    return {
        "comparison_id": comparison_id, "origin": comparison["origin"], "destination": comparison["destination"],
        "recommended": summary(recommended) if recommended else "No acceptable route",
        "alternative": summary(alternative) if alternative else "None submitted: the answer must not name one",
        "route_risks": risks, "rationale": decision["rationale"],
        "note": "Recorded and shown on the user's map. The final answer must recommend exactly these routes "
                "with these ratings.",
        "_geometry": {**comparison["_geometry"], "decision": decision},
    }
