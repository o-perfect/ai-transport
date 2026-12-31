"""Tools the agent can call. Each returns a JSON-serialisable dict.

Keys starting with "_" (e.g. "_series") are kept in the trace for the UI's
charts but stripped before the result is sent back to the LLM.
"""

import datetime as dt
import hashlib
import json
import math
import pathlib
import threading
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime

import requests

import strait_risk
from core import costs, fuel_price

from . import network as net

PORTWATCH = "https://services9.arcgis.com/weJ1QsnbMYJlCHdG/arcgis/rest/services"
GOOGLE_NEWS = "https://news.google.com/rss/search"
MARITIME_SITE = "gcaptain.com"  # maritime trade press, searched through Google News
CACHE_DIR = pathlib.Path(__file__).resolve().parent.parent / ".cache"

# One keep-alive session for all tools: over a long-distance VPN a new TLS
# handshake costs 1-3 s, so reusing connections matters more than anything else.
SESSION = requests.Session()
SESSION.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=16))

PORTWATCH_CHOKEPOINTS = strait_risk.CHOKEPOINTS  # name -> PortWatch portid

# Ship types and all cost figures live in core/costs.py (data/ships.json,
# data/cost_assumptions.json); the tools below never compute a cost themselves.
SHIPS = costs.ship_types()
DEFAULT_SHIP = "ulcv"
PASSAGES = {name: passage for name, (passage, _) in net.CHOKEPOINTS.items()}


def _portwatch_query(layer, params):
    CACHE_DIR.mkdir(exist_ok=True)
    # Hash the query: its text contains characters Windows forbids in filenames
    # (the "<=" / ">=" of the date filter), and truncating it could collide.
    digest = hashlib.md5(json.dumps(params, sort_keys=True).encode()).hexdigest()
    key = CACHE_DIR / f"{layer}_{digest}.json"
    if key.exists() and dt.datetime.now().timestamp() - key.stat().st_mtime < 6 * 3600:
        return json.loads(key.read_text())
    r = SESSION.get(f"{PORTWATCH}/{layer}/FeatureServer/0/query",
                    params={"f": "json", "returnGeometry": "false", "outFields": "*", **params},
                    timeout=30)
    r.raise_for_status()
    data = r.json()
    if "error" in data:  # ArcGIS reports errors with HTTP 200, e.g. 499 "Token Required"; don't cache them
        err = data["error"]
        raise RuntimeError(f"PortWatch unavailable (ArcGIS error {err.get('code')}: {err.get('message')})")
    rows = [f["attributes"] for f in data.get("features", [])]
    key.write_text(json.dumps(rows))
    return rows


def _daily(portid, start, end):
    return _portwatch_query("Daily_Chokepoints_Data", {
        "where": f"portid='{portid}' AND date >= DATE '{start}' AND date <= DATE '{end}'",
        "orderByFields": "date ASC", "resultRecordCount": 2000,
    })


def _avg(rows, field):
    return round(sum(r[field] for r in rows) / len(rows), 1) if rows else None


def get_chokepoint_traffic(chokepoint, days=30):
    """Recent daily transits through a chokepoint (IMF PortWatch, AIS-based),
    compared with the same window one year earlier and in 2023 (pre Red Sea crisis)."""
    exact = {k.lower(): k for k in PORTWATCH_CHOKEPOINTS}
    name = exact.get(str(chokepoint).strip().lower()) or net.resolve(chokepoint)
    if name not in PORTWATCH_CHOKEPOINTS:
        return {"error": f"Unknown chokepoint '{chokepoint}'. Known: {list(PORTWATCH_CHOKEPOINTS)}"}
    pid = PORTWATCH_CHOKEPOINTS[name]
    days = max(7, min(int(days), 365))

    latest = _portwatch_query("Daily_Chokepoints_Data", {
        "where": f"portid='{pid}'", "orderByFields": "date DESC", "resultRecordCount": 1})
    if not latest:
        return {"error": "No data returned from PortWatch"}
    end = dt.date.fromisoformat(latest[0]["date"])
    start = end - dt.timedelta(days=days - 1)

    def same_window(year):
        try:
            s, e = start.replace(year=year - (end.year - start.year)), end.replace(year=year)
        except ValueError:  # 29 Feb
            s, e = start - dt.timedelta(days=365), end - dt.timedelta(days=365)
        return s, e

    windows = [(start, end), same_window(end.year - 1), same_window(2023)]
    with ThreadPoolExecutor(max_workers=3) as pool:
        recent, last_year, pre_crisis = pool.map(lambda w: _daily(pid, *w), windows)

    def pct(a, b):
        return None if not a or not b else round(100 * (a - b) / b, 1)

    fields = ["n_total", "n_container", "n_tanker", "n_dry_bulk", "capacity"]
    summary = {f: {"recent_avg": _avg(recent, f), "year_ago_avg": _avg(last_year, f),
                   "2023_avg": _avg(pre_crisis, f),
                   "change_vs_year_ago_pct": pct(_avg(recent, f), _avg(last_year, f)),
                   "change_vs_2023_pct": pct(_avg(recent, f), _avg(pre_crisis, f))}
               for f in fields}
    return {
        "chokepoint": name,
        "window": f"{start} to {end} ({days} days)",
        "units": "n_* = vessel transits per day; capacity = deadweight tonnes per day",
        "daily_averages": summary,
        "source": "IMF PortWatch Daily_Chokepoints_Data",
        "_series": {"date": [r["date"] for r in recent], "n_total": [r["n_total"] for r in recent],
                    "year_ago_n_total": [r["n_total"] for r in last_year]},
    }


RISK_MAX_CHOKEPOINTS = 6


def assess_chokepoint_risk(chokepoints):
    """Data-based risk state (Normal / Reduced / Closed) of one or more chokepoints
    from the strait_risk HMM, with probabilities, risk index, outlook and why."""
    if isinstance(chokepoints, str):
        chokepoints = [chokepoints]
    # Resolve first, then de-duplicate: "red sea" and "Bab el-Mandeb" are one strait.
    names = list(dict.fromkeys(strait_risk.resolve(c) or net.resolve(c) or c
                               for c in chokepoints))[:RISK_MAX_CHOKEPOINTS]
    results = strait_risk.assess_many(names)
    out, series = [], {}
    for n in names:
        r = results[n]
        if "error" not in r:
            series[r["chokepoint"]] = r.pop("_series", None)
            r.pop("source", None), r.pop("notes", None)  # shared, given once below
        out.append(r)
    if all("error" in r for r in out):
        return {"error": "; ".join(r["error"] for r in out)}
    return {
        "assessments": out,
        "method_notes": strait_risk.api.method_notes(strait_risk.get_model()[0]),
        "source": strait_risk.api.SOURCE,
        "_series": series,
    }


def _route_cost(r, ship, speed_knots, fuel_price, war_risk, war_risk_pct, ets_share):
    c = costs.voyage_cost(r["distance_nm"], r["chokepoints"], ship, speed_knots=speed_knots,
                          fuel_price_usd_per_t=fuel_price, flagged_war_risk=tuple(war_risk),
                          war_risk_premium_pct=war_risk_pct, ets_share=ets_share)
    return {
        "distance_nm": round(r["distance_nm"]), "sea_days": round(c.sea_days, 1),
        "canal_waiting_days": c.canal_waiting_days, "chokepoints": r["chokepoints"],
        "other_passages": r.get("landmarks", []),  # e.g. Cape Horn: named, not blockable
        "war_risk_areas_transited": c.war_risk_chokepoints,
        "cost_usd": c.cost_usd(),
        "cost_per_unit": {"usd": round(c.per_unit, 1), "unit": c.per_unit_label},
        "fuel_t": round(c.fuel_t), "co2_t": round(c.co2_t),
        "path": r["path"],
    }


def _via(r):
    return " / ".join([*r["chokepoints"], *r.get("landmarks", [])]) or "open sea"


def _feature(r, costs, role, label):
    return {"type": "Feature", "geometry": r["geometry"],
            "properties": {"role": role, "route_id": costs["route_id"], "label": label, "origin": r["path"][0],
                           "destination": r["path"][-1], "distance_nm": costs["distance_nm"],
                           "sea_days": costs["sea_days"], "total_cost_usd": costs["cost_usd"]["total"],
                           "chokepoints": r["chokepoints"], "other_passages": r.get("landmarks", [])}}


def _as_list(value):
    """The model sometimes sends one name as a plain string instead of a list."""
    return [value] if isinstance(value, str) else list(value or ())


def _number(value, name, low, high):
    """None stays None; numbers (also sent as strings) must lie in [low, high]."""
    if value is None:
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {value!r}") from None
    if not low <= x <= high:
        raise ValueError(f"{name} must be between {low} and {high}, got {x:g}")
    return x


def _pick_options(base, origin, destination, closed, war_risk, cost, k=3):
    """Up to k alternatives to the baseline that show the real choices: the shortest and
    the cheapest route around the war-risk areas (where one exists), then the nearest
    re-routes. The nearest alone often all pass the same strait (e.g. three ways to the
    Red Sea), which would hide the option of sailing around it."""
    def others(blocked):  # the baseline itself is not an alternative to it
        return [r for r in net.alternatives(origin, destination, blocked, k=9)
                if not (r["chokepoints"] == base["chokepoints"]
                        and abs(r["distance_nm"] - base["distance_nm"]) < 1)]

    near = others(closed)
    avoid = []
    for c in sorted({c for r in (base, *near) for c in r["chokepoints"]} & war_risk):
        if net.route(origin, destination, (*closed, *avoid, c)):  # skip unavoidable ones (Hormuz for a Gulf port)
            avoid.append(c)
    safe = others((*closed, *avoid))
    picked = {}
    for r in [*safe[:1], *sorted(safe, key=cost)[:1], *near]:
        if len(picked) < k:
            picked.setdefault(tuple(r["chokepoints"]), r)
    return sorted(picked.values(), key=lambda r: r["distance_nm"])


def compare_routes(origin, destination, blocked_chokepoints=(), vessel_type=DEFAULT_SHIP,
                   speed_knots=None, fuel_price_usd_per_t=None, war_risk_chokepoints=(),
                   war_risk_premium_pct=None):
    """Baseline route vs. best alternatives when chokepoints are blocked, with
    distance, sea time and voyage cost from core/costs.py (fuel, charter, tolls,
    war-risk cover, EU ETS) and CO2."""
    try:
        speed_knots = _number(speed_knots, "speed_knots", 3, 30)
        fuel_price_usd_per_t = _number(fuel_price_usd_per_t, "fuel_price_usd_per_t", 1, 10_000)
        war_risk_premium_pct = _number(war_risk_premium_pct, "war_risk_premium_pct", 0, 20)
    except ValueError as e:
        return {"error": str(e)}
    blocked_chokepoints, war_risk_chokepoints = _as_list(blocked_chokepoints), _as_list(war_risk_chokepoints)
    o, d = net.resolve_port(origin), net.resolve_port(destination)
    bad = [x for x, r in ((origin, o), (destination, d)) if r is None]
    if bad:
        return {"error": f"Unknown port(s) {bad}. Closest matches: "
                         f"{ {x: net.suggest_ports(x) for x in bad} }. Use a port name, "
                         "'Name, Country' or a UN/LOCODE."}
    if o == d:
        return {"error": f"Origin and destination are the same port ({o})."}
    if vessel_type not in SHIPS:
        return {"error": f"Unknown vessel_type. Options: {list(SHIPS)}"}
    ship = SHIPS[vessel_type]
    # Looked up once, so every route of a comparison is priced alike; None = the fixed price.
    live_fuel = None if fuel_price_usd_per_t else fuel_price.current()
    if live_fuel:
        fuel_price_usd_per_t = live_fuel["usd_per_t"]
    blocked = [net.resolve(c) for c in blocked_chokepoints if net.resolve(c) in net.CHOKEPOINTS]
    unknown = [c for c in blocked_chokepoints if net.resolve(c) not in net.CHOKEPOINTS]
    war_risk = [net.resolve(c) for c in war_risk_chokepoints if net.resolve(c)]
    restricted = costs.too_big_for(ship, PASSAGES)
    ets_share = costs.eu_ets_share(net.port_country(o), net.port_country(d))

    def costed(r):
        return _route_cost(r, ship, speed_knots, fuel_price_usd_per_t, war_risk,
                           war_risk_premium_pct, ets_share)

    base = net.route(o, d, restricted)
    if base is None:
        return {"error": "No route between these ports in the network model"}
    baseline = {"route_id": "baseline", **costed(base)}
    war_areas = {*war_risk, *costs.load_assumptions()["war_risk_premium_pct"]} - set(blocked)
    alt_routes = _pick_options(base, o, d, (*blocked, *restricted), war_areas,
                               cost=lambda r: costed(r)["cost_usd"]["total"])
    alts = [{"route_id": f"option_{i}", **costed(r)} for i, r in enumerate(alt_routes, 1)]
    base_ok = not set(base["chokepoints"]) & set(blocked)
    for a in alts:
        a["extra_vs_baseline"] = {
            "distance_nm": a["distance_nm"] - baseline["distance_nm"],
            "sea_days": round(a["sea_days"] - baseline["sea_days"], 1),
            "cost_usd": a["cost_usd"]["total"] - baseline["cost_usd"]["total"],
            "co2_t": a["co2_t"] - baseline["co2_t"],
        }
        extra = a["extra_vs_baseline"]["cost_usd"]  # in words too: models misread a negative extra cost
        a["cost_verdict"] = "same cost as the baseline" if not extra else \
            f"{abs(extra):,} USD {'cheaper' if extra < 0 else 'more expensive'} than the baseline"
    assumptions = costs.assumptions_used(ship, speed_knots, fuel_price_usd_per_t, war_risk_premium_pct)
    if live_fuel:
        assumptions["fuel_price_date"] = live_fuel["date"]
        src = assumptions["sources"]
        assumptions["sources"] = {**src, "fuel_price_usd_per_t": fuel_price.source(live_fuel),
                                  "as_of": f"fuel price {live_fuel['date']}, all other costs {src['as_of']}"}
    charged_war_risk = sorted({c for r in (baseline, *alts) for c in r["war_risk_areas_transited"]})
    return {
        "origin": o, "destination": d, "blocked": blocked, "unrecognised_blocked": unknown,
        "flagged_war_risk": sorted(war_risk),
        "vessel": f"{vessel_type}: {ship.name}", "vessel_cannot_use": restricted,
        "eu_ets_share_of_co2": ets_share,
        "assumptions": assumptions,
        "baseline_route": baseline,
        "alternatives": alts or ("No other route found; the baseline is not affected by the blockages"
                                 if base_ok else "No feasible route with these blockages"),
        "_geometry": {"type": "FeatureCollection", "features": [
            _feature(base, baseline, "baseline", "Baseline: " + _via(base)),
            *(_feature(r, a, "alternative", f"Option {i}: " + _via(r))
              for i, (r, a) in enumerate(zip(alt_routes, alts), 1))],
            "scenario": {"blocked": blocked, "war_risk": sorted({*war_risk, *charged_war_risk} - set(blocked)),
                         "vessel_cannot_use": restricted}},
    }


AFFECTED_SHOWN = 15  # the full list is long and slows the LLM down; the UI gets all of it


def _affected_links(c, no_go):
    """Port pairs whose route uses chokepoint c, with distances with and without it.
    About 300 searoute runs (30-60 s), so the result is kept on disk; the key includes
    the routing code and data, so a change there recomputes it."""
    src = b"".join(p.read_bytes() for p in (pathlib.Path(net.__file__),
                                            CACHE_DIR.parent / "data" / "chokepoints.json") if p.exists())
    digest = hashlib.md5(json.dumps([c, sorted(no_go), sorted(net.PORTS)]).encode() + src).hexdigest()
    key = CACHE_DIR / f"affected_{digest}.json"
    if key.exists():
        return json.loads(key.read_text(encoding="utf-8"))
    links, ports = [], list(net.PORTS)
    for i, a in enumerate(ports):
        for b in ports[i + 1:]:
            r = net.route(a, b, no_go)
            if r is None or c not in r["chokepoints"]:
                continue
            r2 = net.route(a, b, no_go + (c,))
            links.append({"link": f"{a} - {b}", "nm": r["distance_nm"],
                          "detour_nm": r2 and r2["distance_nm"], "detour_via": r2 and r2["chokepoints"]})
    CACHE_DIR.mkdir(exist_ok=True)
    tmp = key.with_suffix(f".{threading.get_ident()}.tmp")  # warm_up may write the same file
    tmp.write_text(json.dumps(links), encoding="utf-8")
    tmp.replace(key)
    return links


def warm_up():
    """Fill the slow caches in the background when the app starts: the strait risk model
    (fitted once per process, ~8 s) and the affected links of every chokepoint for every
    ship size (on disk, so slow only the very first time)."""
    fuel_price.current()
    try:
        assess_chokepoint_risk(list(PORTWATCH_CHOKEPOINTS))
    except Exception:  # PortWatch down: the tool reports that itself when called
        pass
    default = tuple(costs.too_big_for(SHIPS[DEFAULT_SHIP], PASSAGES))
    for no_go in sorted({tuple(costs.too_big_for(s, PASSAGES)) for s in SHIPS.values()},
                        key=lambda g: g != default):  # the default ship first
        for c in net.CHOKEPOINTS:
            _affected_links(c, no_go)


def find_affected_routes(chokepoint, vessel_type=DEFAULT_SHIP, speed_knots=None):
    """Which port-to-port links in the network depend on a chokepoint, and how
    much distance/time each loses if it is closed. Sorted by extra sea days."""
    c = net.resolve(chokepoint)
    if c not in net.CHOKEPOINTS:
        return {"error": f"'{chokepoint}' is not in the routing network. Options: {list(net.CHOKEPOINTS)}"}
    ship = SHIPS.get(vessel_type, SHIPS[DEFAULT_SHIP])
    try:
        speed_knots = _number(speed_knots, "speed_knots", 3, 30) or ship.service_speed_kn
    except ValueError as e:
        return {"error": str(e)}
    no_go = tuple(costs.too_big_for(ship, PASSAGES))
    rows = []
    ports = list(net.PORTS)
    for link in _affected_links(c, no_go):
        nm, nm2 = link["nm"], link["detour_nm"]
        row = {"link": link["link"], "baseline_nm": round(nm)}
        if nm2 is None:
            row.update(detour="none (link cut)")
        else:
            row.update(detour_nm=round(nm2), extra_nm=round(nm2 - nm),
                       extra_days=round((nm2 - nm) / (speed_knots * 24), 1),
                       extra_pct=round(100 * (nm2 - nm) / nm, 1),
                       detour_via=link["detour_via"])
        rows.append(row)
    rows.sort(key=lambda r: -r.get("extra_days", 1e9))
    return {"chokepoint": c, "speed_knots": speed_knots, "links_affected": len(rows),
            "links_total": len(ports) * (len(ports) - 1) // 2,
            "links_cut": sum("detour" in r for r in rows),
            "affected": rows[:AFFECTED_SHOWN],
            "note": f"Worst {AFFECTED_SHOWN} links shown" if len(rows) > AFFECTED_SHOWN else "All links shown",
            "_all_affected": rows}


def _news_search(q):
    """Google News RSS search, newest first. Cached for 30 min; an older copy is
    used if the request fails (e.g. 429 rate limit)."""
    CACHE_DIR.mkdir(exist_ok=True)
    key = CACHE_DIR / f"news_{hashlib.md5(q.encode()).hexdigest()}.xml"
    if not key.exists() or dt.datetime.now().timestamp() - key.stat().st_mtime > 1800:
        try:
            r = SESSION.get(GOOGLE_NEWS, params={"q": q, "hl": "en-US", "gl": "US", "ceid": "US:en"},
                            headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
            r.raise_for_status()
            key.write_bytes(r.content)
        except requests.RequestException:
            if not key.exists():
                raise  # nothing cached to fall back on
    items = []
    for it in ET.fromstring(key.read_bytes()).iter("item"):
        source = it.findtext("source", "")
        title = it.findtext("title", "").removesuffix(f" - {source}")
        if not title.endswith("Archives"):  # site listing pages, not articles
            items.append({"date": f"{parsedate_to_datetime(it.findtext('pubDate')):%Y-%m-%d}",
                          "source": source, "title": title})
    return sorted(items, key=lambda i: i["date"], reverse=True)


def get_news(query, days=7):
    """Recent headlines for a query from maritime trade press (gCaptain) and general news."""
    days = max(1, min(int(days), 30))
    with ThreadPoolExecutor(max_workers=2) as pool:
        maritime, general = pool.map(_news_search, [f"{query} site:{MARITIME_SITE} when:{days}d",
                                                    f"{query} when:{days}d"])
    general = [i for i in general if i["source"] != "gCaptain"]
    return {"query": query, "days": days, "maritime": maritime[:6], "general": general[:8],
            "_items": maritime + general}


# --- port disruptions (IMF PortWatch ports, daily port calls, disruption events) ----

def _portwatch_ports():
    """All PortWatch ports (about 2,000; the service returns 1,000 rows per page)."""
    rows, offset = [], 0
    while True:
        page = _portwatch_query("PortWatch_ports_database", {
            "where": "1=1", "orderByFields": "ObjectId", "resultOffset": offset, "resultRecordCount": 1000})
        rows += page
        if len(page) < 1000:
            return rows
        offset += 1000


def _km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(a))


def _match_portwatch_port(label, ports):
    """PortWatch port for one of our port labels: by UN/LOCODE, else by name nearby
    ("Los Angeles" -> "Los Angeles-Long Beach"), else the nearest port within 75 km."""
    if label.endswith(")") and "(" in label:
        code = label[label.rindex("(") + 1:-1].replace(" ", "").upper()
        hit = [p for p in ports if (p.get("LOCODE") or "").replace(" ", "").upper() == code]
        if hit:
            return max(hit, key=lambda p: p.get("vessel_count_total") or 0)
    lon, lat = net.port_coords(label)
    located = [(p, _km(lat, lon, p["lat"], p["lon"])) for p in ports if p.get("lat") is not None]
    name = label.split(" (")[0].split(",")[0].strip().lower()
    named = [p for p, km in located if km <= 150 and (p["portname"].lower().startswith(name)
                                                      or name.startswith(p["portname"].lower()))]
    if named:
        return max(named, key=lambda p: p.get("vessel_count_total") or 0)
    near = [(km, p) for p, km in located if km <= 75]
    return min(near, key=lambda x: x[0])[1] if near else None


def _routable_label(pw_port):
    """Our routing label for a PortWatch port, or None if the sea-route network doesn't know it."""
    code = (pw_port.get("LOCODE") or "").replace(" ", "")
    label = net.resolve_port(code) if code else None
    return label or net.resolve_port(pw_port.get("fullname") or pw_port["portname"])


def _daily_port_calls(portid, start, end):
    return _portwatch_query("Daily_Ports_Data", {
        "where": f"portid='{portid}' AND date >= DATE '{start}' AND date <= DATE '{end}'",
        "orderByFields": "date ASC", "resultRecordCount": 2000,
    })


def _port_events(portid, since):
    rows = _portwatch_query("portwatch_disruptions_database", {
        "where": f"affectedports LIKE '%{portid}%'", "orderByFields": "fromdate DESC", "resultRecordCount": 200,
        "outFields": "eventname,eventtype,alertlevel,severitytext,country,fromdate,todate,affectedports,n_affectedports",
    })
    events = []
    for e in rows:
        if portid not in [p.strip() for p in (e.get("affectedports") or "").split(";")]:
            continue  # LIKE also matches port12 inside port123
        start, end = (dt.date.fromtimestamp((e.get(k) or 0) / 1000) for k in ("fromdate", "todate"))
        if end >= since:
            events.append({"event": e.get("eventname"), "type": e.get("eventtype"), "alert": e.get("alertlevel"),
                           "severity": e.get("severitytext"), "from": f"{start}", "to": f"{end}",
                           "ports_affected": e.get("n_affectedports")})
    return events


def assess_port_disruption(port, trade_partner=None, vessel_type=DEFAULT_SHIP, days=30, radius_km=500):
    """A port's live state (daily port calls vs. a year ago and vs. the weeks before),
    recorded disruption events affecting it, and nearby alternative ports; with a
    trade partner, the sea route and voyage cost to each alternative."""
    try:
        days = int(_number(days, "days", 7, 180))
        radius_km = _number(radius_km, "radius_km", 50, 2000)
    except ValueError as e:
        return {"error": str(e)}
    label = net.resolve_port(port)
    if label is None:
        return {"error": f"Unknown port '{port}'. Closest matches: {net.suggest_ports(port)}"}
    ports = _portwatch_ports()
    pw = _match_portwatch_port(label, ports)
    if pw is None:
        return {"error": f"'{label}' is not covered by IMF PortWatch"}

    # 1) live state from daily port calls
    latest = _portwatch_query("Daily_Ports_Data", {"where": f"portid='{pw['portid']}'",
                                                   "orderByFields": "date DESC", "resultRecordCount": 1})
    if not latest:
        return {"error": f"No daily port-call data for {pw['fullname']}"}
    end = dt.date.fromisoformat(latest[0]["date"])
    span = max(days, 7 + 28)  # the comparison below needs the 4 weeks before the last week
    start = end - dt.timedelta(days=span - 1)
    year_ago = (start - dt.timedelta(days=364), end - dt.timedelta(days=364))  # same weekdays
    with ThreadPoolExecutor(max_workers=3) as pool:
        f_now = pool.submit(_daily_port_calls, pw["portid"], start, end)
        f_ago = pool.submit(_daily_port_calls, pw["portid"], *year_ago)
        f_ev = pool.submit(_port_events, pw["portid"], end - dt.timedelta(days=365))
        now, ago, events = f_now.result(), f_ago.result(), f_ev.result()
    recent, ago_recent = now[-days:], ago[-days:]
    last7, before = now[-7:], now[-35:-7]

    def pct(a, b):
        return None if a is None or not b else round(100 * (a - b) / b, 1)

    fields = ["portcalls", "portcalls_container", "portcalls_tanker", "portcalls_dry_bulk", "import", "export"]
    calls = {f: {"recent_avg": _avg(recent, f), "year_ago_avg": _avg(ago_recent, f),
                 "change_vs_year_ago_pct": pct(_avg(recent, f), _avg(ago_recent, f))} for f in fields}
    drop_7d = pct(_avg(last7, "portcalls"), _avg(before, "portcalls"))
    worst = min(x for x in (drop_7d, calls["portcalls"]["change_vs_year_ago_pct"], 0) if x is not None)
    status = "severely disrupted" if worst <= -50 else "reduced activity" if worst <= -25 else "normal"
    active = [e for e in events if e["to"] >= f"{end - dt.timedelta(days=14)}"]

    # 2) nearby alternative ports the routing network knows
    size = pw.get("vessel_count_total") or 0
    candidates = sorted(
        (p for p in ports if p["portid"] != pw["portid"] and p.get("lat") is not None
         and (p.get("vessel_count_total") or 0) >= max(50, 0.05 * size)
         and _km(pw["lat"], pw["lon"], p["lat"], p["lon"]) <= radius_km),
        key=lambda p: -(p.get("vessel_count_total") or 0))
    alternatives = []
    for p in candidates:
        alt_label = _routable_label(p)
        if alt_label is None or alt_label == label:
            continue
        alternatives.append({"port": alt_label, "country": p.get("country"),
                             "distance_from_disrupted_port_km": round(_km(pw["lat"], pw["lon"], p["lat"], p["lon"])),
                             "vessel_count_per_year": p.get("vessel_count_total"),
                             "share_of_country_sea_imports_pct": p.get("share_country_maritime_import")})
        if len(alternatives) == 3:
            break

    # 3) with a trade partner: sea route and voyage cost to the disrupted port and to each alternative
    if trade_partner:
        legs = {}
        for name in [label, *(a["port"] for a in alternatives)]:
            r = compare_routes(trade_partner, name, vessel_type=vessel_type)
            if "error" in r and name == label:
                return {"error": r["error"]}  # e.g. unknown trade partner or vessel type
            legs[name] = None if "error" in r else r["baseline_route"]
        base = legs[label]
        for a in alternatives:
            leg = legs.get(a["port"])
            if leg:
                a["voyage_from_trade_partner"] = {
                    "distance_nm": leg["distance_nm"], "sea_days": leg["sea_days"],
                    "total_cost_usd": leg["cost_usd"]["total"],
                    "extra_vs_disrupted_port": {"distance_nm": leg["distance_nm"] - base["distance_nm"],
                                                "sea_days": round(leg["sea_days"] - base["sea_days"], 1),
                                                "cost_usd": leg["cost_usd"]["total"] - base["cost_usd"]["total"]}}
        voyage = {"trade_partner": net.resolve_port(trade_partner), "vessel": f"{vessel_type}: {SHIPS[vessel_type].name}",
                  "to_disrupted_port": {"distance_nm": base["distance_nm"], "sea_days": base["sea_days"],
                                        "total_cost_usd": base["cost_usd"]["total"]}}
    else:
        voyage = None

    return {
        "port": label, "portwatch_port": pw["fullname"], "country": pw.get("country"),
        "vessel_count_per_year": size, "share_of_country_sea_imports_pct": pw.get("share_country_maritime_import"),
        "window": f"{end - dt.timedelta(days=days - 1)} to {end} ({days} days)",
        "daily_port_calls": calls,
        "last_7_days_vs_previous_4_weeks_pct": drop_7d,
        "status": status,
        "status_rule": "severely disrupted if port calls are down 50 % or more (last 7 days vs. the 4 weeks "
                       "before, or vs. a year ago), reduced activity at 25 %; a data signal, not an official status",
        "disruption_events_last_12_months": events[:6],
        "active_events": active,
        "alternative_ports": alternatives,
        "voyage": voyage,
        "note": "Sea legs only: onward transport from an alternative port to the original hinterland, port "
                "fees and congestion at the alternative port are not included. Events are natural hazards "
                "(GDACS via PortWatch); strikes and political closures only appear in the news.",
        "source": "IMF PortWatch (Daily_Ports_Data, ports and disruptions databases)",
        "_series": {"date": [r["date"] for r in now], "portcalls": [r["portcalls"] for r in now],
                    "year_ago_portcalls": [r["portcalls"] for r in ago]},
    }


# --- OpenAI-style tool schemas ----------------------------------------------

_port_param = {"type": "string",
               "description": "Any world port: a name (e.g. 'Sydney'), 'Name, Country' to disambiguate, "
                              "or a UN/LOCODE (e.g. 'AUSYD'). Main hubs: " + ", ".join(net.PORTS)}
_choke_enum = list(net.CHOKEPOINTS)
_vessel_param = {"type": "string", "enum": list(SHIPS), "default": DEFAULT_SHIP,
                 "description": "Ship type: " + "; ".join(f"{s.id} = {s.name}" for s in SHIPS.values())
                                + ". Pick the one that fits the cargo (containers, dry bulk, crude, LNG)."}
_speed_param = {"type": "number", "description": "Speed in knots. Omit to use the ship's service speed."}

SCHEMAS = [
    {"type": "function", "function": {
        "name": "get_chokepoint_traffic",
        "description": "Live AIS-based daily vessel transits through a maritime chokepoint from IMF PortWatch. "
                       "Returns recent daily averages by vessel type and % change vs. the same window a year "
                       "ago and in 2023 (before the Red Sea crisis). Use to assess current disruption level.",
        "parameters": {"type": "object", "properties": {
            "chokepoint": {"type": "string", "enum": list(PORTWATCH_CHOKEPOINTS)},
            "days": {"type": "integer", "description": "Window length in days (7-365)", "default": 30},
        }, "required": ["chokepoint"]}}},
    {"type": "function", "function": {
        "name": "assess_chokepoint_risk",
        "description": "Data-based risk state of chokepoints from a statistical model (hidden Markov model) fitted "
                       "on IMF PortWatch transits since 2019. For each chokepoint: state Normal / Reduced / Closed "
                       "(bands of total traffic vs normal for the season; the result gives the exact bands), state "
                       "probabilities, a 0-100 risk index, weeks in the current state, the chance of being in that "
                       "state 4/8/13 weeks from now, transits vs normal, which ship types are missing, and why. "
                       "Weekly data: it lags events by 1-2 weeks, so compare with recent news. Pass several "
                       "chokepoints in one call.",
        "parameters": {"type": "object", "properties": {
            "chokepoints": {"type": "array", "items": {"type": "string", "enum": list(PORTWATCH_CHOKEPOINTS)},
                            "description": f"Up to {RISK_MAX_CHOKEPOINTS} chokepoints"},
        }, "required": ["chokepoints"]}}},
    {"type": "function", "function": {
        "name": "compare_routes",
        "description": "Compute the normal (baseline) sea route between two ports and up to 3 alternative routes "
                       "when chokepoints are blocked. Returns distance, sea days, canal waiting days, voyage cost "
                       "breakdown (fuel, charter time, canal tolls, war-risk insurance, EU ETS carbon cost), cost "
                       "per TEU or per tonne, CO2, the extra vs. baseline, and the cost assumptions with sources. "
                       "Chokepoints with a current war-risk premium (e.g. Bab el-Mandeb, Hormuz) are always "
                       "charged; use war_risk_chokepoints to also price other dangerous-but-open chokepoints. "
                       "The shortest and the cheapest route around the war-risk areas are included if they exist. It does not "
                       "recommend a route: judge the options and submit your choice with decide_route.",
        "parameters": {"type": "object", "properties": {
            "origin": _port_param,
            "destination": _port_param,
            "blocked_chokepoints": {"type": "array", "items": {"type": "string", "enum": _choke_enum},
                                    "description": "Only chokepoints that are closed (user says so, or confirmed). "
                                                   "Risky but open ones go in war_risk_chokepoints"},
            "vessel_type": _vessel_param,
            "speed_knots": _speed_param,
            "fuel_price_usd_per_t": {"type": "number",
                                     "description": "Omit to use the current assumption (VLSFO)"},
            "war_risk_chokepoints": {"type": "array", "items": {"type": "string", "enum": _choke_enum},
                                     "description": "Extra open but high-risk chokepoints that trigger a war-risk premium"},
            "war_risk_premium_pct": {"type": "number",
                                     "description": "Overrides the war-risk premium (% of hull value per transit) "
                                                    "for every charged chokepoint. Omit to use the defaults."},
        }, "required": ["origin", "destination"]}}},
    {"type": "function", "function": {
        "name": "find_affected_routes",
        "description": "Network impact analysis over the model's main hub ports: the port-to-port links whose "
                       "normal route uses the given chokepoint, with the detour distance and extra days if it "
                       "closes (worst links first).",
        "parameters": {"type": "object", "properties": {
            "chokepoint": {"type": "string", "enum": _choke_enum},
            "vessel_type": _vessel_param,
            "speed_knots": _speed_param,
        }, "required": ["chokepoint"]}}},
    {"type": "function", "function": {
        "name": "get_news",
        "description": "Recent news headlines (date, outlet, title) from maritime trade press (gCaptain) and "
                       "general news (Google News). Use to learn what is happening now: closures, attacks, "
                       "war-risk insurance, fuel prices, port strikes or congestion.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "Search terms, e.g. 'Red Sea shipping attacks', "
                                                      "'Suez Canal', 'bunker fuel prices'"},
            "days": {"type": "integer", "description": "How many days back (1-30)", "default": 7},
        }, "required": ["query"]}}},
]

SCHEMAS.append({"type": "function", "function": {
    "name": "assess_port_disruption",
    "description": "Port disruption analysis from IMF PortWatch: a port's daily port calls (total, container, "
                   "tanker, dry bulk, import/export) vs. a year ago and vs. the previous 4 weeks, a data-based "
                   "status (normal / reduced / severely disrupted), recorded disruption events affecting the port "
                   "(storms, floods, earthquakes) and up to 3 nearby alternative ports. With trade_partner, also "
                   "the sea route and voyage cost from the partner to the port and to each alternative. Use for "
                   "port closures, strikes, congestion or storms at a port.",
    "parameters": {"type": "object", "properties": {
        "port": _port_param,
        "trade_partner": {**_port_param, "description": "Optional: the other end of the voyage (origin or "
                                                        "destination), to cost rerouting to an alternative port."},
        "vessel_type": _vessel_param,
        "days": {"type": "integer", "description": "Window length in days (7-180)", "default": 30},
        "radius_km": {"type": "number", "description": "Search radius for alternative ports (50-2000 km)",
                      "default": 500},
    }, "required": ["port"]}}})

FUNCTIONS = {
    "get_chokepoint_traffic": get_chokepoint_traffic,
    "assess_chokepoint_risk": assess_chokepoint_risk,
    "compare_routes": compare_routes,
    "find_affected_routes": find_affected_routes,
    "get_news": get_news,
    "assess_port_disruption": assess_port_disruption,
}
