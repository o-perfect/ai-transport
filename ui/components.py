"""Presentation helpers for the Streamlit page: CSS, header, route result cards.

Everything here only formats data the agent already returned (the GeoJSON in
st.session_state[AGENT_ROUTES], see shared_state.py); nothing changes what the
agent computes. Styles are in ui/styles.css.
"""
import base64
import html
import pathlib

import pandas as pd
import streamlit as st

CSS_FILE = pathlib.Path(__file__).with_name("styles.css")
MAP_MARKER = "/* @@map@@"

# Palette (keep in sync with .streamlit/config.toml and ui/styles.css)
ACCENT = "#22D3EE"
BASELINE_GREY = "#8B96A8"
ALT_COLORS = ["#22D3EE", "#A78BFA", "#F472B6"]  # option 1, 2, 3: line on the map = card stripe
RED, AMBER, GREEN, NEUTRAL = "#EF4444", "#F59E0B", "#22C55E", "#64748B"

# Example prompt chips: (icon, title, subtitle). The prompt sent is app_chat.EXAMPLES[i], unchanged.
EXAMPLE_CHIPS = [
    (":material/sailing:", "Suez Canal closed", "Shanghai → Rotterdam, options and cost"),
    (":material/shield:", "Red Sea war risk", "Insure the transit or go via the Cape?"),
    (":material/oil_barrel:", "Hormuz closure", "Which trade links are hit, how badly"),
    (":material/monitoring:", "Panama traffic", "Live transits vs. last year"),
]

def svg_img(svg: str, size: int) -> str:
    """st.html strips inline <svg>, so icons go in as data-URI images."""
    if "xmlns=" not in svg:  # required when an SVG is loaded as an image
        svg = svg.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1)
    data = base64.b64encode(svg.encode()).decode()
    return f'<img src="data:image/svg+xml;base64,{data}" width="{size}" height="{size}" alt="">'


LOGO_SVG = (
    '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#22D3EE" stroke-width="1.6" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<circle cx="12" cy="12" r="9" opacity=".35"/><circle cx="12" cy="12" r="4.5" opacity=".55"/>'
    '<path d="M3.5 15.5c2.6-.6 4-3.6 7-4.4 3.4-.9 5.2 1.7 9.9.4"/>'
    '<circle cx="10.5" cy="11.1" r="1.5" fill="#22D3EE" stroke="none"/></svg>'
)
AGENT_ICON_SVG = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#22D3EE" stroke-width="1.8" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M4 18a8 8 0 1 1 16 0"/><path d="M12 18l4-6"/><circle cx="12" cy="18" r="1.2" fill="#22D3EE"/></svg>'
)


# ---------------------------------------------------------------- CSS
def _css_parts() -> tuple[str, str]:  # read each run, so edits to styles.css show on reload
    page, _, rest = CSS_FILE.read_text(encoding="utf-8").partition(MAP_MARKER)
    return page, rest.split("*/", 1)[-1]


def inject_css():
    """Page styles; call once per run, before anything is drawn."""
    st.html(f"<style>{_css_parts()[0]}</style>")


def map_css() -> str:
    """Styles for inside the folium iframe (legend, markers, tooltips)."""
    return _css_parts()[1]


# ---------------------------------------------------------------- formatting
def money(x: float) -> str:
    if abs(x) >= 1e6:
        return f"${x / 1e6:,.2f}M"
    return f"${x:,.0f}"


def signed_money(x: float) -> str:
    return ("+" if x > 0 else "−" if x < 0 else "±") + money(abs(x))


def _delta(value: float, text: str) -> str:
    """Amber up-arrow when worse than baseline, green down-arrow when better."""
    if round(value, 1) == 0:
        return f'<span class="flat">± {text}</span>'
    cls, arrow = ("up", "↑") if value > 0 else ("down", "↓")
    return f'<span class="{cls}">{arrow} {text}</span>'


# ---------------------------------------------------------------- scenario semantics
def chokepoint_status(name: str, scenario: dict) -> tuple[str, str, str]:
    """(label, kind, colour); kind is closed | restricted | war | neutral."""
    if name in scenario.get("blocked", []):
        return "Closed", "closed", RED
    if name in scenario.get("vessel_cannot_use", []):
        return "Too large for this vessel", "restricted", RED
    if name in scenario.get("war_risk", []):
        return "War risk (open)", "war", AMBER
    return "No closure or war risk flagged", "neutral", NEUTRAL


def route_color(i: int, props: dict) -> str:
    return BASELINE_GREY if props["role"] == "baseline" else ALT_COLORS[(i - 1) % len(ALT_COLORS)]


def route_tag(i: int, props: dict) -> str:
    return "Baseline" if props["role"] == "baseline" else f"Option {i}"


def _short(name: str) -> str:
    return name.replace("Strait of ", "").replace(" Strait", "")


def route_name(props: dict) -> str:
    chokes = [*(props.get("chokepoints") or []), *(props.get("other_passages") or [])]
    return "Open sea" if not chokes else "via " + " → ".join(_short(c) for c in chokes)  # in passing order


RISK_CLASS = {"Low": "ok", "Medium": "war", "High": "high", "Critical": "blocked"}


def route_risk(props: dict, routes: dict) -> tuple[str, str, str]:
    """(badge text, css class, reason): the agent's rating of the route. Before it has
    decided, only the plain facts of the scenario."""
    scenario = routes.get("scenario", {})
    chokes = set(props.get("chokepoints") or [])
    if chokes & {*scenario.get("blocked", []), *scenario.get("vessel_cannot_use", [])}:
        return "Passes closure", "blocked", ""
    rated = routes.get("decision", {}).get("risks", {}).get(props.get("route_id"))
    if rated:
        return f"{rated['risk']} risk", RISK_CLASS[rated["risk"]], rated["reason"]
    if chokes & set(scenario.get("war_risk", [])):
        return "War-risk area", "war", ""
    return "Not rated", "none", ""


def decided_index(routes: dict, role: str) -> int | None:
    """Index of the agent's "recommended" or "alternative" route (agent/decision.py), or
    None. The UI never picks a route itself."""
    rid = routes.get("decision", {}).get(role)
    return next((i for i, f in enumerate(routes.get("features", []))
                 if rid and f["properties"].get("route_id") == rid), None)


# ---------------------------------------------------------------- header
def header(busy: bool):
    pill = ('<span class="cra-pill busy"><span class="dot"></span>Analyzing…</span>' if busy else
            '<span class="cra-pill"><span class="dot"></span>Agent ready</span>')
    st.html(f"""
<div class="cra-header">
  <div class="cra-brand">
    <div class="cra-logo">{svg_img(LOGO_SVG, 22)}</div>
    <div>
      <div class="cra-title">Corridor Risk Agent<span class="cra-title-sub">Maritime Intelligence</span></div>
      <div class="cra-tagline">Type or speak a disruption in plain language. The agent checks live traffic and
        news, reroutes, and prices every option.</div>
    </div>
  </div>
  <div class="cra-header-right">
    <span class="cra-source">Data: IMF PortWatch, searoute, Google News</span>
    {pill}
  </div>
</div>""")


INTRO_STEPS = [
    ("1", "Describe the disruption",
     "Type or speak it in the chat, e.g. a closed canal, a strait under attack or a port strike, "
     "with the trade lane you care about."),
    ("2", "The agent gathers evidence",
     "It reads live vessel traffic from IMF PortWatch and recent news to see what is really "
     "happening at the chokepoints and ports."),
    ("3", "It reroutes and prices every option",
     "Alternative sea routes on the searoute network, priced by a fixed cost model: fuel, charter "
     "time, canal tolls, war-risk insurance and EU ETS."),
    ("4", "You get a plan",
     "Routes on the map with cost cards below, and in the chat a report with a risk rating, "
     "recommendations and the sources used."),
]


def intro_lead():
    st.html("""
<div class="cra-intro-lead">
  <span class="cra-eyebrow">How it works</span>
  <p>An AI agent for <b>geopolitical shocks to shipping corridors</b>. It assesses the risk of a
    disruption and builds a contingency plan from live data, never from guesses: every number
    comes from a tool.</p>
</div>""")


def intro_steps():
    steps = "".join(f"""
  <div class="cra-step">
    <div class="num">{n}</div>
    <div><b>{title}</b><p>{text}</p></div>
  </div>""" for n, title, text in INTRO_STEPS)
    st.html(f'<div class="cra-steps">{steps}</div>')


def chat_title():
    st.html(f"""
<div class="cra-chat-title">
  <div class="ico">{svg_img(AGENT_ICON_SVG, 15)}</div>
  <div><b>Risk analyst</b><small>Answers built on live data and tools</small></div>
</div>""")


def example_label(i: int) -> str:
    _, title, sub = EXAMPLE_CHIPS[i]
    return f"**{title}**  \n{sub}"


def example_icon(i: int) -> str:
    return EXAMPLE_CHIPS[i][0]


# ---------------------------------------------------------------- results panel
def results_title(features: list):
    p = features[0]["properties"]
    st.html(f"""
<div class="cra-section">
  <span class="cra-eyebrow">Route options</span>
  <span class="cra-section-title">{html.escape(p['origin'])}<span class="arrow">→</span>{html.escape(p['destination'])}</span>
</div>""")


def kpi_strip(routes: dict):
    features, scenario = routes["features"], routes.get("scenario", {})
    base = features[0]["properties"]
    rec, alt = decided_index(routes, "recommended"), decided_index(routes, "alternative")
    flagged = list(dict.fromkeys([*scenario.get("blocked", []), *scenario.get("war_risk", [])]))
    flagged_sub = ", ".join(
        f"{_short(c)} {'closed' if c in scenario.get('blocked', []) else 'war risk'}" for c in flagged) or "none"

    if rec is None:
        rec_value, rec_sub = ("No acceptable route", "agent's decision") if "decision" in routes else \
            ("Not decided", "the agent gave no route decision")
        days_value, days_sub, cost_value, cost_sub = "—", "", "—", ""
    else:
        p = features[rec]["properties"]
        rec_value = f"{route_tag(rec, p)}: {route_name(p)}"
        rec_sub = route_risk(p, routes)[0] + (
            f"; alternative: {route_tag(alt, features[alt]['properties'])}" if alt is not None else "")
        d_days, d_nm = p["sea_days"] - base["sea_days"], p["distance_nm"] - base["distance_nm"]
        d_cost = p["total_cost_usd"] - base["total_cost_usd"]
        days_value, days_sub = f"{d_days:+.1f} d", f"{d_nm:+,} nm vs. baseline"
        cost_value, cost_sub = signed_money(d_cost), f"baseline {money(base['total_cost_usd'])}"

    tiles = [
        ("Recommended", rec_value, rec_sub, "text"),
        ("Added transit", days_value, days_sub, ""),
        ("Cost impact", cost_value, cost_sub, ""),
        ("Flagged chokepoints", str(len(flagged)), flagged_sub, ""),
    ]
    st.html('<div class="cra-kpis">' + "".join(
        f'<div class="cra-kpi"><div class="cra-kpi-label">{label}</div>'
        f'<div class="cra-kpi-value {cls}" title="{html.escape(value)}">{html.escape(value)}</div>'
        f'<div class="cra-kpi-sub">{html.escape(sub)}</div></div>'
        for label, value, sub, cls in tiles) + "</div>")


def route_cards(routes: dict):
    features = routes["features"]
    base = features[0]["properties"]
    rec, alt = decided_index(routes, "recommended"), decided_index(routes, "alternative")
    cards = []
    for i, f in enumerate(features):
        p = f["properties"]
        color, baseline = route_color(i, p), p["role"] == "baseline"
        risk_text, risk_cls, reason = route_risk(p, routes)
        badges = f'<span class="cra-badge {risk_cls}">{risk_text}</span>'
        if i == rec:
            badges = '<span class="cra-badge reco">Recommended</span>' + badges
        elif i == alt:
            badges = '<span class="cra-badge alt">Alternative</span>' + badges
        if baseline:
            deltas = '<span class="ref">Reference route (normal conditions)</span>'
        else:
            deltas = "".join([
                _delta(p["distance_nm"] - base["distance_nm"], f"{p['distance_nm'] - base['distance_nm']:+,} nm"),
                _delta(p["sea_days"] - base["sea_days"], f"{p['sea_days'] - base['sea_days']:+.1f} d"),
                _delta(p["total_cost_usd"] - base["total_cost_usd"],
                       signed_money(p["total_cost_usd"] - base["total_cost_usd"])),
            ])
        classes = "cra-card" + (" baseline" if baseline else "") + (" recommended" if i == rec else "")
        cards.append(f"""
<div class="{classes}" style="--route:{color}">
  <div class="cra-card-top">
    <span class="cra-route-tag"><span class="cra-swatch{' dashed' if baseline else ''}"></span>{route_tag(i, p)}</span>
    <span class="cra-badges">{badges}</span>
  </div>
  <div class="cra-card-name">{html.escape(route_name(p))}</div>
  <div class="cra-cost">
    <div class="cra-metric-label">Est. voyage cost</div><div class="cra-metric-value">{money(p['total_cost_usd'])}</div>
  </div>
  <div class="cra-metrics">
    <div><div class="cra-metric-label">Distance</div><div class="cra-metric-value">{p['distance_nm']:,} nm</div></div>
    <div><div class="cra-metric-label">Transit</div><div class="cra-metric-value">{p['sea_days']:.1f} d</div></div>
  </div>
  <div class="cra-deltas">{deltas}</div>
  {f'<div class="cra-reason">{html.escape(reason)}</div>' if reason else ''}
</div>""")
    n = len(cards)
    rationale = routes.get("decision", {}).get("rationale")
    note = f"<b>Agent's decision:</b> {html.escape(rationale)}" if rationale else \
        "The agent compared these routes but did not submit a recommendation."
    st.html(f'<div class="cra-cards n{min(n, 4)}">' + "".join(cards) + "</div>"
            f'<div class="cra-note">{note}</div>')


def route_table(features) -> pd.DataFrame:
    base = features[0]["properties"]
    return pd.DataFrame([{
        "Route": p["label"],
        "Distance (nm)": f"{p['distance_nm']:,}",
        "Sea days": p["sea_days"],
        "Total cost": money(p["total_cost_usd"]),
        "Extra vs baseline": "—" if p["role"] == "baseline" else
            f"{p['distance_nm'] - base['distance_nm']:+,} nm, "
            f"{p['sea_days'] - base['sea_days']:+.1f} d, "
            f"{signed_money(p['total_cost_usd'] - base['total_cost_usd'])}",
    } for p in (f["properties"] for f in features)])
