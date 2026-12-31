"""Baseline comparison: the tool-using agent vs. the same LLM without tools.

Each scenario has reference facts computed deterministically from the project's own
tools (routing, cost model, PortWatch). Both modes answer the same question; we
score how many reference facts each answer states correctly, how many figures it
gives that no tool output backs, whether it cites sources, and time / LLM calls.

Run from the repo root (uses the SJTU API, ~60 requests, ~25 min with pacing):
    python -m eval.baseline_eval                 # all scenarios, both modes
    python -m eval.baseline_eval suez_closed     # selected scenarios
Writes eval/results/baseline_<timestamp>.json and .md.
"""
import datetime as dt
import json
import os
import pathlib
import re
import sys
import time

os.environ.setdefault("LIVE_FUEL_PRICE", "off")  # fixed fuel price, so runs stay comparable

from agent import tools
from agent.core import MODELS, run_agent
from app_chat import tool_tables_markdown

RESULTS_DIR = pathlib.Path(__file__).with_name("results")
MODEL = MODELS[0]
PAUSE_AFTER = {"tools": 35, "baseline": 8}  # seconds; the API allows 10 requests per minute


# ---------------------------------------------------------------- reference facts
def _routes(origin, destination, blocked=(), vessel="ulcv", **kw):
    r = tools.compare_routes(origin, destination, blocked_chokepoints=list(blocked), vessel_type=vessel, **kw)
    alts = r["alternatives"] if isinstance(r["alternatives"], list) else []
    return r, r["baseline_route"], min(alts, key=lambda a: a["cost_usd"]["total"]) if alts else None


def ref_route(origin, destination, blocked=(), vessel="ulcv", **kw):
    r, base, best = _routes(origin, destination, blocked, vessel, **kw)
    facts = {"baseline distance (nm)": (base["distance_nm"], 0.10)}
    if best:
        facts["best alternative distance (nm)"] = (best["distance_nm"], 0.10)
        facts["extra distance of best alternative (nm)"] = (best["extra_vs_baseline"]["distance_nm"], 0.15)
        facts["extra sea days of best alternative"] = (best["extra_vs_baseline"]["sea_days"], 0.20)
    return facts, [r]


def ref_single_route(origin, destination, vessel):
    """Nothing blocked: the baseline is the answer (distance, days, voyage cost)."""
    r, base, _ = _routes(origin, destination, vessel=vessel)
    return {"route distance (nm)": (base["distance_nm"], 0.10), "sea days": (base["sea_days"], 0.15),
            "voyage cost (USD)": (base["cost_usd"]["total"], 0.15)}, [r]


def ref_war_risk(origin, destination, chokepoint, vessel="ulcv"):
    """Pay the premium on the normal route, or take the cheapest route that avoids the chokepoint."""
    r, base, _ = _routes(origin, destination, vessel=vessel, war_risk_chokepoints=[chokepoint])
    avoiding = [a for a in r["alternatives"] if chokepoint not in a["chokepoints"]] \
        if isinstance(r["alternatives"], list) else []
    facts = {"baseline distance (nm)": (base["distance_nm"], 0.10),
             "war-risk insurance on the baseline (USD)": (base["cost_usd"]["war_risk_insurance"], 0.15)}
    if avoiding:
        alt = min(avoiding, key=lambda a: a["cost_usd"]["total"])
        facts["distance of the route avoiding it (nm)"] = (alt["distance_nm"], 0.10)
        facts["extra distance of that route (nm)"] = (alt["extra_vs_baseline"]["distance_nm"], 0.15)
    return facts, [r]


def ref_affected(chokepoint):
    r = tools.find_affected_routes(chokepoint)
    return {"hub links affected": (r["links_affected"], 0.0)} | (
        {"links cut off entirely": (r["links_cut"], 0.0)} if r["links_cut"] else {}), [r]


def ref_traffic(chokepoint, against):
    r = tools.get_chokepoint_traffic(chokepoint)
    if "error" in r:
        return {}, [r]
    n = r["daily_averages"]["n_total"]
    return {"recent transits per day": (n["recent_avg"], 0.10),
            f"change vs {against} (%)": (n[f"change_vs_{against}_pct"], 0.15)}, [r]


def ref_no_route(origin, destination, blocked):
    facts, results = ref_route(origin, destination, blocked)
    return facts, results


SCENARIOS = {
    "suez_closed": ("The Suez Canal is blocked. We ship containers from Shanghai to Rotterdam on a large "
                    "container ship. What are the options, and how much longer and more expensive are they?",
                    lambda: ref_route("Shanghai", "Rotterdam", ["Suez Canal"])),
    "red_sea_war_risk": ("Houthi attacks make Bab el-Mandeb high-risk but it is still open. For a large container "
                         "ship from Singapore to Rotterdam, is it cheaper to pay war-risk insurance or to go via "
                         "the Cape of Good Hope?",
                         lambda: ref_war_risk("Singapore", "Rotterdam", "Bab el-Mandeb Strait")),
    "hormuz_links": ("If the Strait of Hormuz closes, how many of the main port-to-port links are affected, and how "
                     "many are cut off completely?", lambda: ref_affected("Strait of Hormuz")),
    "panama_traffic": ("How many vessels per day currently transit the Panama Canal, and how does that compare "
                       "with a year ago?", lambda: ref_traffic("Panama Canal", "year_ago")),
    "suez_traffic_vs_2023": ("How much has daily traffic through the Suez Canal changed compared with 2023, before "
                             "the Red Sea crisis?", lambda: ref_traffic("Suez Canal", "2023")),
    "vlcc_gulf": ("A VLCC crude tanker sails from Ras Tanura to Rotterdam. Which route can it take, how long is it "
                  "and what does the voyage cost?", lambda: ref_single_route("Ras Tanura", "Rotterdam", "vlcc")),
    "malacca_closed": ("The Strait of Malacca is closed. What does that mean for a large container ship from "
                       "Shanghai to Jebel Ali?", lambda: ref_route("Shanghai", "Jebel Ali", ["Malacca Strait"])),
    "panama_closed": ("The Panama Canal is closed by drought. A 4,500 TEU Panamax container ship must go from "
                      "Shanghai to New York. What are the alternatives?",
                      lambda: ref_route("Shanghai", "New York", ["Panama Canal"], vessel="panamax_box")),
    "bosporus_closed": ("The Bosporus is closed. Can a container ship still sail from Constanta to Piraeus?",
                        lambda: ref_no_route("Constanta", "Piraeus", ["Bosporus Strait"])),
    "bulk_sydney_hamburg": ("Bab el-Mandeb is closed. Compare routes from Sydney to Hamburg for a capesize bulk "
                            "carrier.", lambda: ref_route("Sydney, Australia", "Hamburg", ["Bab el-Mandeb Strait"],
                                                          vessel="capesize")),
}
NO_ROUTE_WORDS = ("no feasible", "no alternative", "cut off", "no sea route", "not possible", "cannot", "no route")


# ---------------------------------------------------------------- scoring
NUM = re.compile(r"(?<![\w.])[-+−]?\$?\d[\d,]*(?:\.\d+)?\s*(?:M\b|million|k\b|bn|billion)?", re.I)


def numbers_in(text):
    out = []
    for m in NUM.finditer(text):
        raw = m.group(0).strip()
        s = raw.replace("$", "").replace(",", "").replace("−", "-").replace("+", "").strip()
        mult = 1.0
        for suffix, factor in (("billion", 1e9), ("bn", 1e9), ("million", 1e6), ("m", 1e6), ("k", 1e3)):
            if s.lower().endswith(suffix):
                mult, s = factor, s[: -len(suffix)].strip()
                break
        try:
            out.append((raw, abs(float(s) * mult)))
        except ValueError:
            pass
    return out


# "reason" and "rationale" are the agent's own words (decide_route), so they can't back its figures.
def numeric_values(obj, skip=("_geometry", "_series", "_all_affected", "_items", "path", "reason", "rationale")):
    vals = []
    if isinstance(obj, bool):
        return vals
    if isinstance(obj, (int, float)):
        vals.append(abs(float(obj)))
        if 0 < abs(obj) <= 1:  # a share such as 0.94, quoted as 94 %
            vals.append(abs(float(obj)) * 100)
    elif isinstance(obj, str):  # figures inside text, e.g. "ulcv: Ultra-large container ship (20,000 TEU)"
        vals += [v for _, v in numbers_in(obj)]
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k not in skip:
                vals += numeric_values(v)
    elif isinstance(obj, list):
        for v in obj:
            vals += numeric_values(v)
    return vals


def close(a, b, tol):
    return abs(a - b) <= max(tol * abs(b), 0.051)  # 0.051 lets "7.7 days" match 7.65


UNIT_PATTERNS = {  # unit implied by the fact's name -> text that must follow the number (or head its column)
    "nm": r"nm\b|nautical|n\.\s?m\.",
    "days": r"days?\b|\bd\b",
    "usd": r"usd|us\$|dollar",
    "pct": r"%|per ?cent",
    "links": r"links?\b",
    "per_day": r"per day|/day|a day|daily|transits|vessels",
}


def fact_unit(name):
    n = name.lower()
    for unit, key in (("nm", "(nm)"), ("usd", "(usd)"), ("pct", "(%)"), ("per_day", "per day"),
                      ("links", "links"), ("days", "days")):
        if key in n:
            return unit
    return None


def numbers_with_context(text):
    """(raw, value, context) per number; context = the text right after it, plus the column
    header when the number sits in a markdown table cell."""
    lines, out = text.splitlines(), []
    header = None
    for line in lines:
        cells = [c.strip() for c in line.strip().strip("|").split("|")] if line.strip().startswith("|") else None
        if cells is None:
            header = None
        elif header is None:
            header = cells
        for m in NUM.finditer(line):
            raw = m.group(0).strip()
            parsed = numbers_in(raw)
            if not parsed:
                continue
            ctx = line[m.end():m.end() + 30]
            if cells is not None and header is not None and cells is not header:
                col = line[:m.start()].count("|") - (1 if line.strip().startswith("|") else 0)
                if 0 <= col < len(header):
                    ctx += " " + header[col]
            if "$" in raw:
                ctx += " usd"
            out.append((raw, parsed[0][1], ctx.lower()))
    return out


def stated(fact_name, ref, tol, nums):
    unit = fact_unit(fact_name)
    pattern = UNIT_PATTERNS.get(unit)
    return any(close(v, abs(ref), tol) and (pattern is None or re.search(pattern, ctx))
               for _, v, ctx in nums)


def score(answer, facts, pool, scenario):
    nums = numbers_in(answer)
    with_ctx = numbers_with_context(answer)
    hits = {name: stated(name, ref, tol, with_ctx) for name, (ref, tol) in facts.items()}
    if scenario == "bosporus_closed":
        hits["says there is no alternative route"] = any(w in answer.lower() for w in NO_ROUTE_WORDS)
    big = [(raw, v) for raw, v in nums if v >= 10 and not 1990 <= v <= 2035]  # skip small counts and years
    unbacked = sorted({raw for raw, v in big if not any(close(v, p, 0.03) for p in pool if p)})
    sources = any(w in answer.lower() for w in ("portwatch", "searoute", "gcaptain", "reuters", "news", "cost model"))
    return hits, unbacked, len(big), sources


# ---------------------------------------------------------------- run
def run_mode(question, mode):
    t0 = time.time()
    try:
        r = run_agent([{"role": "user", "content": question}], model=MODEL, use_tools=(mode == "tools"))
        return {"answer": r["answer"], "trace": r["trace"], "usage": r["usage"], "seconds": round(time.time() - t0, 1)}
    except Exception as e:  # keep going; the failure is part of the result
        return {"error": f"{type(e).__name__}: {e}", "seconds": round(time.time() - t0, 1)}


def main(selected):
    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M")
    rows = []
    for name, (question, reference) in SCENARIOS.items():
        if selected and name not in selected:
            continue
        try:
            facts, ref_results = reference()
        except Exception as e:  # e.g. PortWatch unreachable: skip the scenario, don't lose the run
            print(f"[{name}] skipped, reference facts unavailable: {type(e).__name__}", flush=True)
            continue
        ref_pool = numeric_values(ref_results)
        for mode in ("tools", "baseline"):
            out = run_mode(question, mode)
            if "error" in out:  # one retry after a pause (API timeouts happen)
                time.sleep(30)
                out = run_mode(question, mode)
            row = {"scenario": name, "mode": mode, "question": question, "seconds": out["seconds"],
                   "facts": {k: v[0] for k, v in facts.items()}}
            if "error" in out:
                row["error"] = out["error"]
            else:
                tool_events = [e for e in out["trace"] if e["type"] == "tool"]
                trace_pool = numeric_values([e["result"] for e in tool_events])
                hits, unbacked, n_figures, sources = score(out["answer"], facts, ref_pool + trace_pool, name)
                if mode == "tools":  # the user also gets the app's tables (and the export): score them too
                    row["fact_hits_answer_only"] = hits
                    full = out["answer"] + "\n\n" + "\n".join(tool_tables_markdown(tool_events))
                    hits = score(full, facts, ref_pool + trace_pool, name)[0]
                row.update(answer=out["answer"], llm_calls=out["usage"]["llm_calls"],
                           tokens=out["usage"]["prompt_tokens"] + out["usage"]["completion_tokens"],
                           tools_used=[e["name"] for e in out["trace"] if e["type"] == "tool"],
                           fact_hits=hits, figures=n_figures, unbacked_figures=unbacked, cites_sources=sources)
            rows.append(row)
            if "error" in row:
                status = row["error"]
            else:
                status = (f"{sum(row['fact_hits'].values())}/{len(row['fact_hits'])} facts, "
                          f"{len(row['unbacked_figures'])}/{row['figures']} unbacked, {row['seconds']}s")
            print(f"[{name} / {mode}] {status}", flush=True)
            (RESULTS_DIR / f"baseline_{stamp}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1),
                                                               encoding="utf-8")
            time.sleep(PAUSE_AFTER[mode])
    (RESULTS_DIR / f"baseline_{stamp}.md").write_text(summary(rows, stamp), encoding="utf-8")
    print(f"written: eval/results/baseline_{stamp}.md")


def summary(rows, stamp):
    def agg(mode):
        rs = [r for r in rows if r["mode"] == mode and "error" not in r]
        hits = sum(sum(r["fact_hits"].values()) for r in rs)
        total = sum(len(r["fact_hits"]) for r in rs)
        figs = sum(r["figures"] for r in rs)
        unb = sum(len(r["unbacked_figures"]) for r in rs)
        own = [r.get("fact_hits_answer_only", r["fact_hits"]) for r in rs]
        own_hits = sum(sum(h.values()) for h in own)
        return {"runs": len(rs), "errors": sum(1 for r in rows if r["mode"] == mode and "error" in r),
                "facts": f"{hits}/{total} ({100 * hits / total:.0f} %)" if total else "-",
                "facts_text": f"{own_hits}/{total} ({100 * own_hits / total:.0f} %)" if total else "-",
                "unbacked": f"{unb}/{figs} ({100 * unb / figs:.0f} %)" if figs else "-",
                "sources": f"{sum(r['cites_sources'] for r in rs)}/{len(rs)}",
                "seconds": f"{sum(r['seconds'] for r in rs) / len(rs):.0f}" if rs else "-",
                "calls": f"{sum(r['llm_calls'] for r in rs) / len(rs):.1f}" if rs else "-"}

    a, b = agg("tools"), agg("baseline")
    lines = [f"# Baseline comparison ({stamp})", "",
             f"Model `{MODEL}` with tools (agent) vs. the same model without tools (plain LLM, baseline prompt).",
             "Reference facts come from the project's tools (routing, cost model, IMF PortWatch); a fact counts "
             "when the answer states it within the tolerance shown in the JSON (10-20 %).", "",
             "| Metric | Agent (tools) | Baseline (no tools) |", "|---|---|---|",
             f"| Reference facts stated correctly (answer + tables shown and exported) | {a['facts']} | {b['facts']} |",
             f"| Reference facts in the answer text alone | {a['facts_text']} | {b['facts_text']} |",
             f"| Figures not backed by any tool output | {a['unbacked']} | {b['unbacked']} |",
             f"| Answers citing a data source | {a['sources']} | {b['sources']} |",
             f"| Mean time per answer (s) | {a['seconds']} | {b['seconds']} |",
             f"| Mean LLM calls per answer | {a['calls']} | {b['calls']} |",
             f"| Failed runs (after one retry) | {a['errors']} | {b['errors']} |", "",
             "## Per scenario", "", "| Scenario | Facts (agent) | Facts (baseline) | Unbacked figures (agent) | "
             "Unbacked figures (baseline) |", "|---|---|---|---|---|"]
    for name in dict.fromkeys(r["scenario"] for r in rows):
        cell = {}
        for mode in ("tools", "baseline"):
            r = next((x for x in rows if x["scenario"] == name and x["mode"] == mode), None)
            if r is None or "error" in r:
                cell[mode] = ("error", "error")
            else:
                cell[mode] = (f"{sum(r['fact_hits'].values())}/{len(r['fact_hits'])}",
                              f"{len(r['unbacked_figures'])}/{r['figures']}")
        lines.append(f"| {name} | {cell['tools'][0]} | {cell['baseline'][0]} | {cell['tools'][1]} | {cell['baseline'][1]} |")
    return "\n".join(lines) + "\n"


def rescore(path):
    """Score saved answers again (e.g. after changing the scoring) without calling the API."""
    path = pathlib.Path(path)
    rows = json.loads(path.read_text(encoding="utf-8"))
    refs = {}
    for r in rows:
        if "error" in r:
            continue
        if r["scenario"] not in refs:
            facts, ref_results = SCENARIOS[r["scenario"]][1]()
            refs[r["scenario"]] = (facts, numeric_values(ref_results))
        facts, ref_pool = refs[r["scenario"]]
        # Only the fact hits are recomputed: the tool outputs behind the "unbacked figures" count
        # aren't stored, so that metric keeps its value from the original run.
        hits, _, _, sources = score(r["answer"], facts, ref_pool, r["scenario"])
        r.update(fact_hits=hits, cites_sources=sources)
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    stamp = path.stem.removeprefix("baseline_")
    path.with_suffix(".md").write_text(summary(rows, stamp), encoding="utf-8")
    print(f"rescored: {path.with_suffix('.md')}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--rescore"]:
        rescore(sys.argv[2])
    else:
        main(set(sys.argv[1:]))
