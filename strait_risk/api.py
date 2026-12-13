"""Public API: data-based risk state of a strait, for the agent and any other code.

    from strait_risk import assess, assess_many, weekly_table
    assess("hormuz")                 # JSON-serialisable dict for the latest week
    assess_many(["suez", "red sea"]) # several at once
    weekly_table("Suez Canal")       # full weekly history as a DataFrame

The model is fitted on first use (downloads about 9 x 2,900 daily rows, cached a
day under .cache/strait_risk/) and kept in memory; it refits once the data is
more than a day old. Safe to call from several threads at once.
"""

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import baseline, data, features
from .hmm import STATES, DiagGaussianHMM

SEVERITY = np.array([0, 50, 100])  # risk index = probability-weighted severity, 0-100
MAX_AGE_HOURS = 24
HORIZONS = (4, 8, 13)
TREND_WEEKS = 4
WARNING_EVIDENCE = 1.0  # built-up log-odds; above it in about 2% of calm strait-weeks (0.5% at the 8 main straits)
MIN_EXPECTED_FOR_SHARE = 1.0  # transits/day; below this a % of normal is not reported
# What each state means, fixed in advance rather than fitted: total traffic as a
# share of normal for the season. Fitting them gave a "Closed" state that only
# existed because of the 2026 Hormuz closure (fitted to 2025 it sat at 60%).
STATE_SHARE = (1.0, 0.5, 0.1)
TRANS_FLOOR = 0.001  # least weekly probability of any state change (Reduced -> Closed was ~0)
SOURCE = "IMF PortWatch Daily_Chokepoints_Data (AIS); 3-state HMM fitted on 8 busy straits since 2019"
METHOD_NOTES = [
    "Data-based nowcast: weekly averages, so it lags real events by about 1-2 weeks "
    "(PortWatch delay plus weekly aggregation), and gradual drops take longer to flag. "
    "Recent news can be ahead of it. 'Normal' traffic is the strait's own recent calm "
    "traffic for the season, held at its pre-disruption level while the strait is disrupted.",
    "Durations and outlooks assume memoryless regimes and rest on few past episodes: rough.",
]


def state_bands(model):
    """The traffic bands of the states, read from the fitted model."""
    lo, hi = np.exp(model.cutoffs()) * 100  # Normal/Reduced and Reduced/Closed cut-offs
    return (f"States are bands of total traffic vs normal for the season: Normal above about "
            f"{lo:.0f}%, Reduced {hi:.0f}-{lo:.0f}%, Closed below {hi:.0f}% (centred on "
            + ", ".join(f"{100 * s:.0f}%" for s in STATE_SHARE)
            + "). States persist, so one week across a cut-off may not change the state yet.")


TREND_NOTE = ("trend: the last 4 weeks, oldest first, as % of normal by ship type; this_week_alone gives "
              "the state probabilities from the latest week's traffic only, without the model's memory of "
              "earlier weeks: it reacts at once but is noisy. early_warning: evidence built up over recent "
              f"weeks that traffic is moving toward the next-worse state ('toward'), in log-odds, 0 = none; "
              f"warning is true above {WARNING_EVIDENCE:g}, which happens in about 2% of calm weeks. Both can "
              "show a change before the state does.")


def method_notes(model):
    return [METHOD_NOTES[0], state_bands(model), METHOD_NOTES[1], TREND_NOTE]

_lock = threading.Lock()
_cache = {}  # model, weeks (by strait name), fitted_at


# --- pipeline ------------------------------------------------------------------
def load(names, refresh=False):
    """Daily PortWatch tables for the given chokepoint names."""
    age = 0 if refresh else MAX_AGE_HOURS
    with ThreadPoolExecutor(max_workers=8) as pool:
        return dict(zip(names, pool.map(lambda n: data.load(data.CHOKEPOINTS[n], max_age_hours=age), names)))


def build(names, refresh=False):
    """Weekly feature tables on the fixed 2019-23 baseline (no learned calm weeks)."""
    return {n: features.weekly(features.daily(df)) for n, df in load(names, refresh).items()}


def annotate(model, w):
    """Add filtered state probabilities, state, risk index and run length to a weekly table."""
    post, prior = model.filter(w[features.FEATURES].to_numpy())
    for k, s in enumerate(STATES):
        w["P_" + s] = post[:, k]
        w["prior_" + s] = prior[:, k]
    w["hmm_state"] = [STATES[k] for k in post.argmax(1)]
    w["risk"] = post @ SEVERITY
    run = (w["hmm_state"] != w["hmm_state"].shift()).cumsum()
    w["weeks_in_state"] = w.groupby(run).cumcount() + 1
    # This week's traffic alone, without the model's memory: reacts at once, but noisy.
    lp = model.log_emission_parts(w[features.FEATURES].to_numpy()).sum(-1)
    alone = np.exp(lp - lp.max(1, keepdims=True))
    alone /= alone.sum(1, keepdims=True)
    for k, s in enumerate(STATES):
        w["alone_" + s] = alone[:, k]
    # Built-up evidence (a CUSUM of weekly log-likelihood ratios) that traffic is
    # moving toward the next-worse state: grows while weeks look worse, decays to 0.
    for k in (1, 2):
        w["evidence_" + STATES[k]] = _cusum(lp[:, k] - lp[:, k - 1])
    return w


def _cusum(llr):
    out, s = np.zeros(len(llr)), 0.0
    for t, x in enumerate(llr):
        s = max(0.0, s + x)
        out[t] = s
    return out


def fit(weeks):
    """Fit the pooled HMM on the training straits (seeded from the Stage 1 bands)."""
    names = [n for n in data.POOL if n in weeks]
    seqs = [weeks[n][features.FEATURES].to_numpy() for n in names]
    labels = [weeks[n]["rule_state"].map({s: i for i, s in enumerate(STATES)}).to_numpy() for n in names]
    model = DiagGaussianHMM(tied=(0,), trans_floor=TRANS_FLOOR,
                            fixed_means=np.log(STATE_SHARE)[:, None]).fit(seqs, labels)
    for n in weeks:
        annotate(model, weeks[n])
    return model


def _learn(raw, model=None, saved=None):
    """Alternate between calm weeks and normal traffic until the calm weeks stop
    changing (see strait_risk.baseline). With model None the pooled HMM is refitted
    every round on the training straits in raw; otherwise it is kept fixed (to
    score a strait outside the pool). Starts from the saved calm weeks if any.
    Returns (model, weekly tables, calm weeks of the learned straits, rounds)."""
    pooled = model is None
    saved = baseline.load_saved() if saved is None else saved
    learned = [n for n in raw if not baseline.fixed_baseline(n, raw[n])[0]]
    used = {n: saved.get(n) for n in learned}
    for rounds in range(1, baseline.MAX_ROUNDS + 1):
        weeks = {n: baseline.weekly(n, df, None if used.get(n) is None else baseline.to_days(used[n], df.index))
                 for n, df in raw.items()}
        if pooled:
            model = fit(weeks)
        else:
            for w in weeks.values():
                annotate(model, w)
        calm = {n: baseline.calm_weeks(weeks[n]) for n in learned}
        if all(baseline.same(calm[n], used[n]) for n in learned):
            break
        used = calm
    return model, weeks, calm, rounds


def get_model(refresh=False):
    """(model, weekly tables) — fitted once, refitted when older than MAX_AGE_HOURS."""
    with _lock:
        stale = not _cache or time.time() - _cache["fitted_at"] > MAX_AGE_HOURS * 3600
        if refresh or stale:
            raw = load(list(data.POOL) + list(data.DIVERSION), refresh)
            model, weeks, calm, rounds = _learn(raw)
            baseline.save(calm)
            _cache.update(model=model, weeks=weeks, fitted_at=time.time(), rounds=rounds)
        return _cache["model"], _cache["weeks"]


def weekly_table(chokepoint, refresh=False):
    """Annotated weekly history for any PortWatch chokepoint. Straits outside the
    training pool are scored with the pooled model's states."""
    name = data.resolve(chokepoint)
    if name is None:
        raise KeyError(f"Unknown chokepoint '{chokepoint}'. Known: {list(data.CHOKEPOINTS)}")
    model, weeks = get_model(refresh)
    with _lock:
        if name not in weeks:
            _, w, calm, _ = _learn(load([name]), model=model)
            baseline.save(calm)
            weeks[name] = w[name]
        return weeks[name]


# --- assessment ----------------------------------------------------------------
def _mix_phrase(last):
    """Which ship types are missing, from the actual counts (not a model input)."""
    if min(last.exp_container, last.exp_tanker) < MIN_EXPECTED_FOR_SHARE:
        return "too few containers or tankers normally to compare ship types"
    c, t = last.obs_container / last.exp_container, last.obs_tanker / last.exp_tanker
    (lo_name, lo), (hi_name, hi) = sorted([("containers", c), ("tankers", t)], key=lambda x: x[1])
    if lo >= 1:
        how = "both at or above normal"
    elif hi - lo < 0.15:
        how = "both down about equally"
    elif hi >= 1:
        how = f"{lo_name} down, {hi_name} not"
    else:
        how = f"{lo_name} down more"
    return f"containers at {100 * c:.0f}% and tankers at {100 * t:.0f}% of normal ({how})"


def assess(chokepoint, history_weeks=52):
    """Risk state of one chokepoint for its latest complete week, as a JSON-serialisable dict."""
    name = data.resolve(chokepoint)
    if name is None:
        return {"error": f"Unknown chokepoint '{chokepoint}'. Known: {list(data.CHOKEPOINTS)}"}
    try:
        w = weekly_table(name)
    except Exception as e:  # network or data problem: report it, don't crash the caller
        return {"error": f"Could not assess {name}: {type(e).__name__}: {e}"}
    if w.empty:
        return {"error": f"No usable PortWatch data for {name}"}
    model, _ = get_model()
    last = w.iloc[-1]
    p = np.array([last["P_" + s] for s in STATES])
    k = int(p.argmax())
    state = STATES[k]

    # Explanation: log-odds of the current state against the runner-up, the
    # comparison that decided it.
    other = STATES[int(np.argsort(p)[-2])]
    prior = np.array([last["prior_" + s] for s in STATES])
    memory, parts = model.explain(w[features.FEATURES].to_numpy()[-1], prior, a=state, b=other)
    terms = dict(zip(features.FEATURES, parts))
    # A share of a near-zero normal is meaningless (and was a division by zero or a
    # format error on None): give the counts instead.
    share = 100 * last.obs_total / last.exp_total if last.exp_total >= MIN_EXPECTED_FOR_SHARE else None
    traffic = (f"traffic at {share:.0f}% of normal for this time of year" if share is not None else
               f"traffic {last.obs_total:.1f} transits/day, where under {MIN_EXPECTED_FOR_SHARE:g}/day "
               f"is normal for this time of year")
    summary = (f"{state}: {traffic}; {_mix_phrase(last)}; "
               f"in this state for {int(last.weeks_in_state)} week(s).")

    notes = method_notes(model)
    if name not in data.POOL:
        notes.append("This strait is not in the model's training pool; its state uses the pooled "
                     "states and is indicative only.")
    if name in data.DIVERSION:
        notes.append("The Cape of Good Hope gains traffic when the Red Sea is avoided: above-normal "
                     "traffic here signals diversion, not risk.")
    if baseline.uses_fixed(name):
        notes.append("Normal traffic here is the 2019-23 seasonal average, not recent traffic.")
    if last.exp_total < 20:
        notes.append("Low normal traffic at this strait: weekly figures are noisy.")

    tail = w.iloc[-history_weeks:]
    recent = w.iloc[-TREND_WEEKS:]

    def pct(obs, exp):
        return [None if e < MIN_EXPECTED_FOR_SHARE else round(100 * o / e) for o, e in zip(obs, exp)]

    nxt = STATES[k + 1] if k + 1 < len(STATES) else None
    ev = None if nxt is None else round(float(last["evidence_" + nxt]), 1)
    return {
        "chokepoint": name,
        "week_ending": str(last.name.date()),
        "data_through": w.attrs.get("data_through"),
        "state": state,
        "probabilities": {s: round(float(x), 3) for s, x in zip(STATES, p)},
        "risk_index": round(float(last.risk)),
        "risk_index_scale": "0-100: probability-weighted, Normal = 0, Reduced = 50, Closed = 100",
        "weeks_in_state": int(last.weeks_in_state),
        "summary": summary,
        "traffic_per_day": {
            "total": round(float(last.obs_total), 1), "total_expected": round(float(last.exp_total), 1),
            "total_share_of_normal_pct": None if share is None else round(share),
            "container": round(float(last.obs_container), 1),
            "container_expected": round(float(last.exp_container), 1),
            "tanker": round(float(last.obs_tanker), 1), "tanker_expected": round(float(last.exp_tanker), 1),
        },
        "ship_mix": _mix_phrase(last),
        "trend": {
            "weeks": [str(d.date()) for d in recent.index],
            "traffic_pct": pct(recent.obs_total, recent.exp_total),
            "containers_pct": pct(recent.obs_container, recent.exp_container),
            "tankers_pct": pct(recent.obs_tanker, recent.exp_tanker),
            "risk_index": [round(float(x)) for x in recent.risk],
            "this_week_alone": {s: round(float(last["alone_" + s]), 2) for s in STATES},
        },
        "early_warning": {
            "toward": nxt,
            "evidence": ev,
            "warning": None if ev is None else ev > WARNING_EVIDENCE,
        },
        "outlook": {
            "meaning": f"chance the strait is {state} h weeks from now (it may leave and return "
                       f"in between); from the fitted weekly transition rates",
            **{f"P_{state.lower()}_at_week_{h}": round(float((p @ np.linalg.matrix_power(model.A, h))[k]), 2)
               for h in HORIZONS},
            **({f"P_closed_at_week_{HORIZONS[-1]}": round(float(
                (p @ np.linalg.matrix_power(model.A, HORIZONS[-1]))[STATES.index("Closed")]), 2)}
               if state != "Closed" else {}),
        },
        "typical_state_length_weeks": round(float(model.durations()[k])),
        "explanation": {
            "compares": f"{state} vs the runner-up {other} (log-odds; positive favours {state})",
            "total": round(float(memory + parts.sum()), 1),
            "memory_from_previous_weeks": round(float(memory), 1),
            "this_weeks_traffic_level": round(float(terms["level"]), 1),
        },
        "simple_rule": {"missing_traffic_pct": round(100 * float(last.D)), "band": last.rule_state,
                        "bands": "Normal < 15% missing, Reduced 15-40%, Closed > 40%"},
        "in_training_pool": name in data.POOL,
        "notes": notes,
        "source": SOURCE,
        "_series": {
            "week": [str(d.date()) for d in tail.index],
            "risk_index": [round(float(x)) for x in tail.risk],
            "total_per_day": [round(float(x), 1) for x in tail.obs_total],
            "expected_per_day": [round(float(x), 1) for x in tail.exp_total],
            "state": list(tail.hmm_state),
        },
    }


def assess_many(chokepoints, history_weeks=52):
    """{name: assessment} for several chokepoints (unknown names give an error entry)."""
    get_model()  # fit once before fanning out
    return {c: assess(c, history_weeks) for c in chokepoints}


def assess_all(history_weeks=52):
    """Assessments for every strait in the training pool plus the Cape diversion route."""
    return assess_many(list(data.POOL) + list(data.DIVERSION), history_weeks)
