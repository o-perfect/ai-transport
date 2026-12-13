"""Compare ways of fitting "normal" traffic for the strait model.

    python -m eval.strait_baseline_variants           # all variants
    python -m eval.strait_baseline_variants B0 B6     # only these

B0  hand-picked calm windows, no trend (the model as in the PR)
B1  hand-picked calm windows + linear trend
B2  learned calm weeks + linear trend
B4  learned calm weeks + recent level that learns from every week (no safeguard)
B5  learned calm weeks; seasonal shape from a robust fit on all days; level = median
    of the last 365 calm days, so it freezes while a strait is disrupted
B6  as B5, but the Cape (it gains traffic from diversions) and straits with a
    normal below 20 transits/day keep the B0 baseline

(An earlier B3, a level over a one-year calendar window, let the level drift
during the Hormuz closure and was dropped.)

Learned calm weeks: start from a robust (biweight) fit on all days, run the HMM,
call a week calm if P(Normal) >= 0.9 and no non-Normal week lies within 4 weeks
either side, refit the baseline on those weeks, repeat until they stop changing.
No event dates are used. The HMM is the model in use (strait_risk.api.fit).
"""
import pickle
import sys
import time

import numpy as np
import pandas as pd

from strait_risk import api, data, features
from strait_risk.__main__ import EVENTS
from strait_risk.hmm import STATES

P_CALM, BUFFER_WEEKS, MAX_ROUNDS = 0.9, 4, 10
MIN_NORMAL_FOR_LEARNED = 20.0  # transits/day; below this a strait keeps the fixed baseline
NAMES = list(data.CHOKEPOINTS)
RAW = {n: data.load(data.CHOKEPOINTS[n]) for n in NAMES}
NORMAL = {n: features.weekly(features.daily(RAW[n])).exp_total.median() for n in NAMES}
FIXED = set(data.DIVERSION) | {n for n in NAMES if NORMAL[n] < MIN_NORMAL_FOR_LEARNED}

VARIANTS = {
    "B0 hand": dict(learned=False, trend=False, local=False),
    "B1 hand+trend": dict(learned=False, trend=True, local=False),
    "B2 learned+trend": dict(learned=True, trend=True, local=False),
    "B4 recent, no guard": dict(learned=True, trend=False, local=True, seasonal_all=True, guard=False),
    "B5 learned+recent": dict(learned=True, trend=False, local=True, seasonal_all=True),
    "B6 B5+fallbacks": dict(learned=True, trend=False, local=True, seasonal_all=True, fixed=True),
}


if sys.argv[1:]:
    VARIANTS = {v: o for v, o in VARIANTS.items() if v.split()[0] in sys.argv[1:]}


def week_end(index):
    return index + pd.to_timedelta((6 - index.dayofweek) % 7, unit="D")


def calm_weeks(w):
    """Weekly calm flags from an annotated weekly table."""
    full = pd.date_range(w.index.min(), w.index.max(), freq="W-SUN")
    bad = (w.hmm_state != "Normal").reindex(full, fill_value=False).astype(float)
    near = bad.rolling(2 * BUFFER_WEEKS + 1, center=True, min_periods=1).max() > 0
    ok = (w.P_Normal >= P_CALM).reindex(full, fill_value=False)
    return ok & ~near


def to_days(calm_w, index):
    return calm_w.reindex(week_end(index), fill_value=False).to_numpy()


def build(v, raw, calm_days):
    opts = VARIANTS[v]
    out = {}
    for n in NAMES:
        df = raw[n]
        if opts.get("fixed") and n in FIXED:
            day = features.daily(df)
        elif calm_days is None and opts["learned"]:  # first pass: robust fit on all days
            day = features.daily(df, calm=np.ones(len(df), bool), trend=True, robust=True)
        else:
            calm = None if calm_days is None else calm_days[n][:len(df)]
            level_calm = np.ones(len(df), bool) if opts.get("guard") is False else None
            day = features.daily(df, calm=calm, trend=opts["trend"], local=opts["local"], level_calm=level_calm,
                                 seasonal_all=opts.get("seasonal_all", False))
        out[n] = features.weekly(day)
    model = api.fit(out)
    return model, out


def run(v, raw=None, start=None):
    """Fit, then loop until the calm weeks stop changing. start: calm days to begin
    from (a warm start); default a robust fit on all days."""
    raw = raw or RAW
    t0, history = time.time(), []
    model, weeks = build(v, raw, start)
    if not VARIANTS[v]["learned"]:
        return model, weeks, None, history, time.time() - t0
    prev = None
    for r in range(MAX_ROUNDS):
        cw = {n: calm_weeks(weeks[n]) for n in NAMES}
        flat = pd.concat(cw)
        changed = None if prev is None else int((flat != prev.reindex(flat.index, fill_value=False)).sum())
        history.append((r, int(flat.sum()), changed))
        if changed == 0:
            break
        prev = flat
        model, weeks = build(v, raw, {n: to_days(cw[n], raw[n].index) for n in NAMES})
    return model, weeks, cw, history, time.time() - t0


def section(t):
    print(f"\n{'=' * 100}\n{t}\n{'=' * 100}")


runs = {v: run(v) for v in VARIANTS}
with open(data.CACHE / "baseline_runs.pkl", "wb") as f:
    pickle.dump({v: (r[1], r[2], r[3]) for v, r in runs.items()}, f)
print("Straits on the fixed baseline in B6:", ", ".join(sorted(FIXED)))
short = {v: v.split()[0] for v in VARIANTS}

section("1. CONVERGENCE of the learned calm weeks (round, calm strait-weeks, changed since last round)")
for v, (_, _, _, hist, secs) in runs.items():
    if hist:
        print(f"{v:<22} {secs:5.0f} s  " + "  ".join(f"r{r}: {n} ({'-' if c is None else c})" for r, n, c in hist))

section("2. HARD CHECK: share of crisis weeks marked calm (must be ~0)")
CRISES = [("Bab el-Mandeb Strait", "2024-01-01", None), ("Suez Canal", "2024-01-15", None),
          ("Strait of Hormuz", "2026-03-08", None), ("Suez Canal", "2021-03-21", "2021-03-28"),
          ("Panama Canal", "2023-11-01", "2024-06-30"), ("Bosporus Strait", "2026-07-01", None),
          ("Kerch Strait", "2022-03-01", None)]
for v, (_, _, cw, _, _) in runs.items():
    if cw is None:
        continue
    cells = []
    for s, a, b in CRISES:
        c = cw[s]
        seg = c[(c.index >= a) & (c.index <= (pd.Timestamp(b) if b else c.index.max()))]
        cells.append(f"{s.split()[0][:8]} {a[:7]} {seg.mean():.0%}")
    print(f"{v:<22} " + " | ".join(cells))

section("3. CALM COVERAGE: share of weeks calm, learned vs the hand-picked windows")
hand = {n: features.calm_mask(next(iter(runs.values()))[1][n].index) for n in NAMES}
print(f"{'strait':<22}{'hand':>6}" + "".join(f"{short[v]:>6}" for v in VARIANTS if runs[v][2] is not None))
for n in NAMES:
    print(f"{n:<22}{hand[n].mean():>6.0%}" + "".join(
        f"{runs[v][2][n].mean():>6.0%}" for v in VARIANTS if runs[v][2] is not None))

section("4. VALIDATION EPISODES (weeks N/R/C, first flag after start)")
EXTRA = [("COVID 2020", "Panama Canal", "2020-03-15", "2020-07-31", "Normal or mild Reduced")]
print(f"{'episode':<26}{'strait':<21}" + "".join(f"{short[v]:>17}" for v in VARIANTS))
for label, strait, start, end, _ in EVENTS + EXTRA:
    cells = []
    for v in VARIANTS:
        w = runs[v][1][strait]
        a = pd.Timestamp(start)
        b = pd.Timestamp(end) if end else w.index.max()
        seg = w[(w.index >= a) & (w.index <= b + pd.Timedelta(days=6))]
        fl = seg.index[seg.hmm_state != "Normal"]
        cells.append("/".join(str((seg.hmm_state == s).sum()) for s in STATES)
                     + (f" +{(fl[0] - a).days}d" if len(fl) else " -"))
    print(f"{label[:25]:<26}{strait[:20]:<21}" + "".join(f"{c:>17}" for c in cells))

section("5. FALSE ALARMS in the hand-picked calm windows (non-Normal share)")
for v in VARIANTS:
    w = runs[v][1]
    pool = pd.concat([w[n][features.calm_mask(w[n].index)] for n in data.POOL])
    oth = pd.concat([w[n][features.calm_mask(w[n].index)] for n in NAMES if n not in data.POOL])
    print(f"{v:<22} training straits {np.mean(pool.hmm_state != 'Normal'):5.1%}   "
          f"other straits {np.mean(oth.hmm_state != 'Normal'):5.1%}   "
          f"all weeks non-Normal {np.mean(pd.concat(w.values()).hmm_state != 'Normal'):5.1%}")

section("6. CURRENT WEEK: traffic as % of each variant's normal, and state")
print(f"{'strait':<22}" + "".join(f"{short[v]:>15}" for v in VARIANTS))
for n in NAMES:
    print(f"{n:<22}" + "".join(
        (f"{100 * runs[v][1][n].obs_total.iloc[-1] / runs[v][1][n].exp_total.iloc[-1]:>6.0f}% "
         if runs[v][1][n].exp_total.iloc[-1] >= 1 else f"{'<1/day':>7} ") +
        f"{runs[v][1][n].hmm_state.iloc[-1][:7]:>7}" for v in VARIANTS))

section("7. DOES NORMAL DRIFT DURING LONG CRISES? normal transits/day (mean over the period)")
PERIODS = [("2023-07-01", "2023-10-31"), ("2024-07-01", "2024-12-31"), ("2025-07-01", "2025-12-31"),
           ("2026-09-01", "2026-12-31")]
for n in ("Bab el-Mandeb Strait", "Suez Canal", "Strait of Hormuz", "Bosporus Strait", "Malacca Strait",
          "Cape of Good Hope"):
    print(n)
    for v in VARIANTS:
        w = runs[v][1][n]
        print(f"   {v:<22}" + "".join(f"{p[0][:7]}: {w.exp_total[(w.index >= p[0]) & (w.index <= p[1])].mean():6.1f}  "
                                      for p in PERIODS))

section("8. TREND SLOPES (B1, B2): fitted growth of total traffic, % per year")
for v in [v for v in ("B1 hand+trend", "B2 learned+trend") if v in runs]:
    w = runs[v][1]
    sl = {}
    for n in NAMES:
        e = np.log(w[n].exp_total + 0.5)
        yrs = (w[n].index - features.T0).days / 365.25
        sl[n] = 100 * (np.exp(np.polyfit(yrs, e, 1)[0]) - 1)
    print(f"{v:<22} " + "  ".join(f"{n.split()[0][:8]} {s:+.0f}" for n, s in sl.items()))

section("9. WARM START: converge on data to one week earlier, then add the last week")
for v in [v for v in VARIANTS if VARIANTS[v]["learned"]]:
    cut = {n: r.iloc[:-7] for n, r in RAW.items()}
    _, _, cw_old, hist_old, secs_old = run(v, raw=cut)
    start = {n: to_days(cw_old[n], RAW[n].index) for n in NAMES}
    _, w_new, _, hist, secs = run(v, start=start)
    full = runs[v][1]
    same = np.mean([(w_new[n].hmm_state == full[n].hmm_state).mean() for n in NAMES])
    print(f"{v:<22} cold start {secs_old:5.0f} s, {len(hist_old)} rounds | warm start {secs:4.0f} s, "
          f"{len(hist)} rounds, changes " + ", ".join("-" if c is None else str(c) for _, _, c in hist)
          + f" | states as in the cold fit: {same:.2%} of weeks")
