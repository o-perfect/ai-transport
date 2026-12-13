"""Compare HMM set-ups for the strait model on every check we have (episodes, false
alarms, label vs traffic contradictions, refits without Hormuz 2026, leave one strait out).

    python -m eval.strait_risk_variants

Writes per-week states to .cache/strait_risk/compare_states.csv."""
import pathlib
import sys

import numpy as np
import pandas as pd

from strait_risk import data, features
from strait_risk.api import build
from strait_risk.hmm import STATES, DiagGaussianHMM
from strait_risk.__main__ import EVENTS

OUT = pathlib.Path(__file__).resolve().parent.parent / ".cache" / "strait_risk"
LEVEL_CAP = 0.3  # the first model capped its input at about +35%

# Defined in advance, not fitted: Normal = normal traffic, Reduced = half, Closed = a tenth.
DEFINED = np.log([[1.0], [0.5], [0.1]])
# name: (features, tied feature idx, transition floor, cap level?, fixed means)
VARIANTS = {
    "V0 PR model":            (["level", "gap"], (), 0.0, True, None),
    "V1 level, tied, fl.005": (["level"], (0,), 0.005, False, None),
    "V1b level, tied, fl.001": (["level"], (0,), 0.001, False, None),
    "V4 defined means, fl.001 (chosen)": (["level"], (0,), 0.001, False, DEFINED),
    "V4b defined means, fl.005": (["level"], (0,), 0.005, False, DEFINED),
}

names = list(data.CHOKEPOINTS)
base = build(names)
for w in base.values():
    w["level_raw"] = np.log(1 - w["D"])          # uncapped weekly level


def table(w, cap):
    w = w.copy()
    w["level"] = w["level_raw"].clip(upper=LEVEL_CAP) if cap else w["level_raw"]
    return w


def fit(feats, tied, floor, cap, fixed, pool=data.POOL, end=None):
    ws = {n: table(base[n], cap) for n in pool}
    if end is not None:
        ws = {n: w[w.index <= end] for n, w in ws.items()}
    seqs = [ws[n][feats].to_numpy() for n in pool]
    labels = [ws[n]["rule_state"].map({s: i for i, s in enumerate(STATES)}).to_numpy() for n in pool]
    return DiagGaussianHMM(tied=tied, trans_floor=floor, fixed_means=fixed).fit(seqs, labels)


def annotate(model, feats, cap):
    out = {}
    for n in names:
        w = table(base[n], cap)
        post, prior = model.filter(w[feats].to_numpy())
        w["state"] = [STATES[k] for k in post.argmax(1)]
        w["pmax"] = post.max(1)
        w["risk"] = post @ np.array([0, 50, 100])
        # emission-only state: what this week's numbers alone say (no memory)
        w["state_now"] = [STATES[k] for k in model.log_emission_parts(w[feats].to_numpy()).sum(-1).argmax(1)]
        out[n] = w
    return out


def share(w):
    return np.exp(w["level_raw"])


def section(title):
    print(f"\n{'=' * 100}\n{title}\n{'=' * 100}")


models, results = {}, {}
for v, (feats, tied, floor, cap, fixed) in VARIANTS.items():
    models[v] = fit(feats, tied, floor, cap, fixed)
    results[v] = annotate(models[v], feats, cap)

section("1. FITTED STATES: traffic as share of normal (exp of mean level), sd of level, gap mean; durations")
for v, m in models.items():
    feats = VARIANTS[v][0]
    print(f"\n{v}  ({m.iterations} EM iterations)")
    for k, s in enumerate(STATES):
        extra = f"  gap {m.means[k, 1]:+.2f} (sd {np.sqrt(m.vars[k, 1]):.2f})" if len(feats) > 1 else ""
        print(f"  {s:<8} traffic {np.exp(m.means[k, 0]):6.0%}  level sd {np.sqrt(m.vars[k, 0]):.2f}{extra}"
              f"  avg length {m.durations()[k]:5.0f} wk")
    print("  transitions/week:  " + "   ".join(
        f"{a[0]}->{b[0]} {m.A[i, j]:.3f}" for i, a in enumerate(STATES) for j, b in enumerate(STATES) if i != j))

section("2. LEVEL CUT-OFFS (emission-only state over a grid of traffic shares; gap held at 0)")
grid = np.array([0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5, 1.75, 2.0, 3.0])
print(f"{'share of normal':<26}" + "".join(f"{g:>6.0%}" for g in grid))
for v, m in models.items():
    feats = VARIANTS[v][0]
    lv = np.log(grid)
    if VARIANTS[v][3]:
        lv = np.minimum(lv, LEVEL_CAP)
    X = np.column_stack([lv] + ([np.zeros_like(lv)] if len(feats) > 1 else []))
    st = m.log_emission_parts(X).sum(-1).argmax(1)
    print(f"{v:<26}" + "".join(f"{STATES[k][0]:>6}" for k in st))

section("3. VALIDATION EPISODES  (weeks N/R/C, first flag after start, max P of worst state)")
# EVENTS (strait_risk/__main__.py) already holds the Cape, Bosporus and Tsugaru checks.
EXTRA = [("COVID 2020", "Panama Canal", "2020-03-15", "2020-07-31", "Normal or mild Reduced")]
print(f"{'episode':<27}{'strait':<21}{'expected':<30}" + "".join(f"{v.split()[0]:>18}" for v in VARIANTS))
for label, strait, start, end, expect in EVENTS + EXTRA:
    cells = []
    for v in VARIANTS:
        w = results[v][strait]
        a = pd.Timestamp(start)
        b = pd.Timestamp(end) if end else w.index.max()
        seg = w[(w.index >= a) & (w.index <= b + pd.Timedelta(days=6))]
        flagged = seg.index[seg.state != "Normal"]
        first = f"+{(flagged[0] - a).days}d" if len(flagged) else "-"
        cells.append("/".join(str((seg.state == s).sum()) for s in STATES) + f" {first}")
    print(f"{label[:26]:<27}{strait[:20]:<21}{expect[:29]:<30}" + "".join(f"{c:>18}" for c in cells))

section("4. FALSE ALARMS in calm periods (share of strait-weeks not Normal)")
for v in VARIANTS:
    pool = pd.concat([results[v][n][features.calm_mask(results[v][n].index)] for n in data.POOL])
    other = pd.concat([results[v][n][features.calm_mask(results[v][n].index)]
                       for n in names if n not in data.POOL])
    print(f"{v:<26} training straits {np.mean(pool.state != 'Normal'):6.1%} of {len(pool)}   "
          f"other 20 straits {np.mean(other.state != 'Normal'):6.1%} of {len(other)}")

section("5. LABEL vs TRAFFIC CONTRADICTIONS, all 28 straits, all weeks")
print("  Closed with traffic >= 25% of normal | Reduced with traffic >= 100% | Normal with traffic < 50%"
      " | non-monotone this-week state (lower traffic, milder state, same strait-week gap 0 excluded)")
for v in VARIANTS:
    allw = pd.concat(results[v].values())
    sh = share(allw)
    c1 = ((allw.state == "Closed") & (sh >= 0.25)).sum()
    c2 = ((allw.state == "Reduced") & (sh >= 1.0)).sum()
    c3 = ((allw.state == "Normal") & (sh < 0.5)).sum()
    # monotonicity of the emission-only state in traffic level
    sev = allw.state_now.map({s: i for i, s in enumerate(STATES)})
    srt = sev.to_numpy()[np.argsort(allw.level_raw.to_numpy())]
    inv = int(np.sum(np.diff(srt) > 0))  # going up in traffic but more severe
    print(f"{v:<26} {c1:>5} {c2:>18} {c3:>18}      inversions in sorted order: {inv}")
    for n in ("Bosporus Strait", "Tsugaru Strait", "Magellan Strait", "Ombai Strait", "Strait of Hormuz"):
        pass

section("6. CURRENT STATE, every PortWatch chokepoint (latest week): state risk  [traffic share]")
print(f"{'strait':<22}{'share':>7}" + "".join(f"{v.split()[0]:>16}" for v in VARIANTS))
for n in names:
    sh = share(results["V0 PR model"][n].iloc[-1])
    row = "".join(f"{results[v][n].iloc[-1].state:>10} {results[v][n].iloc[-1].risk:>4.0f}" for v in VARIANTS)
    print(f"{n:<22}{sh:>7.0%}{'' :>1}{row}")

section("7. AGREEMENT with V0 over all strait-weeks (rows V0, columns variant)")
for v in list(VARIANTS)[1:]:
    a = pd.concat(results["V0 PR model"].values()).state
    b = pd.concat(results[v].values()).state
    print(f"\n{v}  (same state in {np.mean(a.to_numpy() == b.to_numpy()):.1%} of weeks)")
    print(pd.crosstab(a.to_numpy(), b.to_numpy(), rownames=["V0"], colnames=[v[:2]]).to_string())

section("8. ROBUSTNESS: refit on data only to 2025-12-31 (before Hormuz closure); then score 2026")
for v, (feats, tied, floor, cap, fixed) in VARIANTS.items():
    m = fit(feats, tied, floor, cap, fixed, end="2025-12-31")
    w = table(base["Strait of Hormuz"], cap)
    post, _ = m.filter(w[feats].to_numpy())
    st = np.array([STATES[k] for k in post.argmax(1)])
    seg = (w.index >= "2026-03-01")
    print(f"{v:<26} states at " + "/".join(f"{np.exp(x):.0%}" for x in m.means[:, 0]) + " of normal; "
          f"Hormuz since Mar 2026: " + "/".join(str((st[seg] == s).sum()) for s in STATES) + " N/R/C")

section("9. ROBUSTNESS: leave one training strait out of the fit, score it; weeks whose state changes")
for v, (feats, tied, floor, cap, fixed) in VARIANTS.items():
    changed, total = 0, 0
    for n in data.POOL:
        pool = {k: x for k, x in data.POOL.items() if k != n}
        m = fit(feats, tied, floor, cap, fixed, pool=pool)
        w = table(base[n], cap)
        st = np.array([STATES[k] for k in m.filter(w[feats].to_numpy())[0].argmax(1)])
        changed += int((st != results[v][n].state.to_numpy()).sum())
        total += len(st)
    print(f"{v:<26} {changed} of {total} weeks ({changed / total:.1%}) change state")

pd.concat({v: pd.concat({n: r[n][["state", "risk", "level_raw"]] for n in names}) for v, r in results.items()},
          names=["variant", "strait", "week"]).to_csv(OUT / "compare_states.csv")
print(f"\nPer-week states: {OUT / 'compare_states.csv'}")
