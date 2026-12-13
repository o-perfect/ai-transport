"""Case studies for the strait model: Suez, Bab el-Mandeb and Hormuz.

    python -m eval.strait_case_studies

1. Real-time replay: for each week of an event, refit everything (normal traffic,
   calm weeks, HMM) on data up to that week only, and record what the model would
   have said then. Nothing from later weeks is used. (PortWatch's few days of
   publication delay are not simulated.)
2. Full-history view: the same weeks as the model sees them today.
3. Leave one strait out: refit without a training strait, score it as unseen.

Numbers in docs/strait-openness-strategy.md come from this script.
"""
import numpy as np
import pandas as pd

from strait_risk import api, baseline, data, features

NAMES = list(data.POOL) + list(data.DIVERSION)
RAW = api.load(NAMES)
STRAITS = {"Suez": "Suez Canal", "BeM": "Bab el-Mandeb Strait", "Hormuz": "Strait of Hormuz"}

WINDOWS = [  # (title, first week, last week, straits)
    ("Red Sea crisis onset (first Houthi attack on shipping: 19 Nov 2023)",
     "2023-11-12", "2024-02-11", ["BeM", "Suez"]),
    ("Hormuz closure (from about 1 Mar 2026)", "2026-02-15", "2026-04-05", ["Hormuz"]),
    ("Hormuz partial reopening and re-closure (Jun-Jul 2026)", "2026-06-14", "2026-08-02", ["Hormuz"]),
    ("Israel-Iran war (13-24 Jun 2025): no effect on Hormuz traffic expected",
     "2025-06-08", "2025-07-06", ["Hormuz"]),
]


def row(w, t):
    r = w.loc[t]
    return {"traffic": 100 * r.obs_total / r.exp_total, "containers": 100 * r.obs_container / r.exp_container,
            "tankers": 100 * r.obs_tanker / r.exp_tanker, "alone_R": r.alone_Reduced, "alone_C": r.alone_Closed,
            "ev_R": r.evidence_Reduced, "ev_C": r.evidence_Closed, "P_R": r.P_Reduced, "P_C": r.P_Closed,
            "state": r.hmm_state, "risk": r.risk}


def replay(first, last):
    """{week: {short name: row}} from fits that only see data up to that week."""
    out, saved = {}, {}
    for t in pd.date_range(first, last, freq="W-SUN"):
        raw = {n: df.loc[:t] for n, df in RAW.items()}
        _, weeks, calm, _ = api._learn(raw, saved=saved)
        saved = calm  # warm start next week, as the live system does
        out[t] = {k: row(weeks[n], t) for k, n in STRAITS.items()}
    return out


def show(title, table, keys):
    print(f"\n{title}")
    print(f"{'week':<8}" + "".join(
        f"| {k}: traffic cont. tank. | alone P(R) P(C) | evid->R evid->C | P(R) P(C) state   " for k in keys))
    for t, r in table.items():
        line = f"{t:%d %b %y}"[:9].ljust(8)
        for k in keys:
            x = r[k]
            line += (f"| {x['traffic']:4.0f}% {x['containers']:4.0f}% {x['tankers']:4.0f}% "
                     f"| {x['alone_R']:4.2f} {x['alone_C']:4.2f} | {x['ev_R']:6.1f} {x['ev_C']:6.1f} "
                     f"| {x['P_R']:4.2f} {x['P_C']:4.2f} {x['state']:<8}")
        print(line)


print("=" * 110 + "\n1. REAL-TIME REPLAY (each week refitted on data up to that week only)\n" + "=" * 110)
REPLAYS = {}
for title, a, b, keys in WINDOWS:
    REPLAYS[title] = replay(a, b)
    show(title, REPLAYS[title], keys)

print("\n" + "=" * 110 + "\n2. FULL-HISTORY VIEW (the model as fitted today) for the same weeks\n" + "=" * 110)
model, weeks = api.get_model()
for title, a, b, keys in WINDOWS:
    show(title, {t: {k: row(weeks[STRAITS[k]], t) for k in keys}
                 for t in pd.date_range(a, b, freq="W-SUN")}, keys)
diff = []
for title, a, b, keys in WINDOWS:
    for t, r in REPLAYS[title].items():
        for k in keys:
            diff.append(r[k]["state"] != weeks[STRAITS[k]].loc[t, "hmm_state"])
print(f"\nReplay vs today's view: state differs in {sum(diff)} of {len(diff)} replayed strait-weeks")

print("\n" + "=" * 110 + "\n3. EPISODE SUMMARY (today's fit) and durations\n" + "=" * 110)
for k, n in STRAITS.items():
    w = weeks[n]
    runs = (w.hmm_state != w.hmm_state.shift()).cumsum()
    seg = w.groupby(runs).agg(state=("hmm_state", "first"), start=("hmm_state", lambda s: s.index[0].date()),
                              end=("hmm_state", lambda s: s.index[-1].date()), weeks=("hmm_state", "size"),
                              traffic=("obs_total", "sum"), normal=("exp_total", "sum"))
    seg["traffic_pct"] = (100 * seg.traffic / seg.normal).round()
    print(f"\n{n}: runs of non-Normal weeks (and the Normal run before each)")
    print(seg[seg.state != "Normal"][["state", "start", "end", "weeks", "traffic_pct"]].to_string(index=False))
    last = w.iloc[-1]
    print(f"  latest week {w.index[-1].date()}: {last.hmm_state}, risk {last.risk:.0f}, "
          f"traffic {100 * last.obs_total / last.exp_total:.0f}% of normal ({last.obs_total:.1f} vs {last.exp_total:.1f}/day)")

calm = pd.concat([weeks[n][features.calm_mask(weeks[n].index)] for n in data.POOL])
print(f"\nFalse alarms: {np.mean(calm.hmm_state != 'Normal'):.1%} of {len(calm)} training-strait weeks in the "
      f"2019-23 calm windows; early warning on in {np.mean((calm.evidence_Reduced > api.WARNING_EVIDENCE)[calm.hmm_state == 'Normal']):.1%} of their Normal weeks")

print("\n" + "=" * 110 + "\n4. LEAVE ONE STRAIT OUT (refit without it, score it as an unseen strait)\n" + "=" * 110)
for n in data.POOL:
    raw = {k: df for k, df in RAW.items() if k != n}
    m, _, _, _ = api._learn(raw, saved={})
    _, w, _, _ = api._learn({n: RAW[n]}, model=m, saved={})
    same = (w[n].hmm_state == weeks[n].hmm_state.reindex(w[n].index)).mean()
    print(f"  {n:<22} same state as the full fit in {same:.1%} of weeks")
