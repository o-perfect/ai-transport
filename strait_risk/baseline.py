"""Normal traffic per strait, learned from the strait's own calm weeks.

"Normal" = a seasonal shape (robust fit on all days) + the median level of the
strait's last 365 calm days. A week is calm when the model is sure it is Normal
(P >= 0.9) and no non-Normal week lies within 4 weeks either side. Calm weeks
and normal depend on each other, so strait_risk.api alternates between them
until the calm weeks stop changing, starting from the calm weeks saved by the
previous fit. While a strait is disrupted no calm days arrive, so its normal
stays where it was before the shock. No event dates are used.

Two kinds of strait keep the fixed 2019-23 baseline (features.CALM) instead:
the Cape of Good Hope, whose traffic rises when the Red Sea is avoided (learning
that would make its return to normal look like a drop), and straits whose normal
traffic is below 20 transits a day, too sparse to learn a level from.

Comparison with the fixed baseline and other options: eval/strait_baseline_variants.py.
"""

import numpy as np
import pandas as pd

from . import data, features

P_CALM = 0.9
BUFFER_WEEKS = 4
MAX_ROUNDS = 10
MIN_NORMAL_FOR_LEARNED = 20.0  # transits/day
CALM_FILE = data.CACHE / "calm_weeks.csv"

_fixed = {}  # name -> (uses fixed baseline, median normal transits/day)


def fixed_baseline(name, df):
    """(True if this strait keeps the fixed baseline, its median normal traffic per day)."""
    if name not in _fixed:
        normal = float(features.weekly(features.daily(df)).exp_total.median())
        _fixed[name] = (name in data.DIVERSION or normal < MIN_NORMAL_FOR_LEARNED, normal)
    return _fixed[name]


def uses_fixed(name):
    """Whether a strait already scored keeps the fixed baseline."""
    return _fixed.get(name, (False, None))[0]


def weekly(name, df, calm_days=None):
    """Weekly feature table with this strait's baseline. calm_days None means the
    first pass of the loop: a robust fit on all days."""
    if fixed_baseline(name, df)[0]:
        return features.weekly(features.daily(df))
    if calm_days is None:
        day = features.daily(df, calm=np.ones(len(df), bool), trend=True, robust=True)
    else:
        day = features.daily(df, calm=calm_days, local=True, seasonal_all=True)
    return features.weekly(day)


def calm_weeks(w):
    """Weekly calm flags (indexed by every week ending Sunday) from an annotated table."""
    full = pd.date_range(w.index.min(), w.index.max(), freq="W-SUN")
    bad = (w.hmm_state != "Normal").reindex(full, fill_value=False).astype(float)
    near = bad.rolling(2 * BUFFER_WEEKS + 1, center=True, min_periods=1).max() > 0
    ok = (w.P_Normal >= P_CALM).reindex(full, fill_value=False)
    return ok & ~near


def to_days(calm_w, index):
    """Daily flags for a daily index from weekly calm flags (unknown weeks: not calm)."""
    week_end = index + pd.to_timedelta((6 - index.dayofweek) % 7, unit="D")
    return calm_w.reindex(week_end, fill_value=False).to_numpy()


def same(a, b):
    """True if two weekly calm flag series agree on every week either has."""
    if a is None or b is None:
        return False
    idx = a.index.union(b.index)
    return bool((a.reindex(idx, fill_value=False) == b.reindex(idx, fill_value=False)).all())


def load_saved():
    """Calm weeks saved by the last fit: {strait: weekly flags}."""
    if not CALM_FILE.exists():
        return {}
    df = pd.read_csv(CALM_FILE, parse_dates=["week"])
    return {name: g.set_index("week")["calm"].astype(bool) for name, g in df.groupby("strait")}


def save(calm):
    """Save {strait: weekly flags}, merged with what is already saved."""
    allc = load_saved()
    allc.update(calm)
    rows = pd.concat({n: c.rename("calm") for n, c in allc.items()}, names=["strait", "week"]).reset_index()
    CALM_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = CALM_FILE.with_suffix(".tmp")
    rows.to_csv(tmp, index=False)
    tmp.replace(CALM_FILE)
