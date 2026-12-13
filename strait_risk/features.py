"""Stage 1: seasonal baseline per series, daily anomalies, weekly features.

All features are log-ratios against the strait's own normal traffic, so they
are unitless and comparable across straits: -0.69 means half of normal,
-2.3 means a tenth of normal.
"""

import numpy as np
import pandas as pd

# Calm periods used to fit "normal" traffic: before COVID, and after the COVID
# recovery but before the Panama drought (mid-2023) and the Red Sea crisis.
CALM = [("2019-01-01", "2020-02-29"), ("2021-07-01", "2023-05-31")]
# HMM input: total traffic only, so a state is a band of traffic level. "gap",
# "size" and "vol" are still computed and reported, but not model inputs: vol
# turned the worst state into "typhoon week" (Taiwan Strait, Bosporus), size
# spent a state on above-normal weeks, and gap let tanker-led changes decide the
# state on their own (Tsugaru called Reduced at 107% of normal traffic).
FEATURES = ["level"]


def calm_mask(index):
    m = np.zeros(len(index), bool)
    for a, b in CALM:
        m |= (index >= a) & (index <= b)
    return m


T0 = pd.Timestamp("2019-01-01")  # origin of the trend term


def _design(index, trend=False):
    """Intercept + 3 yearly Fourier harmonics + day-of-week dummies (+ linear trend
    in years, if asked)."""
    doy = index.dayofyear.to_numpy() / 365.25
    cols = [np.ones(len(index))]
    for k in (1, 2, 3):
        cols += [np.sin(2 * np.pi * k * doy), np.cos(2 * np.pi * k * doy)]
    dow = index.dayofweek.to_numpy()
    cols += [(dow == d).astype(float) for d in range(1, 7)]
    if trend:
        cols.append((index - T0).days.to_numpy() / 365.25)
    return np.column_stack(cols)


def _biweight(X, y, use, c=4.685, n_iter=30):
    """Tukey biweight regression: days far from the fit get zero weight, so a long
    disruption (up to about half the data) does not pull the fit towards it."""
    beta, *_ = np.linalg.lstsq(X[use], y[use], rcond=None)
    for _ in range(n_iter):
        r = y[use] - X[use] @ beta
        s = 1.4826 * np.median(np.abs(r - np.median(r)))
        u = r / (c * s)
        w = np.where(np.abs(u) < 1, (1 - u ** 2) ** 2, 0.0)
        sw = np.sqrt(w)
        new, *_ = np.linalg.lstsq(X[use] * sw[:, None], y[use] * sw, rcond=None)
        if np.allclose(new, beta, atol=1e-8):
            break
        beta = new
    return beta


def expected(index, y, calm, trend=False, robust=False):
    """Fit the baseline on calm days, robustly: drop days with residuals > 4 robust
    standard deviations and refit, so stray AIS outages do not bend "normal".
    robust=True uses a biweight regression instead, for fits on all days."""
    X = _design(index, trend)
    use = calm & np.isfinite(y)
    if robust:
        return X @ _biweight(X, y, use)
    for _ in range(3):
        beta, *_ = np.linalg.lstsq(X[use], y[use], rcond=None)
        resid = y - X @ beta
        mad = 1.4826 * np.nanmedian(np.abs(resid[use]))
        use = calm & np.isfinite(y) & (np.abs(resid) < 4 * mad)
    return X @ beta


def recent_level(index, resid, calm, last_k=365, gap=56, min_days=60):
    """Recent normal level, per week: the median residual over the last `last_k`
    calm days that end at least `gap` days before the week, however far back.

    While a strait is disrupted no new calm days arrive, so the level stays where
    it was before the shock instead of learning the shock as normal. The gap keeps
    the first weeks of a shock out of it. Weeks before `min_days` calm days exist
    (the start of the data) get the first level that can be computed."""
    days = (index - index[0]).days.to_numpy()
    ok = np.flatnonzero(calm & np.isfinite(resid))
    week_end = days + (6 - index.dayofweek.to_numpy()) % 7
    ends, inverse = np.unique(week_end, return_inverse=True)
    stop = np.searchsorted(days[ok], ends - gap, side="right")  # calm days before each week's gap
    level = np.full(len(ends), np.nan)
    for i, j in enumerate(stop):
        if j >= min_days:
            level[i] = np.median(resid[ok[max(0, j - last_k):j]])
    have = ~np.isnan(level)
    if not have.any():
        return np.zeros(len(index))
    level[:np.argmax(have)] = level[have][0]  # stop only grows, so later weeks always have one
    return level[inverse]


def daily(df, calm=None, trend=False, robust=False, local=False, level_calm=None,
          seasonal_all=False):
    """Daily log-anomalies (observed vs expected) per series.

    calm: boolean array of days to fit normal on (default: the CALM windows).
    trend: add a linear trend to the baseline. robust: biweight fit (for a first
    pass on all days). local: add the recent normal level (see recent_level),
    learned from level_calm days (default: calm). seasonal_all: fit the seasonal
    shape robustly on all days instead of the calm ones (calm then only sets the
    level), so a calm set from one season cannot bend it."""
    if calm is None:
        calm = calm_mask(df.index)
    if level_calm is None:
        level_calm = calm
    out = pd.DataFrame(index=df.index)
    for col in ("n_total", "n_container", "n_tanker"):
        y = np.log(df[col].to_numpy(float) + 0.5)
        if seasonal_all:
            fit = expected(df.index, y, np.ones(len(y), bool), trend, robust=True)
        else:
            fit = expected(df.index, y, calm, trend, robust)
        if local:
            fit = fit + recent_level(df.index, y - fit, level_calm)
        out[col] = y - fit
        # Undo the +0.5 offset; near-empty straits (Bering in winter) would go below zero.
        out[col + "_expected"] = np.maximum(np.exp(fit) - 0.5, 0.0)
    n = df["n_total"].to_numpy(float)
    size = np.where(n > 0, np.log((df["capacity"].to_numpy(float) + 1) / np.maximum(n, 1)), np.nan)
    out["size_expected"] = expected(df.index, size, calm)
    out["capacity_obs"] = df["capacity"].to_numpy(float)
    out["n_total_obs"] = n
    out["n_container_obs"] = df["n_container"].to_numpy(float)
    out["n_tanker_obs"] = df["n_tanker"].to_numpy(float)
    out.attrs["data_through"] = df.attrs.get("data_through")
    return out


def weekly(day):
    """Weekly feature table (weeks ending Sunday, at least 5 valid days)."""
    g = day.resample("W-SUN")
    w = pd.DataFrame({
        "level": g["n_total"].mean(),           # all transits vs normal
        "container": g["n_container"].mean(),
        "gap": g["n_tanker"].mean() - g["n_container"].mean(),  # >0: tankers hold up better
        # Average ship size over the whole week (total deadweight / total transits),
        # vs expected. Pooling the week keeps it stable when daily counts are tiny.
        "size": np.log((g["capacity_obs"].sum() + 1) / np.maximum(g["n_total_obs"].sum(), 1))
                - g["size_expected"].mean(),
        "days": g["n_total"].count(),
    })
    # Excess volatility: day-to-day spread of total traffic beyond what pure
    # counting noise (Var log n ~ 1/n) would give at that traffic level.
    var = g["n_total"].var()
    noise = (1 / (day["n_total_obs"] + 0.5)).resample("W-SUN").mean()
    w["vol"] = np.sqrt(np.maximum(0, var - noise))
    w["obs_total"] = g["n_total_obs"].mean()
    w["exp_total"] = g["n_total_expected"].mean()
    w["obs_container"] = g["n_container_obs"].mean()
    w["exp_container"] = g["n_container_expected"].mean()
    w["obs_tanker"] = g["n_tanker_obs"].mean()
    w["exp_tanker"] = g["n_tanker_expected"].mean()
    w = w[w["days"] >= 5].drop(columns="days").dropna(subset=FEATURES)
    # Rule-based Stage 1 index: share of expected total traffic that is missing.
    # Its three bands also seed the HMM's three states.
    w["D"] = 1 - np.exp(w["level"])
    # No cap on above-normal traffic is needed: with one shared variance, the
    # state is decided by distance in level alone, so a surge (the Cape of Good
    # Hope at +75% during Red Sea diversions) is nearest to Normal.
    w["rule_state"] = pd.cut(w["D"], [-np.inf, 0.15, 0.40, np.inf],
                             labels=["Normal", "Reduced", "Closed"]).astype(str)
    w.attrs["data_through"] = day.attrs.get("data_through")
    return w
