# Strait model: normal traffic learned from each strait's calm weeks

This replaces the strait model's fixed "normal" traffic (fitted on hand-picked 2019–23 windows,
no trend) with a normal that each strait learns from its own calm weeks. The code is
`strait_risk/baseline.py` and the loop is `_learn` in `strait_risk/api.py`. To reproduce the
numbers below, with PortWatch data through 6 Dec 2026:

```
python -m strait_risk                      # validation report of the model in use
python -m eval.strait_baseline_variants    # all baseline options, every check
```

## 1. The problem

Every number the model uses is "this week's traffic ÷ normal traffic for this week". Normal used
to be one regression per strait: a yearly seasonal curve plus day-of-week effects, fitted on two
windows chosen by hand, Jan 2019 – Feb 2020 and Jul 2021 – May 2023.

- **Normal was frozen at its 2019–23 level.** Suez and Bab el-Mandeb were running at about 120%
  of it before the Red Sea crisis, so a 25–40% fall from recent traffic still looked close to
  normal. The crisis was flagged 70 days (Bab el-Mandeb) and 126 days (Suez) after it began.
  Malacca reads 114% of normal today because of growth, not disruption.
- **The windows were the same for every strait.** 2022–23 was not calm for Kerch (war) or the
  Bosporus.
- **They were chosen from knowing the events**, which makes the validation partly circular.

## 2. The method

- **Normal** = a seasonal shape + a recent level.
  - The seasonal shape is a robust (biweight) fit on all days, so long disruptions get no weight.
  - The level is the median of the strait's **last 365 calm days** that end at least 8 weeks
    before the week. The gap keeps the first weeks of a shock out of normal.
- **A calm week** is one the model is sure is Normal (P ≥ 0.9), with no non-Normal week within
  4 weeks either side.
- **Calm weeks and normal depend on each other**, so the fit alternates between them until the
  calm weeks stop changing. The first pass is a robust fit on all days. Later fits start from the
  calm weeks saved in `.cache/strait_risk/calm_weeks.csv`.
- **While a strait is disrupted no calm days arrive, so its normal stays where it was before the
  shock.** A long crisis stays a crisis until traffic comes back. That's a choice: an alternative
  would let a long crisis slowly become the new normal.
- **Two kinds of strait keep the fixed 2019–23 baseline:**
  - The **Cape of Good Hope**. It gains traffic when the Red Sea is avoided, and learning that
    surge as normal (45 → 91 transits/day) would make its return to normal look like a drop.
  - **Straits whose normal is below 20 transits a day** (Balabac, Bering, Magellan, Mona, Ombai,
    Torres, Windward). There are too few transits to learn a level from: Bering is near-empty
    every winter.

  The tool's notes say when a strait uses the fixed baseline.
- **No event dates are used anywhere.**

## 3. Options tried (`eval/strait_baseline_variants.py`)

| | Normal | Outcome |
|---|---|---|
| B0 | Hand windows, no trend (previous) | Red Sea flagged late |
| B1 | Hand windows + linear trend | Rejected: the line extrapolates 3.5 years past its data. Suez normal grows to 98/day, Malacca reads 82%, Bohai is called Reduced. |
| B2 | Learned calm + linear trend | Rejected: the trend tilts down to fit the Red Sea, which then counts as calm in **100%** of its weeks |
| B4 | Learned calm, level from every week (no safeguard) | Rejected: 73–74% of Red Sea weeks counted as calm |
| B5 | Learned calm + recent level | Cape learns the diversion surge; Bering and Magellan go wrong; doesn't settle |
| **B6** | B5 + fixed baseline for the Cape and low-traffic straits | **In use** |

An earlier B3 took the level over a one-year calendar window. Hormuz's normal drifted during the
closure as the window moved past it, so it was dropped.

## 4. Results: B0 (previous) against B6 (now)

| Check | B0 | B6 |
|---|---|---|
| Red Sea flagged, Bab el-Mandeb | +70 days | **+49 days** |
| Red Sea flagged, Suez | +126 days | **+70 days** |
| Crisis weeks counted as calm (Red Sea since 2024, Hormuz 2026, Ever Given, Kerch since 2022) | n/a | **0%** |
| Panama drought: weeks Normal/Reduced | 42/20 | 44/18 |
| Hormuz closure 2026 | 1/2/38, +7 days | 1/2/38, +7 days |
| Israel–Iran war 2025, Hormuz winter dip, COVID 2020 | Normal | Normal |
| Cape diversion surge 2024–25 | Normal | Normal |
| Bosporus since Jun 2026 / Tsugaru since Sep 2026 | 10/17/0 / 13/1/0 | 12/15/0 / 12/2/0 |
| False alarms in the 2019–23 windows, 8 training straits | 0.0% | 0.2% |
| False alarms in the 2019–23 windows, other straits | 2.6% | 4.0% |
| Malacca today | 114% of normal | 92% |

**False alarms on the other straits are almost all Kerch in 2022–23**, when the war had cut its
traffic. B6 flags those weeks, correctly; B0 only didn't because they were inside its "calm"
window. Without Kerch the rates match. Bohai's alarms are in early 2019 and are mostly in B0 too,
probably Chinese New Year dips, which a fixed yearly curve can't capture.

**Speed:** a fit from scratch takes about 13 s (6 rounds) for the 9 straits the model needs. A
refit starting from the saved calm weeks takes about 2 s and one round. A strait outside the
pool takes about 0.3 s the first time it is asked for, or about 1 s with no saved calm weeks. The wired-in model gives
exactly the eval's B6 states in all 11,589 strait-weeks.

## 5. Limitations

- **Ever Given** is called Reduced instead of Closed. Its week sits right at the 22% cut-off.
- **Panama drought:** about a quarter of the drought weeks count as calm, because traffic was only
  modestly down.
- **Hormuz's frozen normal** (about 83/day during the closure, against 90 before) includes the
  2025–26 winter dip, which the model called Normal. Its state is unaffected.
- **A slow, steady decline** that the model calls Normal week after week will be learned as
  normal. Only drops large enough to leave the Normal band freeze the level.
- **The settings were fixed before looking at the episodes and not tuned:** P ≥ 0.9, a 4-week
  buffer, an 8-week gap, 365 calm days and the 20 transits/day threshold.

## 6. Trend and early warning for the agent

The model's state persists by design, so during a gradual change the state, its probabilities and
the risk index stay flat for weeks and then jump. During the Red Sea onset, Suez's P(Reduced) was
0.00–0.02 for a month, then 0.80. The LLM, which weighs the data against the news, also needs to
see whether traffic is moving. So `assess_chokepoint_risk` gives two more blocks per strait. They
add about 325 characters each; their explanation is in `method_notes`, once.

- **`trend`:** the last 4 weeks of total, container and tanker traffic as % of normal, the risk
  index for those weeks, and `this_week_alone`: the state probabilities from the latest week's
  traffic only, without the model's memory. It reacts at once but is noisy.
- **`early_warning`:** evidence built up over recent weeks that traffic is moving toward the
  next-worse state (a CUSUM of weekly log-likelihood ratios), with `warning` true above 1. That
  happens in 0.5% of calm weeks at the 8 main straits, and 2% across all 28.

At the Red Sea onset:

| Week ending | Suez traffic / containers | Suez evidence / this week alone | Bab el-Mandeb traffic / containers | Bab el-Mandeb evidence / this week alone | State |
|---|---|---|---|---|---|
| 24 Dec 2023 | 94% / 64% | 0 / 0.00 | 73% / 22% | 0 / 0.26 | Normal |
| 31 Dec | 81% / 49% | 0 / 0.02 | 69% / 23% | 0.8 / 0.70 | Normal |
| 7 Jan 2024 | 74% / 48% | 0 / 0.24 | 59% / 25% | 5.9 / 0.99 | BeM Reduced |
| 14 Jan | 68% / 50% | **1.3** / 0.79 | | | Suez Normal |
| 21 Jan | 70% / 52% | **1.7** / 0.59 | | | Suez Normal |
| 28 Jan | 60% / 42% | 6.8 / 0.99 | | | Suez Reduced |

Across all straits except Kerch, the warning came at least a week before 38% of the 64 changes to a
worse state (median 1 week, up to 10). Sudden shocks such as the Ever Given or the 2026 Hormuz
closure can't be seen coming in traffic.

The system prompt's rule for "news says closed, model says Normal/Reduced" now tells the agent to
read the trend and warning. Falling traffic or a warning means the data is catching up with a real
closure; steady traffic means ships are not acting on the claim. The agent judges which. There is
deliberately no news input to the model: the LLM combines the two.
