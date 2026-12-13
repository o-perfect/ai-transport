# Strait openness model: architecture and performance

How this project judges, from ship-traffic data, whether a maritime chokepoint is **open**,
**partly avoided** or **closed**, how that judgement reaches the agent, and how well it works on
three real events: the **Red Sea crisis** at **Bab el-Mandeb** and **Suez** (2023–24), and the
**closure of the Strait of Hormuz** (2026).

- **Code:** `strait_risk/`, used by the agent tool `assess_chokepoint_risk` in `agent/tools.py`.
- **Data:** figures are from PortWatch data through the week ending **6 Dec 2026**.
- **Reproducing the figures:**
  ```
  python -m strait_risk                   # fitted model, current states, episode table
  python -m eval.strait_case_studies      # the test cases in section 4 (real-time replay)
  python -m eval.strait_baseline_variants # why normal traffic is computed the way it is
  python -m eval.strait_risk_variants     # why the states are defined the way they are
  ```
- **History of the design:** `docs/strait-risk-plan.md` (original plan),
  `docs/strait-model-defined-states.md` (why states are traffic bands) and
  `docs/strait-model-learned-baseline.md` (why normal traffic is learned per strait).

---

## 1. What it does

The model answers one question for any of PortWatch's 28 chokepoints: **is ship traffic behaving
normally, reduced, or stopped, compared with what is normal for this strait at this time of
year?** It is a nowcast of what ships are doing, not a forecast of geopolitical events.

It is one input to an LLM agent that makes the actual judgement. The agent also reads the news,
which is fast but sometimes exaggerated, while traffic is slower but shows what ships really do.
The model's job is to describe the data clearly and with few numbers: the state, how sure it is,
how traffic compares with normal by ship type, and whether traffic is moving. The agent combines
that with the news.

---

## 2. Architecture

```
IMF PortWatch daily transits per strait, 2019 to now (total, container, tanker)
  │
  ├─ 1. Normal traffic per strait and day
  │     seasonal shape (robust fit on all days) + recent level (median of the last 365 calm days)
  │
  ├─ 2. Weekly level = mean daily log(observed / normal)          ← the one model input
  │
  ├─ 3. Hidden Markov model, 3 states defined as traffic bands
  │     Normal ≈ 100% · Reduced ≈ 50% · Closed ≈ 10% of normal
  │     filtered week by week (no look-ahead)
  │
  ├─ 4. Calm weeks = weeks the model is sure are Normal ──┐
  │                                                        └─► back to 1 until the calm weeks
  │                                                            stop changing
  │
  └─ 5. Per strait: state, probabilities, risk index, traffic vs normal by ship type,
        4-week trend, early warning, explanation  ──►  agent tool  ──►  LLM (+ news)
```

### 2.1 Data
- **Source:** IMF PortWatch `Daily_Chokepoints_Data`, built from AIS ship positions. It has one row
  per chokepoint per day since 1 Jan 2019, with transit counts by ship type.
- **Download:** the full history is downloaded and cached for a day in `.cache/strait_risk/`. A
  failed download falls back to the older cache.
- **Training straits (8):** Suez, Panama, Bosporus, Bab el-Mandeb, Malacca, Hormuz, Gibraltar,
  Taiwan. All other chokepoints are scored with the same fitted model.

### 2.2 Normal traffic (`strait_risk/baseline.py`, `features.py`)
For each strait and each series (total, containers, tankers), normal traffic is built from two
parts, both on `log(transits + 0.5)`:

- **Seasonal shape:** an intercept, three yearly sine/cosine pairs and day-of-week effects, fitted
  with a robust (Tukey biweight) regression on all days. Days far from the fit get zero weight, so
  long disruptions don't bend it.
- **Recent level:** the median of the strait's **last 365 calm days**, taken from days at least
  8 weeks before the week in question. The 8-week gap keeps the first weeks of a shock out of
  normal. **While a strait is disrupted no new calm days arrive, so its normal stays where it was
  before the shock.** A long crisis stays a crisis until traffic comes back.

Two kinds of strait keep a fixed baseline instead, fitted on the calm windows Jan 2019 – Feb 2020
and Jul 2021 – May 2023:
- **The Cape of Good Hope.** It gains traffic when the Red Sea is avoided. Learning that surge as
  normal would make its later return to normal look like a drop.
- **Straits with a normal below 20 transits a day.** Too few transits to learn a level from.

### 2.3 Weekly input
`level` = the weekly mean of daily `log(observed + 0.5) − log(normal)`, for total traffic. −0.69
means half of normal, −2.3 a tenth. Weeks with fewer than 5 days of data are dropped.

Container and tanker counts are reported to the agent but are **not** model inputs. Using them
earlier let ship-type changes decide the state on their own: the Cape was called "Closed" at
twice its normal traffic, and the Bosporus at 35%.

### 2.4 State model (`strait_risk/hmm.py`, `api.py`)
- **Three hidden states**, each a band of traffic level with its centre fixed in advance:
  - Normal: 100% of normal traffic
  - Reduced: 50%
  - Closed: 10%
- **One shared spread for all states,** fitted. Because of this, the state from a week's traffic
  alone is a plain cut-off:
  - **Normal above 71%** of normal traffic
  - **Reduced 22–71%**
  - **Closed below 22%**

  Less traffic can never give a milder state.
- **A weekly transition matrix, fitted, with a floor of 0.001 on every change**, so no change is
  ruled out because the data has never shown it. It gives the model its memory: a single odd week
  rarely switches the state.
- **Fitted with EM (Baum–Welch)** over the 8 training straits at once, in plain numpy (about
  150 lines).
- **Filtered probabilities:** P(state this week | data up to this week). No future data is used, so
  a backtest shows what the model could have said at the time.

### 2.5 The calm-week loop
A week is **calm** if the model gives P(Normal) ≥ 0.9 and no non-Normal week lies within 4 weeks
either side. Normal traffic depends on the calm weeks, and the calm weeks depend on the model, so
the fit alternates between them until the calm weeks stop changing:
- the first pass is a robust fit on all days;
- from scratch this takes about 6 rounds and 13 seconds;
- the live system saves the calm weeks in `.cache/strait_risk/calm_weeks.csv` and starts from them
  the next day: about 2 seconds, one round.

### 2.6 What the agent receives (`assess_chokepoint_risk`)
Per strait, about 1.9 kB of JSON (up to 6 straits per call):

| Field | Content |
|---|---|
| `state`, `probabilities` | Normal / Reduced / Closed and their filtered probabilities |
| `risk_index` | 0–100, probability-weighted: Normal 0, Reduced 50, Closed 100 |
| `weeks_in_state` | Run length of the current state |
| `traffic_per_day` | Transits per day against normal: total, containers, tankers |
| `ship_mix` | E.g. "containers at 82% and tankers at 42% of normal (tankers down more)" |
| `trend` | Last 4 weeks of total, container and tanker traffic as % of normal, and the risk index; `this_week_alone`: state probabilities from the latest week only, without the model's memory |
| `early_warning` | Evidence built up over recent weeks that traffic is moving toward the next-worse state, in log-odds (a CUSUM); `warning` is true above 1 |
| `outlook` | Chance of being in the state 4, 8 and 13 weeks from now, plus chance of Closed at 13 weeks |
| `explanation` | Log-odds of the state against the runner-up = memory term + this week's traffic term |
| `notes` | State bands (read from the fitted model), data lag, fixed-baseline flag, low-traffic warning |

### 2.7 How the agent combines it with news
The system prompt (`agent/core.py`) gives the agent these rules. The rule that every number must
come from a tool result is unchanged.

| News | Model | Reading |
|---|---|---|
| "Closed" | Closed | Confirmed closure |
| "Closed" | Normal or Reduced | Read the trend and early warning. Traffic falling or a warning on: the data is catching up with a real closure. Traffic steady: ships are not (yet) acting on the claim. The agent judges which. |
| Nothing | Reduced or Closed | Unexplained change: flag it (possible data issue) |
| "Reopened" | Still Reduced or Closed | Formally open, ships not back yet |

---

## 3. What is fitted, and what is not

**No event dates, event labels or validation episodes are used anywhere in the model.** It has
never been told that a Red Sea crisis or a Hormuz closure happened.

| Part | How it is set |
|---|---|
| State centres (100 / 50 / 10% of normal) | **Fixed in advance**: round numbers meaning "normal", "half", "a tenth". Not tuned; moving Reduced to 60% would flag the Red Sea sooner, and was deliberately not done. |
| Spread of the states, transition probabilities | Fitted by EM on traffic alone, no labels |
| Seasonal shape and recent level of normal traffic | Fitted per strait on traffic alone |
| Calm weeks | Chosen by the model itself (P(Normal) ≥ 0.9) |
| Settings: 0.9, 4-week buffer, 8-week gap, 365 days, 20 transits/day, warning threshold 1, transition floor 0.001 | Set once, by reasoning about what they mean; not searched for the best result on the episodes |

One caveat, stated plainly: **the design itself** (traffic bands, a learned normal, which straits
keep the fixed baseline) was developed in late 2026 by people who knew these episodes, and was
checked against them. The real-time replay in section 4 shows that the *parameters* need no
knowledge of the future. It does not make the design choices independent of hindsight.

---

## 4. Performance on the test cases

### 4.1 How it is tested
- **Real-time replay** (`eval/strait_case_studies.py`). For each week of an event, everything is
  refitted on data **up to that week only**: normal traffic, calm weeks, the state model. The model
  then says what it would have said that week. Nothing from later weeks is used, and the model
  never sees how an event turns out.
- **What is not simulated:** PortWatch's publication delay of a few days. In practice each answer
  would be available a few days after the week ends.
- **Consistency check:** the replayed states match today's full-history states in **all 49
  replayed strait-weeks**. Seeing the future doesn't change what the model says about the past.

The tables below are from the replay. "Alone P(R)" means P(Reduced) from that week's traffic
only, without the model's memory. "Evidence" is the early-warning value, with the warning on
above 1.

### 4.2 Bab el-Mandeb: Red Sea crisis, 2023–24
Houthi forces seized the *Galaxy Leader* on 19 Nov 2023 and attacked shipping in the following
weeks. Major container lines paused Red Sea transits in mid-December.

| Week ending | Traffic | Containers | Tankers | Alone P(R) | Evidence → Reduced | P(Reduced) | State |
|---|---|---|---|---|---|---|---|
| 19 Nov 2023 | 103% | 115% | 96% | 0.00 | 0 | 0.00 | Normal |
| 3 Dec | 100% | 87% | 111% | 0.00 | 0 | 0.00 | Normal |
| 17 Dec | 98% | 77% | 105% | 0.00 | 0 | 0.00 | Normal |
| **24 Dec** | **76%** | **21%** | 82% | 0.02 | 0 | 0.00 | Normal |
| 31 Dec | 72% | 22% | 82% | 0.37 | 0 | 0.00 | Normal |
| **7 Jan 2024** | 62% | 26% | 65% | 1.00 | 8.5 | **0.96** | **Reduced** |
| 21 Jan | 52% | 20% | 52% | 1.00 | 36.7 | 1.00 | Reduced |
| 4 Feb | 47% | 25% | 43% | 1.00 | 84.8 | 1.00 | Reduced |

**What it shows:**
- For five weeks after the first attack, traffic was normal; no traffic model could have flagged
  it.
- In the week ending 24 December, container traffic collapsed to 21% of normal, and total traffic
  fell to 76%.
- **The model called Bab el-Mandeb Reduced two weeks after traffic started to fall**, with
  P = 0.96. The week before, this-week-alone P(Reduced) was already 0.37, which the agent sees in
  `trend`.
- It has stayed **Reduced for 153 weeks** since, at 44% of normal traffic on average, and was never
  called Closed. That matches what happened: the strait was dangerous and largely avoided, but
  never shut.
- **Today** (week ending 6 Dec 2026): Reduced, risk 50, traffic 39% of normal (30.0 against 76.7
  transits per day).

### 4.3 Suez: Red Sea crisis, and the Ever Given
Suez sits at the other end of the Red Sea route, so the crisis reached it as a gradual fall rather
than a sudden one: some ships still came from the Mediterranean side or from Red Sea ports.

| Week ending | Traffic | Containers | Tankers | Alone P(R) | Evidence → Reduced | P(Reduced) | State |
|---|---|---|---|---|---|---|---|
| 17 Dec 2023 | 106% | 91% | 109% | 0.00 | 0 | 0.00 | Normal |
| 24 Dec | 96% | 67% | 90% | 0.00 | 0 | 0.00 | Normal |
| **31 Dec** | **83%** | 51% | 83% | 0.00 | 0 | 0.00 | Normal |
| 7 Jan 2024 | 76% | 50% | 78% | 0.01 | 0 | 0.00 | Normal |
| 14 Jan | 71% | 54% | 60% | **0.66** | 0.7 | 0.01 | Normal |
| 21 Jan | 73% | 53% | 71% | 0.19 | 0 | 0.00 | Normal |
| **28 Jan** | 62% | 43% | 59% | 1.00 | 8.4 | **0.96** | **Reduced** |
| 11 Feb | 63% | 42% | 53% | 1.00 | 27.7 | 1.00 | Reduced |

**What it shows:**
- Total traffic fell from 96% to about 71–76% over three weeks, then to 62%.
- **The model called Suez Reduced four weeks after traffic started to fall.** The slow part is the
  plateau at 71–76%: right at the 71% cut-off, so each week added almost no evidence.
- During the plateau, the signals the agent sees did move. Containers were at about half of normal
  from 31 December, and this-week-alone P(Reduced) reached 0.66 on 14 January.
- In the real-time replay the early warning did **not** fire before the state changed: its
  evidence peaked at 0.7, below the threshold of 1. Seen with full history, it is just over 1 on
  14 and 21 January.
- **Suez has been Reduced for 150 weeks**, at 54% of normal on average. Today: Reduced, risk 50,
  traffic 62% of normal (47.6 against 77.1 per day).
- **The Ever Given blockage (23–29 Mar 2021)** shows as one week at 39% of normal in the week
  ending 28 March. It was called **Reduced**, not Closed, and Normal the following week. The
  6-day blockage only partly fills one calendar week, so the weekly figure doesn't reach the
  Closed band.

### 4.4 Hormuz: no false alarm in 2025, closure in 2026

**Israel–Iran war, 13–24 June 2025.** Despite the war, ships kept passing. The model stayed
**Normal** throughout: traffic 101–108% of normal in the war weeks, P(Reduced) 0.00 every week. A model that reacted
to headlines would have raised a false alarm; this one reports what ships did.

**Winter dip, Nov 2025 – Jan 2026.** Traffic dipped to as low as about 69% of normal. The model
stayed **Normal** (largest P(Reduced) 0.01): a moderate dip lasting weeks isn't treated as a
disruption.

**Closure, from about 1 March 2026:**

| Week ending | Traffic | Containers | Tankers | Alone P(Closed) | P(Closed) | State |
|---|---|---|---|---|---|---|
| 22 Feb 2026 | 124% | 126% | 123% | 0.00 | 0.00 | Normal |
| 1 Mar | 100% | 83% | 97% | 0.00 | 0.00 | Normal |
| **8 Mar** | **3%** | 1% | 1% | 1.00 | **1.00** | **Closed** |
| 15 Mar | 3% | 5% | 1% | 1.00 | 1.00 | Closed |
| 5 Apr | 6% | 4% | 5% | 1.00 | 1.00 | Closed |

**The model called Hormuz Closed in the first week the traffic fell, with P = 1.00.** In the
replay, the model fitted on data up to 8 March 2026 had **never seen a closure of any kind**:
before March 2026 it had called no week at any training strait Closed. The closest was the Ever
Given week, which it called Reduced. It still
recognised a fall to 3% as Closed, because the Closed state is defined as "about a tenth of
normal" rather than learned from examples.

**Partial reopening, June–July 2026:**

| Week ending | Traffic | Containers | Tankers | State |
|---|---|---|---|---|
| 21 Jun | 13% | 6% | 8% | Closed |
| 28 Jun | **33%** | 19% | 26% | **Reduced** |
| 5 Jul | **25%** | 11% | 25% | **Reduced** |
| 12 Jul | 15% | 9% | 12% | Closed |
| 26 Jul | 4% | 1% | 2% | Closed |

Traffic rose to a quarter or a third of normal for two weeks, then fell back. The model followed it
both ways, in real time. An earlier version could not do this: it had learned that Closed → Reduced
never happens.

**Overall:**
- Closed for 16 weeks, Reduced for 2 weeks, then Closed again for 22 weeks, at 4–6% of normal.
- **Today:** Closed, risk 100, traffic 4% of normal (2.7 against 67.7 transits per day).
- The chance of still being Closed in 13 weeks is put at 79%. That figure assumes memoryless
  regimes and is a rough indication only.

### 4.5 Summary of the test cases

| Event | Traffic starts to fall | Model's state changes | Delay after traffic falls | Duration and level |
|---|---|---|---|---|
| Red Sea, Bab el-Mandeb | week ending 24 Dec 2023 | 7 Jan 2024 → Reduced | 2 weeks | Reduced 153 weeks, 44% of normal |
| Red Sea, Suez | week ending 31 Dec 2023 | 28 Jan 2024 → Reduced | 4 weeks | Reduced 150 weeks, 54% of normal |
| Hormuz closure | week ending 8 Mar 2026 | 8 Mar 2026 → Closed | same week | Closed 38 of 40 weeks, 4–6% of normal |
| Hormuz partial reopening | week ending 28 Jun 2026 | 28 Jun → Reduced, 12 Jul → Closed | same week | — |
| Israel–Iran war, Hormuz | — (no fall) | stayed Normal | — | no false alarm |

Measured from the first attack on 19 November instead, Bab el-Mandeb was flagged after 49 days and
Suez after 70. Five of those weeks were before any traffic change. During that time only the news
can tell the agent something, which is why the agent reads both.

### 4.6 Other checks

| Check | Result |
|---|---|
| False alarms: training-strait weeks in the 2019–23 calm windows not called Normal | 0.2% of 1,280 (a simple threshold rule: 3.0%) |
| Early warning on in calm Normal weeks | 0.5% at the 8 training straits, about 2% across all 28 |
| Leave one strait out: refit without a training strait, then score it as unseen | Same state as the full fit in 99.8–100% of weeks, for each of the 8 |
| Cape of Good Hope during the diversion surge, 2024–25 (164–239% of normal) | Normal in all 105 weeks |
| Panama drought, 2023–24 | Reduced in 18 of 62 weeks (mid-Dec 2023 to mid-Apr 2024) |
| Bosporus, unexplained drop since June 2026 | Reduced (35–50% of normal); cause not established |
| Kerch Strait since Mar 2022 (war) | Closed 186 weeks, Reduced 63; the old fixed windows wrongly treated 2022–23 as calm |
| COVID, 2020 | Normal at Panama |

---

## 5. Explainability

The model is small enough to read directly:

- **States are traffic bands** with fixed meanings, so "Reduced" always means roughly 22–71% of
  normal traffic.
- **Each week's state splits exactly into two terms:** a memory term, what the previous weeks
  imply, and this week's traffic term. They are reported against the runner-up state. Example,
  Suez today: Reduced vs Normal = +8.4 = memory +4.3 + traffic +4.0.
- **The risk index is always reported next to the raw counts** it rests on.
- **The model explains the state, not the cause.** Why ships stopped is not in transit data; the
  news provides that.

---

## 6. Assumptions

| # | Assumption | Status |
|---|---|---|
| A1 | Total traffic relative to each strait's own normal is a sufficient signal of how open a strait is | Works on all test cases. Ship-type changes are reported but not used for the state (section 2.3). |
| A2 | Each strait's recent calm traffic is its normal | Holds when disruptions are clear; a slow decline that stays in the Normal band is learned as normal |
| A3 | Regimes are persistent and switch as a Markov chain (memoryless) | Persistence fits well; memorylessness doesn't fit closures of very different lengths |
| A4 | All straits share the same three states once traffic is relative to normal | Supported: leaving one strait out changes at most 0.2% of its weeks |
| A5 | AIS-based transit counts are a usable proxy for real traffic | Generally yes; weaker in the Gulf (section 7) |
| A6 | Above-normal traffic is not a risk signal at that strait | Built in: above-normal traffic is nearest to Normal. Diversion surges are evidence for another strait. |
| A7 | Weekly averages are the right resolution | Trades a few days of lag for much less noise and fewer false alarms |

---

## 7. Limitations

**Method**
- **Design developed with hindsight.** See section 3. The parameters are fitted without event
  knowledge, and the replay confirms they need none. The design choices were made by people who
  knew these episodes.
- **Gradual drops are slow to flag.** A fall that sits near the 71% cut-off adds little evidence
  each week (Suez: four weeks). The trend and this-week-alone probability show it earlier, and
  the early warning sometimes does.
- **Short blockages can read as Reduced:** the Ever Given filled only part of a calendar week.
- **Few episodes.** Transition probabilities rest on a handful of real switches. The probabilities
  and outlooks are model-based confidence, not calibrated frequencies.
- **Memoryless durations.** One Closed state covers a week-long blockage and a months-long closure,
  so its typical length (about 54 weeks) fits neither.

**Data**
- **Lag:** PortWatch publishes with a few days' delay, and the model works on whole weeks.
- **AIS limits:** ships sailing "dark" are not counted, and GPS jamming distorts positions in the
  Gulf.
- **Counts only:** no flag, owner or cargo, so avoidance by ownership can't be seen directly.
- **Low-traffic straits** use the fixed 2019–23 baseline and are noisy.

**Scope**
- **Not a forecast.** It says what traffic is doing, not whether a conflict will start or end.
- **Causes look alike:** a drought (Panama) and attacks (Red Sea) both show as Reduced.
- **Unexplained detections need checking:** the Bosporus drop is real in the data, but its cause
  is unknown.

---

## 8. Possible next steps

- **An intermediate "Strained" state** (about 75% of normal), so gradual drops like Suez's are
  flagged sooner.
- **An early warning per ship type:** containers fell to 21% at Bab el-Mandeb a week before the
  state changed.
- **Daily rather than weekly updates**, to save a few days.
- **A state-length model that isn't memoryless** (hidden semi-Markov), once more episodes exist.
- **Simulate PortWatch's publication delay** in the replay, for exact real-time timing.
