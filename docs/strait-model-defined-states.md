# Strait model: states defined by traffic level

This changes the HMM in `strait_risk/` so that each state means a band of total traffic. It
supersedes the state definitions, results tables and section 8.3 (the level cap) of
`strait-openness-strategy.md`. Data: PortWatch through 6 Dec 2026. To reproduce the numbers:

```
python -m strait_risk                  # validation report of the model in use
python -m eval.strait_risk_variants    # all set-ups below, every check
```

## 1. The problem

In the first model, Normal / Reduced / Closed were names given after fitting. The states were
free 2-D Gaussians (traffic level and tanker–container gap), each with its own spread. Four
things followed from that:

- **The widest state picked up outliers.** Closed had sd 0.74 and Normal 0.13. A week far from
  every state went to Closed even when it was nowhere near "closed": the Bosporus at 35% of
  normal is called Closed today.
- **The cap did not fix the Cape.** With `LEVEL_CAP` as merged, the first model still calls the
  Cape of Good Hope **Closed in 48 of 104 weeks of 2024–25**, at 167–239% of normal traffic. The
  capped level reads as normal, but the gap (−0.85: containers diverted there more than tankers)
  is closest to the Closed state's −0.63. Section 8.3 of the strategy doc, which says the Cape
  "now scores clearly Normal", is wrong. Checked by running the PR head's own code.
- **The gap could set the state on its own.** Tsugaru was Reduced at 107% of normal traffic.
- **The states took their meaning from whichever episodes were in the data.** Fitted on data up
  to the end of 2025, the "Closed" state sat at **60%** of normal. A real closure state only
  exists because of Hormuz 2026. Transitions never seen in the data came out at about 0
  (Closed → Reduced 0.000), so the outlook could not show a partial reopening.

## 2. The change

| | First model | Now |
|---|---|---|
| Inputs | level (capped at +35%), gap | level only (no cap) |
| State centres | fitted | fixed: 100%, 50%, 10% of normal traffic |
| Level variance | one per state | one shared variance (fitted, sd 0.18) |
| Transitions | fitted, may be 0 | fitted, at least 0.001 a week each |

With one shared variance, the state from a week's traffic alone is a plain band:
**Normal above 71% of normal, Reduced 22–71%, Closed below 22%**. Lower traffic can never give a
milder state. Persistence (memory) can still hold a state for a week or two across a cut-off. The
gap is now reported as `ship_mix` ("containers at 82% and tankers at 42% of normal (tankers down
more)"), worked out from the counts.

API changes (`assess`):

- The state bands in `notes` and `method_notes` are read from the fitted model. They were
  hardcoded as "~60%" and "~6%".
- `explanation` compares the state with the **runner-up** state, not always with Normal.
- `outlook` keys are `P_<state>_at_week_<h>`, with a `meaning` that says the strait may leave
  and return in between. Unless the state is already Closed, it adds `P_closed_at_week_13`.
- `container_tanker_gap` is replaced by `ship_mix`. The tool schema in `agent/tools.py` is
  updated to match.

## 3. Results: first model (V0) against the new one (V4)

`eval/strait_risk_variants.py` also runs V1 (fitted centres with a shared variance), plus the
floor at 0.005. Those results are in its output.

### Checks that have a right answer

| Check | V0 | V4 |
|---|---|---|
| Closed weeks with traffic ≥ 25% of normal, all 28 straits | 146 | **0** |
| Reduced weeks with traffic ≥ 100% | 9 | **0** |
| Inversions (less traffic gives a milder state this week) | 387 | **0** |
| False alarms, calm periods, 8 training straits | 0.6% | **0.0%** |
| False alarms, calm periods, the other 20 straits | 4.1% | **2.6%** |
| Leave one training strait out of the fit: weeks that change state | 17.6% | **0.1%** |
| Fit to data up to 2025, Hormuz 2026 called | Closed, but that "Closed" is 60% traffic | Closed 38 of 41 weeks, state centred on 10% |

### Episodes (weeks Normal/Reduced/Closed, first flag after the start)

| Episode | Expected | V0 | V4 |
|---|---|---|---|
| Ever Given, Suez 2021 | brief Closed | 1/0/1, +5 d | 1/0/1, +5 d |
| Panama drought 2023–24 | Reduced | 37/25/0, +148 d | 42/20/0, +169 d |
| Red Sea, Bab el-Mandeb | Reduced, persistent | 5/155/0, +35 d | 10/150/0, **+70 d** |
| Red Sea, Suez | Reduced, persistent | 7/153/0, +49 d | 18/142/0, **+126 d** |
| Israel–Iran Jun 2025, Hormuz | Normal | 3/0/0 | 3/0/0 |
| Hormuz closure 2026 | Closed | 1/0/40, +7 d | 1/2/38, +7 d |
| Cape diversion surge 2024–25 | Normal | 56/0/**49** | 105/0/0 |
| Bosporus since Jun 2026 | Reduced | 7/19/**1** | 10/17/0 |
| Tsugaru since Sep 2026 | Normal | 8/**6**/0 | 13/1/0 |

V0 is the model as in the PR, with `LEVEL_CAP`. Its Cape weeks are Closed because of the gap.

### Current states (week ending 6 Dec 2026) that change

| Strait | Traffic vs normal | V0 | V4 |
|---|---|---|---|
| Bosporus | 35% | Closed, risk 100 | Reduced, risk 50 |
| Tsugaru | 107% | Reduced, risk 40 | Normal, risk 0 |
| Magellan | 87% | Reduced, risk 46 | Normal, risk 0 |
| Ombai | 86% | Reduced, risk 28 | Normal, risk 1 |
| Suez | 77% | Reduced, risk 46 | Reduced, risk 39 |

## 4. What gets worse

- **Red Sea onset is flagged later:** Bab el-Mandeb +70 d against +35 d, Suez +126 d against
  +49 d. Before the crisis, both ran at about 120% of the 2019–23 baseline, because the baseline
  has no trend. The first drops, to 90% and then 70–85%, were already a 25–40% fall from recent
  traffic, but still above the 71% cut-off. V0 flagged them early through the gap feature
  (tankers holding up). The real fix is a baseline that follows recent traffic. That's now done in
  `strait-model-learned-baseline.md`, which brings these to +49 d and +70 d.
- **Panama: 20 Reduced weeks instead of 25.** Drought caps took the canal to 60–80% of normal,
  close to the cut-off.
- **Hormuz:** two weeks in late June / early July 2026 at 32% and 26% of normal are now
  Reduced, not Closed. That's consistent with the bands, but it resets `weeks_in_state`
  (22 now, against about 40 since March).
- **A single-week dip to 52–57% is called Normal** in 31 strait-weeks: typhoon weeks and
  low-traffic straits. This is persistence doing its job, but it is a judgment call.
- **The centres 100/50/10% and the floor 0.001 are choices, not data.** The cut-offs follow from
  them: √(1×0.5) = 71% and √(0.5×0.1) = 22%. Moving Reduced to 60% would put the cut-off at
  about 77% and flag the Red Sea sooner. I did not tune it, to avoid fitting to the test cases
  again. Raising the floor from 0.001 to 0.005 changes almost nothing (see the eval output)
  except that typical Normal durations drop to about 100 weeks.

## 5. Not changed

- The calm-period baseline without a trend (review item 11). It was the main cause of the slower
  Red Sea flags; since replaced (see `strait-model-learned-baseline.md`).
- `assess_chokepoint_risk` still drops the strait-specific `notes` (review item 2).
- The text of `strait-openness-strategy.md` still describes the first model.
