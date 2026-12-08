# Rules, a learned model, or both? Catching faulty meter readings in 200 real buildings

Haseeb Ur Rehman, December 2026 (revised 8 Dec 2026 after a second review). Code and data steps: see `README.md`. Built with help from an AI coding assistant (Claude).

## 1. Why this matters
Energy forecasts, bills and building dashboards are only as good as the meter data they receive. Most data pipelines check that data with hand-written rules: no negative values, no long runs of zeros, no frozen readings. Rules are cheap and easy to explain, but they only find faults someone thought of in advance. A learned model of "normal" consumption can find faults that break the usual pattern, but it costs more and is harder to explain. This study asks a practical question: **for each kind of fault, which approach catches it, and is it worth running both?**

A clearer way to put the same question, which the second review suggested: rules are **checks on the readings themselves** (is this value possible?), the model is a **check against an expected value** (is this value likely here, now?). The study measures what each kind of check sees.

## 2. Data and a finding about it
I used the Building Data Genome 2 (BDG2; Miller et al., *Scientific Data*, 2020): hourly electricity readings from university and public buildings, 2016–2017, with site weather.

BDG2 publishes a "raw" and a "cleaned" version. Comparing them showed that the cleaning step did only one thing: it removed the 1,159,758 readings that were exactly zero; no other value differs. Spikes, frozen readings and dead meters were left in. So the cleaned file can't be used as an answer key (a single "value is zero" rule would score perfectly), and it is not as clean as its name suggests. Not every zero is a fault, either: 112 of the 200 test meters have some exact zeros in the raw file, 14 of them in more than 1% of hours. I therefore **injected faults with known positions** into the 2017 data and scored each method against them.

I kept meters with at least 95% of hours present in both years and weather data for their site, and screened out near-dead meters using 2016 only. That left 770 meters, split at random into 60 for tuning and 200 for the final test.

## 3. Method
- **Faults injected into 2017** (two of each per meter): spikes, stuck values (12–72 h), zero runs (6–48 h), drift (the level scaled up or down by 25–60% for 1–3 weeks) and time shifts (the daily profile moved by 3–6 hours for 3–7 days). Faulty hours make up 11.6% of the test data.
- **Rules:** negative values, zero runs, stuck values, and spikes (a jump away from both neighbouring hours that is large compared with that week's usual hour-to-hour change).
- **Model:** gradient boosting on hour, weekday, season and temperature, trained on 2016 only. A reading is flagged when it is far from the prediction, either in a single hour or on average over 24 hours.
- **Both:** a reading is flagged if either method flags it.
- **Fair comparison:** each method got its best settings from a fixed grid on the tuning meters, under the same limit: on the median building, at most 1% of normal hours flagged. The settings were saved, with a checksum, before the test meters were touched, and the test was run once.

## 4. Results
On the 200 test buildings:

| Share of faults caught | Rules | Model | Both |
|---|---|---|---|
| Spikes | 0.99 | 0.97 | 1.00 |
| Stuck values | 1.00 | 0.34 | 1.00 |
| Zero runs | 1.00 | 0.81 | 1.00 |
| Drift | 0.19 | 0.68 | 0.70 |
| Time shifts | 0.17 | 0.47 | 0.52 |
| **Mean** | **0.67** | **0.66** | **0.84** |
| False alarms, median building | 0.1% | 0.6% | 0.7% |

![Share of faults caught per fault type](results/event_recall.png)

The two approaches fail in opposite places. Rules catch almost every fault with a fixed shape (partly by construction: the injected zeros are exactly 0 and the stuck values exactly constant) and miss most faults that look normal but sit at the wrong level or time. The model is the reverse: a frozen reading near the expected level looks normal to it. Running both raises the mean share of faults caught from 0.67 to 0.84 (+0.16 to +0.20, 95% interval from resampling buildings); rules and the model alone are tied. Against rules alone, the gain on drift is +0.46 to +0.57 and on time shifts +0.30 to +0.41, while the median false-alarm rate stays under 1%.

**A correction found in review.** This score counts a fault as caught if any flag falls in its window, and long faults can be "caught" by flags that would have been there anyway. On the un-injected data that chance is 19% for the rules on drift. Counting only flags the fault itself caused (same frozen settings, rescored afterwards), the rules catch 3% of drifts, the model 63% and both 62%; the means become 0.60, 0.60 and 0.79. The conclusion holds and the contrast is sharper; I report both scores.

Time shifts remain the weak point for every method: about half are caught, and only around 12% of shifted hours are flagged.

## 5. Follow-up experiment: is it the machine learning, or just having an expected value?
The second review asked two questions, tested in `extension.py`. Every method was **tuned again** on the 60 tuning meters with the stricter score, under the same false-alarm limit, and applied once to the 200 test meters (`results/extension.json`):

| Share of faults caught (new flags only) | Spikes | Stuck | Zeros | Drift | Shifts | Mean | False alarms, median building |
|---|---|---|---|---|---|---|---|
| Rules | 0.95 | 0.96 | 0.96 | 0.03 | 0.12 | 0.60 | 0.06% |
| Learned model | 0.92 | 0.28 | 0.76 | 0.63 | 0.42 | 0.60 | 0.63% |
| Weekday × hour profile from 2016 (no weather, no ML) | 0.84 | 0.23 | 0.64 | 0.47 | 0.31 | 0.50 | 0.17% |
| Rules + learned model | 0.94 | 0.96 | 0.95 | 0.62 | 0.47 | 0.79 | 0.71% |
| Rules + profile | 0.92 | 0.95 | 0.94 | 0.47 | 0.37 | 0.73 | 0.47% |

- **Re-tuning chose the same settings** as the frozen run for the rules and the model. For rules + model it chose a 6-hour stuck rule instead of 12 hours, with the same mean (0.79). So the main result does not depend on how the frozen settings were picked.
- **A plain profile gets most of the way.** Comparing each hour with the median for that weekday and hour in 2016 catches about three-quarters of the drift the learned model catches, at a lower false-alarm rate. Rules + profile reach 0.73 against 0.79 for rules + model. Most of the value is in having an expected value at all; weather and machine learning add the rest.
- **The time-shift blind spot was not fixed.** A time shift keeps each day's energy the same, so the 24-hour average of *signed* errors cancels. Averaging the *size* of the errors instead should see it, but it changed nothing (0.603 vs 0.602), because tuning put the 24-hour threshold high (4–6) and the single-hour threshold at the edge of its grid (5). A fair test needs a setup where the window check works alone.

## 6. What the rules find in the published "cleaned" data
Running the frozen rules on BDG2's cleaned file (260 meters, two years, no injection) flagged 2.3% of hours:
- **Dead meters left in the data.** Stuck-value flags cover 100,339 hours in 84 meters. The worst are at one site: one meter reads about zero for 6,383 hours in a row (about 266 days) from March 2017, another for 5,663 hours from May 2017. Anyone training a forecast on the cleaned file would be learning from these.
- **Spikes need care.** Of 12 randomly chosen spike flags I inspected, about 3 looked like real glitches, about 4 looked like false alarms on recurring peaks or very variable loads, and about 5 were unclear. On its own, the spike rule would need a check for recurring daily peaks.

The same broken meters explain why false alarms are uneven: pooled over all hours, 4.7–6.4% of "normal" 2017 hours are flagged, because 17 of the 200 test meters are really faulty for long stretches.

## 7. Limitations
**Of the fault injection**
- The injected faults follow simple shapes; real faults are messier, so the numbers are a guide rather than a promise.
- **Spikes are easy.** The median injected spike is 5 times the rules' threshold and 2.5 times the model's, so near-perfect spike scores say little about small spikes.
- **"Drift" is a step.** The level changes at once and stays changed. A slow ramp, which is what sensor drift usually looks like, would be harder to catch; it is not tested.
- **The mean weighs five chosen fault types equally.** A different menu, or weights by how common each fault is in practice, would change the means.
- **Faulty hours are 11.6% of the test data**, far more than in a real pipeline, so precision would be much lower in practice.
- The combined method's frozen stuck rule (12 hours) matches the shortest injected stuck fault, so tuning partly learned the injection design (re-tuning on the stricter score chose 6 hours).

**Of the comparison**
- Every chosen threshold is at the low edge of its grid.
- The false-alarm limit is on the median building; 29–83 of the 200 test buildings exceed 1%, and the methods are not compared at equal false-alarm rates.
- One threshold is shared by all meters, although the model fits some meters much less well than others.
- The model learns time of year from a single training year, and is trained on 2016 data that was not cleaned of its own faults.
- The score counts faults caught; it doesn't measure how quickly a fault is caught or how many separate false alarms a person would have to review.
- Meters were selected partly on 2017 coverage, and each split has a single random draw of faults.

**Of the data**
- "Normal" data contains real faults, which overstates false alarms for some meters.
- **The near-dead screen hides hard cases.** It removed 213 meters using the same "unchanged from the hour before" signal as the stuck rule. On their 2017 data the frozen rules flag a median of 3.6% of hours, and 151 of them are above the 1% limit, so the test set is easier than the full population.
- One dataset of mostly university and public buildings.

## 8. Takeaway
For a production data pipeline, rules should stay as the first line of defence, because they are reliable and explainable on shape faults. A check against an expected value is worth adding for level and timing faults that rules cannot express, and a simple weekday-hour profile already captures most of that value; a learned model adds the rest. Published "cleaned" datasets deserve their own quality check before anyone trusts them.

## 9. Next step
BDG2's buildings also appear in the LEAD1.0 dataset, which has **hand-labelled anomalies**: 259 of the 260 meters here map to it through `building_id_kaggle`. Scoring the frozen methods on those real labels would replace the injected faults with real ones, and is the most valuable next step (it needs a download).

## Design choices and why
| Choice | Why | What the review found |
|---|---|---|
| Inject faults with known positions | The published cleaned file is not an answer key | Necessary; real labels (LEAD1.0) are the next step |
| Five fault types, two each per meter | Covers shape, level and timing faults | Equal weights over a chosen menu; spikes too easy; drift only as a step |
| Tune on 60 meters, freeze, test once on 200 | Prevents tuning on the test set | Sound; re-tuning with the stricter score chose nearly the same settings |
| False-alarm limit on the median building | A pooled limit was impossible because of broken meters | Sound as a target, but methods differ in how many buildings break it |
| Score "new flags only" as well | Long faults can be caught by chance flags | Necessary; it changes rules-on-drift from 19% to 3% |
| Gradient boosting with weather | Learns usage patterns without hand rules | A weekday-hour profile gets about three-quarters of its drift detection |
| 24-hour window of signed errors | Catches level changes that single hours miss | Cannot see time shifts; the size-of-error version needs a fair test |
| Paired bootstrap over buildings | Buildings are the independent units | Sound; fault draws are not resampled |

## Review notes (8 Dec 2026)
A second review led to `extension.py` (section 5), `review_checks.py` (spike sizes, prevalence, raw zeros, the near-dead screen; `results/review_checks.json`), the reframing in section 1, the grouped limitations and the next step in section 9. The frozen settings and the main test result are unchanged.
