# Rules, a learned model, or both? Catching faulty meter readings in 200 real buildings

Haseeb Ur Rehman, December 2026. Code and data steps: see `README.md`. Built with help from an AI coding assistant (Claude).

## 1. Why this matters
Energy forecasts, bills and building dashboards are only as good as the meter data they receive. Most data pipelines check that data with hand-written rules: no negative values, no long runs of zeros, no frozen readings. Rules are cheap and easy to explain, but they only find faults someone thought of in advance. A learned model of "normal" consumption can find faults that break the usual pattern, but it costs more and is harder to explain. This study asks a practical question: **for each kind of fault, which approach catches it, and is it worth running both?**

## 2. Data and a finding about it
I used the Building Data Genome 2 (BDG2; Miller et al., *Scientific Data*, 2020): hourly electricity readings from university and public buildings, 2016–2017, with site weather.

BDG2 publishes a "raw" and a "cleaned" version. Comparing them showed that the cleaning step did only one thing: it removed the 1,159,758 readings that were exactly zero; no other value differs. Spikes, frozen readings and dead meters were left in. So the cleaned file can't be used as an answer key (a single "value is zero" rule would score perfectly), and it is not as clean as its name suggests. I therefore **injected faults with known positions** into the 2017 data and scored each method against them.

I kept meters with at least 95% of hours present in both years and weather data for their site, and screened out near-dead meters using 2016 only. That left 770 meters, split at random into 60 for tuning and 200 for the final test.

## 3. Method
- **Faults injected into 2017** (two of each per meter): spikes, stuck values (12–72 h), zero runs (6–48 h), drift (the level scaled up or down by 25–60% for 1–3 weeks) and time shifts (the daily profile moved by 3–6 hours for 3–7 days).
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

Time shifts remain the weak point for every method: about half are caught, and only around 12% of shifted hours are flagged. A check that compares each day's profile with the previous days would be the natural next step.

## 5. What the rules find in the published "cleaned" data
Running the frozen rules on BDG2's cleaned file (260 meters, two years, no injection) flagged 2.3% of hours:
- **Dead meters left in the data.** Stuck-value flags cover 100,339 hours in 84 meters. The worst are at one site: one meter reads about zero for 6,383 hours in a row (about 266 days) from March 2017, another for 5,663 hours from May 2017. Anyone training a forecast on the cleaned file would be learning from these.
- **Spikes need care.** Of 12 randomly chosen spike flags I inspected, about 3 looked like real glitches, about 4 looked like false alarms on recurring peaks or very variable loads, and about 5 were unclear. On its own, the spike rule would need a check for recurring daily peaks.

The same broken meters explain why false alarms are uneven: pooled over all hours, 4.7–6.4% of "normal" 2017 hours are flagged, because 17 of the 200 test meters are really faulty for long stretches.

## 6. Limitations
- The injected faults follow simple shapes; real faults are messier, so the numbers are a guide rather than a promise.
- "Normal" data contains real faults, which overstates false alarms for some meters.
- The combined method's stuck rule (12 hours) matches the shortest injected stuck fault, so tuning partly learned the injection design.
- Every chosen threshold is at the low edge of its grid.
- The false-alarm limit is on the median building; 29–83 of the 200 test buildings exceed 1%, and the methods are not compared at equal false-alarm rates.
- Meters were selected partly on 2017 coverage, and each split has a single random draw of faults.
- One dataset of mostly university and public buildings.

## 7. Takeaway
For a production data pipeline, rules should stay as the first line of defence, because they are reliable and explainable on shape faults. A learned model is worth adding for level and timing faults that rules cannot express. And published "cleaned" datasets deserve their own quality check before anyone trusts them.
