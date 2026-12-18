# Rules, a learned model, or both? Catching faulty meter readings in real buildings

Haseeb Ur Rehman, December 2026 (revised 8 Dec 2026 after a second review; section 11 added 18 Dec 2026). Code and data steps: see `README.md`. Built with help from an AI coding assistant (Claude).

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
- **"Drift" is a step** in the main test. A slow ramp, which is what sensor drift usually looks like, is caught less often (section 10).
- **The mean weighs five chosen fault types equally.** A different menu, or weights by how common each fault is in practice, would change the means.
- **Faulty hours are 11.6% of the test data**, far more than in a real pipeline, so precision would be much lower in practice.
- The combined method's frozen stuck rule (12 hours) matches the shortest injected stuck fault, so tuning partly learned the injection design (re-tuning on the stricter score chose 6 hours).

**Of the comparison**
- Every chosen threshold is at the low edge of its grid.
- The false-alarm limit is on the median building; 29–83 of the 200 test buildings exceed 1%. Section 9 compares the methods at equal false-alarm rates.
- One threshold is shared by all meters, although the model fits some meters much less well than others.
- The model learns time of year from a single training year, and is trained on 2016 data that was not cleaned of its own faults.
- The score counts faults caught; it doesn't measure how quickly a fault is caught or how many separate false alarms a person would have to review.
- Meters were selected partly on 2017 coverage, and each split has a single random draw of faults.

**Of the data**
- "Normal" data contains real faults, which overstates false alarms for some meters.
- **The near-dead screen hides hard cases.** It removed 213 meters using the same "unchanged from the hour before" signal as the stuck rule. On their 2017 data the frozen rules flag a median of 3.6% of hours, and 151 of them are above the 1% limit, so the test set is easier than the full population.
- One dataset of mostly university and public buildings.

## 8. Real, hand-labelled anomalies: LEAD1.0
Injected faults only show what a method does on faults I designed. LEAD1.0 (Gulati & Arjunan, 2022) has people's labels for every hour of 2016 in 200 ASHRAE buildings, all of which are BDG2 meters. `lead_score.py` runs the **frozen settings, with nothing tuned on LEAD**, on 198 of them (2 lack enough 2017 data): 1.63 million hours, of which 2.3% are labelled, in 5,746 anomaly events. Because LEAD labels 2016, the model and the profile are fitted on 2017 and predict 2016, so training and scoring years stay apart.

Two things about the data had to be handled first. LEAD's reading column matches BDG2's raw file except that unlabelled zeros were blanked, and in 7,217 labelled hours where the meter read 0 the reading column holds 1.0, the label value. So I score BDG2's true readings against LEAD's labels, and only on hours LEAD's annotators saw.

| Real anomalies (198 buildings) | Rules | Model | Profile | Rules + model | Rules + profile |
|---|---|---|---|---|---|
| Events caught | 0.74 | 0.67 | 0.59 | **0.82** | **0.84** |
| … by chance (flags moved one week) | 0.12 | 0.15 | 0.13 | 0.19 | 0.20 |
| Labelled hours flagged | 0.68 | 0.33 | 0.29 | 0.69 | 0.74 |
| Precision (flagged hours that are labelled) | **0.39** | 0.08 | 0.07 | 0.15 | 0.14 |
| False alarms, median building | **0.16%** | 1.75% | 0.53% | 1.77% | 1.64% |
| Buildings above 1% false alarms | **49** | 122 | 90 | 122 | 114 |

| Events caught, by kind of real anomaly | Share of events | Rules | Model | Rules + model |
|---|---|---|---|---|
| Single hour | 48% | 0.76 | 0.78 | 0.88 |
| Longer, not flat or zero ("other") | 35% | 0.57 | 0.59 | 0.76 |
| Stuck (flat for 3+ hours) | 11% | 0.99 | 0.25 | 0.57 |
| Zero runs | 7% | 1.00 | 0.91 | 1.00 |

What carries over from the injected test, and what doesn't:
- **The pattern holds.** Rules catch flat and zero runs almost perfectly and the model barely does; on the longer anomalies that are neither, the combination does clearly better than either alone (0.76 against 0.57 and 0.59). Combining raises events caught by +0.05 to +0.11 over rules alone (95% interval, resampling buildings).
- **The gain is smaller and costs more.** It came with ten times the false alarms: the model's thresholds, tuned to flag 1% of normal hours, flag 1.75% on the median real building, and precision falls from 0.39 to 0.15. Part of the extra catch is chance, since the combination flags many more hours (chance level 0.19 against 0.12).
- **On real data the rules are the best single method:** more events caught than the model (+0.01 to +0.13), far higher precision, and the fewest buildings over the false-alarm limit.
- **The combined method's 12-hour stuck rule hurts here:** real stuck runs are often shorter, so it catches 0.57 of them against 0.99 for the 6-hour rule. Rules + profile, which kept the 6-hour rule, does as well as rules + model overall (difference −0.003 to +0.05).
- **The profile again gets most of the model's value** at a third of its false alarms (events caught −0.05 to −0.11 against the model).
- On the 21 of our 200 test meters that LEAD labels, the picture is the same (rules 0.70, rules + model 0.86, rules precision 0.92).

Caveats: LEAD's labels are one team's judgement, and unlabelled hours can still hold faults, which makes precision look worse than it is. The model here is trained on 2017 rather than 2016, the reverse of the main study. Section 9 tunes on LEAD itself and compares the methods at equal false-alarm rates.

## 9. Tuned on real labels, and compared at equal false alarms
Two questions remained after section 8: do the methods do better when their thresholds are set on real labels, and does the combination still win when every method is allowed the same number of false alarms?

**Tuned on half of LEAD, tested on the other half** (`lead_tune.py`). Within each site, half the buildings were used for tuning and half for the test (102 and 96 buildings; seed fixed beforehand; test run once), with the same objective as before: the most events caught while the median tuning building has at most 1% of normal hours flagged. The grids were widened at the edges where the frozen settings had landed.

| Real anomalies, 96 test buildings | Rules | Model | Profile | Rules + model | Rules + profile |
|---|---|---|---|---|---|
| Events caught, tuned on LEAD | 0.81 | 0.67 | 0.66 | **0.88** | 0.87 |
| Events caught, frozen settings | 0.76 | 0.72 | 0.66 | 0.84 | 0.86 |
| False alarms, median test building (tuned) | 0.80% | 1.49% | 1.24% | 1.27% | 1.48% |

- **Tuning on real labels helps the rules most** (+0.04 to +0.08). The real faults call for a more sensitive spike rule (threshold 4 instead of 8) and a 4-hour stuck rule.
- **The combination still adds +0.04 to +0.09** over rules alone. On whole new sites the gain is less certain: +0.05 to +0.09 in one direction, −0.004 to +0.03 in the other.
- **False-alarm limits don't carry over to new buildings** for the model: tuned to 1%, it flags 1.49% on the test half.
- The chosen spike threshold, 4, is again the lowest value in its grid.

**Equal false alarms** (`equal_fa.py`). Each method was tuned at six limits, from 0.1% to 5% of normal hours on the median building, and every chosen setting was tested on held-out buildings: the 200 injected-fault test meters, and the 96 LEAD test buildings.

![Share of faults caught against false alarms, per method](results/equal_fa.png)

- **On injected faults, the combination wins at every false-alarm rate.** Rules alone stop at 0.68 however much they are allowed to flag; rules + model reach 0.77 at the same 0.5% (difference +0.07 to +0.10 at the 0.5% limit) and 0.82 at 1%.
- **On real faults, it depends on how many false alarms are acceptable.** Up to about 0.5% of hours, rules alone are as good as either combination (0.81 at 0.54%, against 0.78 at 0.46% for rules + model and 0.80 at 0.36% for rules + profile; at the 0.25% limit the difference is −0.02 to +0.02). Beyond that the rules level off at about 0.82, and only the combinations keep rising: 0.88 at 1.3%, 0.90 at 2.9%, 0.94 at 6.5%.
- **On real faults the profile is as good as the learned model** at every false-alarm rate (the two curves overlap). On injected faults the model is ahead above about 0.2%.

So the injected test overstated the case for combining, because it rewarded catching faults the rules can't see at all. On real data, most anomalies are ones a well-tuned rule set catches, and an expected-value check pays off only for teams that can review more than about one flagged hour in a hundred.

## 10. Added 8 Dec 2026: flags in plain words, ramp drift, and a window-only time-shift test
**Which check fired, and a one-page report per building** (`explain.py`, `results/explain.json`, `results/flag_reports/`). A flag helps only if the person who gets it knows why it was raised and what to check. The rules were split into one mask per rule (the combined flags are unchanged, checked on all 800 test series), so every flag now names its check. With the frozen rules + model settings, on the 200 test meters (new flags only):

| Caught faults: share where each check fired | Frozen reading | Run of zeros | One-hour spike | Far from expected, one hour | Far from expected, 24 h |
|---|---|---|---|---|---|
| Spikes (376 caught) | 0 | 0 | 0.99 | 0.97 | 0 |
| Stuck values (384) | 1.00 | 0 | 0.04 | 0.29 | 0.03 |
| Zero runs (380) | 0 | 1.00 | 0.03 | 0.79 | 0.45 |
| Drift (249) | 0 | 0 | 0.04 | 1.00 | 0.43 |
| Time shifts (187) | 0.04 | 0 | 0.24 | 0.91 | 0.05 |

The one-hour check, not the 24-hour window, catches nearly all the drift and time shifts. On the real 2017 readings, 71% of flagged hours come from the frozen-reading rule, and many of those are real dead meters rather than false alarms.

For a facility manager, each building gets a one-page report from its real 2017 readings: hours flagged, which check raised them, every long flagged stretch in one sentence ("The reading stayed at about 476.0 kWh for 35 hours without changing, where about 515 kWh an hour was expected"), and what to check first. Three examples are in `results/flag_reports/`: the building with the most flags (`Lamb_education_Hubert`, 85% of hours, a meter reading about 0.005 kWh from May to the end of the year although it passed the 2016-only screen), a typical one (`Eagle_education_Norah`, 0.7%, two frozen stretches of 13 and 35 hours) and one with a single flag. In 2017, 15 of the 200 test buildings have no flag and the median building has 0.71% of hours flagged.

Writing the sentences found a pattern the scores had hidden. That single flag (`Hog_office_Gustavo`) is 02:00 on 5 November 2017, the night US clocks went back, where an hour reads about twice its neighbours: two hours of use logged as one. Across the 200 buildings, 27 of the 2,184 spike hours fall on that night (27 buildings), against about 5 expected by chance on all four clock-change nights together; none fall on the spring or European change nights. The report now says so when a spike falls on such a night. A pipeline should handle clock changes before the spike rule runs.

**Ramp-shaped drift** (`fault_tests.py`, `results/fault_tests.json`). The same 400 drifts were injected into the 200 test meters twice, at the same places and to the same final level: once as a step, once as a ramp from the normal level. With the frozen settings (new flags only):

| Drift caught | Rules | Model | Rules + model |
|---|---|---|---|
| Step | 0.05 | 0.60 | 0.59 |
| Ramp | 0.03 | 0.49 | 0.48 |

Ramps are caught less often (rules + model: −0.15 to −0.08), and the ones caught are flagged a median of halfway through the ramp, when the level is already about 20% off. A slow drift needs a check over weeks, not hours.

**Time shifts, seen only by a 24-hour window.** Section 5 could not test the size-of-error window fairly, because the one-hour check did the work. Here only time shifts (400) are injected and each window is tuned alone on the tuning meters:

| Time shifts caught, window only | Limit 0.5% | 1% | 2% | 5% |
|---|---|---|---|---|
| 24-h average of signed errors | 0.05 | 0.07 | 0.11 | 0.15 |
| 24-h average of error size | 0.12 | 0.18 | 0.24 | 0.30 |

Averaging the size of the errors does see time shifts that the signed average misses (+0.08 to +0.15 at the 1% limit), as the review expected. But a window alone still catches few: the combined method's one-hour check catches about half. (The test buildings flagged fewer clean hours than the tuning buildings, 0.3% at the 1% limit, so the limits were not reached.) A check designed for timing, such as comparing each day's profile with the day before, remains the next step for time shifts.

## 11. Added 18 Dec 2026: models that learn from the real labels
Every method so far is a rule or a forecast with a threshold; none learns what an anomaly looks like. With LEAD's hourly labels, a model can learn from some buildings and be tested on others (`learned_detectors.py`, `results/learned_detectors.json`).

**Set-up.** A classifier (gradient-boosted trees) gives each hour a probability of being anomalous, from 18 scale-free inputs computed per building: the reading relative to the meter's spread and to its weekly median, changes to the neighbouring hours, how long the value has been unchanged or zero, 24-hour spread and mean, missing hours nearby, the earlier model and profile scores, hour and weekday. It learns only from the 102 tuning buildings' labels. Its threshold is chosen on out-of-fold probabilities, so no tuning building is scored by a model that saw its labels, with the usual objective (most events caught, median building at most 1% false alarms) and at the six limits of section 9. Model settings were fixed by hand before any run. Also tested: the classifier combined with the rules, and an isolation forest per building, which uses no labels (only its threshold is tuned). Several inputs look up to 12 hours ahead, so this is an after-the-fact check, like the 24-hour window.

| Real anomalies, 96 test buildings, limit 1% | Events caught | Precision | False alarms, median building |
|---|---|---|---|
| Rules (tuned on LEAD) | 0.81 | 0.23 | 0.80% |
| Rules + model (tuned on LEAD) | 0.88 | 0.13 | 1.27% |
| Isolation forest | 0.86 | 0.42 | 0.87% |
| Classifier | 0.91 | 0.30 | 1.08% |
| Classifier + rules | 0.94 | 0.25 | 1.34% |

![Labelled events caught against false alarms](results/learned_detectors.png)

**Same sites: the classifier wins at every false-alarm rate.** At the 1% limit the classifier catches more events than the rules (+0.05 to +0.14, 95% interval, resampling buildings), and classifier + rules more than rules + model (+0.03 to +0.08), with higher precision than either. At 0.1% false alarms the classifier catches 0.79 of events against 0.71 for the rules (+0.01 to +0.15), at precision 0.53 against 0.37. With the rules tuned the same way at each of the six limits, the classifier's 95% interval is above zero at every one; the narrowest is at 0.25% (+0.003 to +0.105). The 1% comparison lets the classifier end slightly above the limit on the test buildings (1.08%, the rules 0.80%), so it was also compared with fewer false alarms than the rules: at its 0.5% setting (0.58% on the test buildings) it still catches 0.88 of events against 0.81 (+0.02 to +0.11). Section 9 found that at low false-alarm rates nothing beat the rules; a model that learns from labels does.

**New sites: not reliable.** Tuned on one group of whole sites and tested on the other, the result depends on the direction. In one, the classifier is no better than the rules (−0.04 to +0.01) and classifier + rules only slightly better (+0.01 to +0.04), level with rules + model. In the other, the classifier is clearly better (+0.10 to +0.19). Labels from buildings like the ones being watched matter.

**What it learned.** Shuffling one input at a time on the test buildings, the run of unchanged readings matters most by far (average precision falls from 0.68 to 0.25), followed by the changes to the neighbouring hours; the forecast-based scores add little. Much of the gain is therefore a better-set, better-combined version of what the rules already check, fitted to how LEAD's annotators mark anomalies. A pipeline with other fault types, or other labelling habits, would need its own labels.

**Isolation forest.** Without any labels it reaches the highest precision at low rates (0.78 at 0.1%), but up to 0.5% it catches no more events than the rules (at 0.1%, 0.68 against 0.71; −0.09 to +0.02); from 1% on it catches more (+0.004 to +0.086 at 1%). It is the option when no labels exist.

## 12. Takeaway
For a production data pipeline, rules should stay as the first line of defence: on real, hand-labelled anomalies they are the best of the hand-set methods, with the highest precision among them, and at low false-alarm rates no hand-set method beats them. Their thresholds are worth setting on real labels, which made them noticeably more sensitive. If the team can review more flags, about 1% of hours or more, adding a check against an expected value catches 5–10 percentage points more anomalies, and on real data a simple weekday-hour profile does that as well as a learned model. Thresholds must be set on real data from similar buildings, and checked on new sites. Where real labels exist for similar buildings, a classifier trained on them catches more at every false-alarm rate, mostly by learning the frozen-reading pattern better than a fixed rule (section 11); on new sites its gain is not reliable, so it complements the rules rather than replacing them. Published "cleaned" datasets, and labelled ones, deserve their own quality check before anyone trusts them.

## 13. Next steps
Handle clock changes before the rules run; a check over weeks for slow drift and a day-to-day profile check for time shifts; facility managers reading the one-page reports (whether a flag is understood and acted on needs real people, and has not been done); repeating the injection over several seeds; and the full LEAD1.0 release (1,000+ buildings), if it becomes available.

## Design choices and why
| Choice | Why | What the review found |
|---|---|---|
| Inject faults with known positions | The published cleaned file is not an answer key | Necessary, but it overstated the case for combining: on real labels, at low false-alarm rates, rules alone are as good |
| Five fault types, two each per meter | Covers shape, level and timing faults | Equal weights over a chosen menu; spikes too easy; drift only as a step (a ramp, tested in section 10, is caught less often) |
| Tune on 60 meters, freeze, test once on 200 | Prevents tuning on the test set | Sound; re-tuning with the stricter score chose nearly the same settings |
| False-alarm limit on the median building | A pooled limit was impossible because of broken meters | One limit hides the trade-off; curves at six limits (section 9) show it |
| Score "new flags only" as well | Long faults can be caught by chance flags | Necessary; it changes rules-on-drift from 19% to 3% |
| Gradient boosting with weather | Learns usage patterns without hand rules | A weekday-hour profile gets about three-quarters of its drift detection |
| 24-hour window of signed errors | Catches level changes that single hours miss | Cannot see time shifts; the size-of-error version sees more of them when tested alone (section 10), but the one-hour check does most of the work |
| Paired bootstrap over buildings | Buildings are the independent units | Sound; fault draws are not resampled |
| Classifier trained on LEAD labels (section 11) | Rules and forecasts never learn what an anomaly looks like | Wins on new buildings of the same sites at every false-alarm rate; on new sites only in one of two directions |

## Review notes (8 Dec 2026)
A second review led to `extension.py` (section 5), `review_checks.py` (spike sizes, prevalence, raw zeros, the near-dead screen; `results/review_checks.json`), the reframing in section 1 and the grouped limitations. The real-label test on LEAD1.0 (`lead_score.py`, section 8), tuning on LEAD and the equal-false-alarm comparison (`lead_tune.py`, `equal_fa.py`, section 9) followed the same day, then the plain-words flag report, the ramp drift and the window-only time-shift test (`explain.py`, `fault_tests.py`, section 10). The learned detectors (`learned_detectors.py`, section 11) were added on 18 Dec 2026. The frozen settings and the main test result are unchanged.
