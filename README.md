# When should rules give way to a learned model? Meter-data quality on 200 real building meters

Hand-written data-quality rules, a learned weather-and-calendar model, and the two combined are compared on hourly electricity meters from the Building Data Genome 2 (BDG2). Each method has to find faulty readings without raising too many false alarms.

**Status:** done (8 Dec 2026, revised the same day after a second review; written report: [REPORT.md](REPORT.md)). The code was written with an AI coding assistant (Claude); see "How this was built".

## Question
Production data pipelines need checks that catch broken meter readings before they reach forecasts, bills or dashboards. Rules are cheap and explainable, while learned models can see faults that break the usual pattern. **Which faults does each one catch, and does combining them pay off?**

## Data
- **BDG2** (github.com/buds-lab/building-data-genome-project-2): hourly electricity for 1,578 meters, 2016–2017. The `raw` and `cleaned` files were downloaded on 8 Dec 2026; checksums are in `data/SHA256SUMS`, and the data itself is not in this repo.
  - Cite: Miller et al., *Scientific Data* 7, 368 (2020). Licence: Creative Commons Attribution-ShareAlike 4.0 (the repository's LICENSE file). The figures and per-meter CSVs in `results/` are derived from BDG2 and are shared under the same licence.
- **Weather:** BDG2's site weather file (air and dew-point temperature).
- **Real labels:** LEAD1.0, Gulati, M. & Arjunan, P. (2022), *LEAD1.0: A Large-scale Annotated Dataset for Energy Anomaly Detection in Commercial Buildings*, ACM e-Energy '22. Its repository states no licence, so the data is not included here; `results/lead_per_building.csv` holds only counts per building.
- **What BDG2's "cleaned" file changed:** compared with `raw`, it only removed the 1,159,758 readings that were exactly zero; no other cell differs (`data_checks.py`). Spikes and stuck values were left in, so the raw-vs-cleaned difference can't serve as a fair answer key (a "value == 0" rule would score perfectly). **Faults were therefore injected, so the truth is known.**

## Method
1. **Meters:**
   - Keep meters with at least 95% of hours present in both years and weather data for their site.
   - Drop near-dead meters, judged on 2016 only: more than 10% of hours unchanged from the hour before.
   - 770 meters remain (213 were dropped as near-dead).
   - Shuffled with a fixed seed into **60 tuning** and **200 test** meters, with no overlap.
2. **Faults injected into 2017**, two of each type per meter:
   - spike (+4–8 standard deviations, 1 h)
   - stuck value (12–72 h)
   - zero run (6–48 h)
   - drift (×1.3–1.6 or ×0.55–0.75 for 1–3 weeks)
   - time shift (profile moved 3–6 h, for 3–7 days)
3. **Rules:**
   - negative values
   - zero runs
   - stuck values (unchanged for N hours)
   - spikes: a jump away from both neighbouring hours, larger than k times the meter's typical hour-to-hour change that week
4. **Model:**
   - Gradient boosting on hour, weekday, season and temperature, trained on **2016 only**.
   - The residual spread comes from out-of-fold predictions.
   - Flags on a large single-hour residual, or a large 24-hour average residual. The 24-hour window is centred (it looks up to 12 hours ahead), so this is an after-the-fact check, not a real-time one.
5. **Rules + model:** a reading is flagged if either one flags it.
6. **Fair comparison:**
   - On the tuning meters, each method gets its most useful setting, judged as the highest share of faults caught, from a fixed grid.
   - The limit: on the median building, **at most 1% of normal (un-injected) hours flagged**.
   - Those settings were saved (`results/frozen_params.json`, checksum in the audit log) and then applied **once** to the test meters.
7. **Scores:**
   - Share of fault events caught (at least one flagged hour within ±1 h of the event).
   - Share of fault hours flagged, precision, and false alarms on the normal data.
   - 95% intervals for differences by resampling buildings.
8. **Real data, no injection:** the saved rules were run on BDG2's published cleaned data, and random flagged stretches were inspected by eye.

## Results (test set: 200 buildings, settings frozen beforehand)

![Share of faults caught per fault type](results/event_recall.png)

| | Rules | Model | Rules + model |
|---|---|---|---|
| Spikes caught | 0.99 | 0.97 | **1.00** |
| Stuck values caught | **1.00** | 0.34 | **1.00** |
| Zero runs caught | **1.00** | 0.81 | **1.00** |
| Drift caught | 0.19 | 0.68 | **0.70** |
| Time shifts caught | 0.17 | 0.47 | **0.52** |
| **Mean over 5 fault types** | 0.67 | 0.66 | **0.84** |
| False alarms, median building | 0.1% | 0.6% | 0.7% |
| Precision on faulty data | 0.33 | 0.43 | 0.41 |

95% intervals (resampling buildings, paired):
- **Mean over the 5 types:** rules + model beats rules by +0.16 to +0.20, and beats the model by +0.17 to +0.21. Rules and the model alone are **tied** (−0.05 to +0.02).
- **By type, rules + model vs rules:** drift +0.46 to +0.57, time shift +0.30 to +0.41. On spikes there is no clear difference: only 4 of 200 buildings differ.
- **The model alone vs rules:** clearly worse on stuck values (−0.71 to −0.60) and zero runs (−0.24 to −0.14).
- Full table: `results/summary.md`.

### Second scoring, added after review: only flags the fault caused
The score above counts a fault as caught if *any* flag falls in its window. For long faults (drift lasts up to 3 weeks), flags that would have been there anyway can "catch" it by chance. Measured on the un-injected data, that chance is 19% for the rules on drift and 33–40% for the model and the combination. `rescore.py` therefore also counts a fault as caught only when a flag appears in its window that is not there on the clean series. The settings were not touched; this only changes the scoring (`results/rescore.json`).

| Share of faults caught (new flags only) | Rules | Model | Rules + model |
|---|---|---|---|
| Spikes | 0.95 | 0.92 | 0.94 |
| Stuck values | 0.96 | 0.28 | 0.96 |
| Zero runs | 0.96 | 0.76 | 0.95 |
| Drift | **0.03** | 0.63 | 0.62 |
| Time shifts | 0.12 | 0.42 | 0.47 |
| **Mean** | 0.60 | 0.60 | **0.79** |

The conclusion holds, and the contrast is sharper: the rules catch almost no drift (3%, not 19%). Rules + model beats either alone by +0.17 to +0.20 (95% interval).

**What this means:**
- Rules and the model fail in opposite places. Rules catch almost all faults that have a fixed shape (flat line, zeros, single jump), partly by construction: the injected zeros are exactly 0 and the injected stuck values exactly constant, which is what the rules look for. They are nearly blind to faults that keep a normal-looking shape but the wrong level or timing. The model is the reverse: a stuck value that sits near the expected level looks "normal" to it.
- Using both is the clear winner: it keeps the rules' 100% on shape faults and adds most of the model's gain on drift and time shifts, at a median false-alarm rate still under 1%.
- Time shifts stay hard for every method (about half caught, and only 12% of shifted hours flagged). A dedicated check, such as comparing each day's profile with the day before, would be the next step.

**False alarms are uneven.** Pooled over all hours, the normal 2017 data has 4.7% (rules), 5.3% (model) and 6.4% (both) of hours flagged, far above the median building. The cause is a small set of meters that really are broken in 2017: 17 of the 200 test meters have more than 10% of hours flagged by the rules, led by meters at the "Lamb" site that sit at almost exactly zero for most of the year. Those "false alarms" are largely true faults the evaluation can't count as such.

## Follow-up experiment and review checks (8 Dec 2026)
Added after a second review; the frozen settings and the test result above are unchanged. Full write-up: [REPORT.md](REPORT.md), sections 5 and 7.

`extension.py` re-tunes every method on the 60 tuning meters with the stricter score (new flags only), under the same limit, then runs once on the 200 test meters (`results/extension.json`):

| New flags only | Spikes | Stuck | Zeros | Drift | Shifts | Mean | False alarms, median building |
|---|---|---|---|---|---|---|---|
| Rules | 0.95 | 0.96 | 0.96 | 0.03 | 0.12 | 0.60 | 0.06% |
| Learned model | 0.92 | 0.28 | 0.76 | 0.63 | 0.42 | 0.60 | 0.63% |
| Weekday × hour profile (2016, no ML) | 0.84 | 0.23 | 0.64 | 0.47 | 0.31 | 0.50 | 0.17% |
| Rules + learned model | 0.94 | 0.96 | 0.95 | 0.62 | 0.47 | 0.79 | 0.71% |
| Rules + profile | 0.92 | 0.95 | 0.94 | 0.47 | 0.37 | 0.73 | 0.47% |

- Re-tuning picked the frozen settings again for rules and model (rules + model: stuck rule 6 h instead of 12 h, same mean).
- A plain weekday-hour profile catches about three-quarters of the drift the learned model catches. Most of the value comes from having an expected value at all.
- Averaging the size of the errors over 24 hours instead of the signed errors (to see time shifts) made no difference (0.603 vs 0.602), because tuning set the window threshold high. This needs a setup where the window check works alone.

`review_checks.py` (`results/review_checks.json`):
- Faulty hours are 11.6% of the test data, far more than in real pipelines, so precision would be lower in practice.
- The median injected spike is 5.2× the rules' threshold and 2.5× the model's: spikes are easy.
- 112 of the 200 test meters have exact zeros in the raw file (14 in more than 1% of hours), so not every zero is a fault.
- The near-dead screen removed 213 meters; on their 2017 data the frozen rules flag a median of 3.6% of hours, and 151 exceed 1%. The test set is easier than the full population.

## Real, hand-labelled anomalies: LEAD1.0 (8 Dec 2026)
LEAD1.0 (Gulati & Arjunan, 2022; github.com/samy101/lead-dataset, `data/lead1.0-small.zip`, downloaded 8 Dec 2026) labels every hour of 2016 in 200 ASHRAE buildings; all are BDG2 meters. `lead_score.py` runs the **frozen settings, nothing tuned on LEAD**, on the 198 with enough data (5,746 labelled events). The model and profile are fitted on 2017 and predict 2016. LEAD's reading column blanks unlabelled zeros and holds 1.0 (the label value) in 7,217 labelled zero hours, so BDG2's raw readings are scored against LEAD's labels, on hours LEAD's annotators saw. Output: `results/lead_scores.json`, `results/lead_per_building.csv`.

| Real anomalies, 198 buildings | Rules | Model | Profile | Rules + model | Rules + profile |
|---|---|---|---|---|---|
| Events caught | 0.74 | 0.67 | 0.59 | 0.82 | 0.84 |
| By chance (flags moved one week) | 0.12 | 0.15 | 0.13 | 0.19 | 0.20 |
| Precision | 0.39 | 0.08 | 0.07 | 0.15 | 0.14 |
| False alarms, median building | 0.16% | 1.75% | 0.53% | 1.77% | 1.64% |

- The pattern of the injected test holds: rules catch flat and zero runs, and on longer anomalies that are neither, rules + model catch 0.76 against 0.57 (rules) and 0.59 (model). Combining adds +0.05 to +0.11 events caught over rules alone.
- But the gain is smaller and costs more: the model's thresholds flag 1.75% of normal hours on the median real building (tuned for 1%), and precision drops from 0.39 to 0.15. On real labels the rules are the best single method.
- The combined method's 12-hour stuck rule misses short real stuck runs (0.57 vs 0.99 for the 6-hour rule).
- Full discussion: [REPORT.md](REPORT.md), section 8.

### Tuned on LEAD, and compared at equal false alarms
`lead_tune.py` tunes every method on half of each site's LEAD buildings (102) and tests once on the other half (96), with the same objective (median building at most 1% false alarms); it also tunes on one group of whole sites and tests on the other, both ways (`results/lead_tune.json`). `equal_fa.py` tunes each method at six false-alarm limits (0.1–5%) and tests every setting on held-out buildings, for both the injected faults and LEAD (`results/equal_fa.json`).

| Real anomalies, 96 test buildings | Rules | Model | Rules + model |
|---|---|---|---|
| Events caught, tuned on LEAD | 0.81 | 0.67 | 0.88 |
| Events caught, frozen settings | 0.76 | 0.72 | 0.84 |

![Share of faults caught against false alarms](results/equal_fa.png)

- On injected faults the combination wins at every false-alarm rate; rules alone stop at 0.68.
- On real faults, up to about 0.5% false alarms rules alone are as good as either combination (at the 0.25% limit the difference is −0.02 to +0.02). Beyond that the rules level off near 0.82 and only the combinations keep rising (0.88 at 1.3%, 0.94 at 6.5%).
- On real faults a weekday-hour profile is as good as the learned model at every rate.
- So the injected test overstated the case for combining. Full discussion: [REPORT.md](REPORT.md), section 9.

## Flags in plain words, ramp drift and a window-only time-shift test (8 Dec 2026)
Full write-up: [REPORT.md](REPORT.md), section 10. The frozen settings and results above are unchanged.

- **Every flag names its check** (`explain.py`, `results/explain.json`). The rules now return one mask per rule; the combined flags are identical on all 800 test series. With the frozen rules + model, the one-hour model check catches nearly all caught drift (100%) and time shifts (91%); the 24-hour window fires on fewer (43% and 5%). On real 2017 readings, 71% of flagged hours come from the frozen-reading rule.
- **A one-page report per building** for a facility manager, in plain words: hours flagged, which check, each long stretch in one sentence, and what to check first. Examples in [`results/flag_reports/`](results/flag_reports/): the building with the most flags (a dead meter, 85% of hours), a typical one (0.7%) and one with a single flag. These are examples from public data; no one has checked the flags on site.
- **Clock changes show up as spikes.** 27 of the 2,184 spike hours in 2017 fall at night on 5 November, when US clocks went back (two hours logged as one), against about 5 expected by chance on all four clock-change nights. The report says so when a spike falls on such a night.
- **Ramp-shaped drift** (`fault_tests.py`, `results/fault_tests.json`): the same 400 drifts as a step and as a ramp to the same final level. Rules + model catch 0.59 of steps and 0.48 of ramps (−0.15 to −0.08); caught ramps are flagged a median of halfway through, when the level is about 20% off.
- **Time shifts, window check alone** (400 shifts, each window tuned alone on the tuning meters): the 24-hour average of error *size* catches 0.18 at the 1% limit against 0.07 for signed errors (+0.08 to +0.15), and 0.30 against 0.15 at 5%. It helps, but the one-hour check still does most of the work.

## Models that learn from the real labels (18 Dec 2026)
`learned_detectors.py` (about 10 min; `results/learned_detectors.json`, `results/learned_detectors.png`). Earlier results don't change. Every method above is a rule or a forecast with a threshold; here two models learn what an anomaly looks like:
- **Classifier:** gradient-boosted trees give each hour a probability of being anomalous. The 18 inputs are scale-free and computed per building from its own readings: the reading over the meter's spread and over its weekly median, changes to the hours before and after, how long the value has been unchanged or zero, 24-hour spread and mean, missing hours nearby, the earlier model and profile scores, hour and weekday. It is trained only on the LEAD labels of the 102 tuning buildings. Its threshold is chosen on out-of-fold probabilities (4 groups of buildings, each scored by a model that never saw it), with the usual objective. Model settings were fixed by hand before any run.
- **Classifier + rules:** flagged if either flags.
- **Isolation forest:** unsupervised, one per building, no labels used; only its threshold is tuned.
- Several inputs look up to 12 hours ahead, so like the 24-hour window this is an after-the-fact check, not a real-time alarm.

| Real anomalies, 96 test buildings, limit 1% | Events caught | Precision | False alarms, median building |
|---|---|---|---|
| Rules (tuned on LEAD) | 0.81 | 0.23 | 0.80% |
| Rules + model (tuned on LEAD) | 0.88 | 0.13 | 1.27% |
| Isolation forest | 0.86 | 0.42 | 0.87% |
| **Classifier** | **0.91** | 0.30 | 1.08% |
| **Classifier + rules** | **0.94** | 0.25 | 1.34% |

![Labelled events caught against false alarms, learned detectors](results/learned_detectors.png)

- **On new buildings from the same sites, the classifier beats the rules at every false-alarm rate.** At the 1% limit: classifier minus rules +0.05 to +0.14, classifier + rules minus rules + model +0.03 to +0.08 (95%, resampling buildings). At 0.1% false alarms it catches 0.79 of events against 0.71 for the rules (+0.01 to +0.15), with precision 0.53 against 0.37. With the rules tuned at each of the six limits, the interval is above zero at every one (narrowest at 0.25%: +0.003 to +0.105). This overturns section 9's finding that nothing beats the rules at low false-alarm rates.
- **On new sites the gain is not reliable.** Tuned on one group of whole sites and tested on the other: in one direction the classifier is no better than the rules (−0.04 to +0.01) and classifier + rules only slightly better (+0.01 to +0.04, tied with rules + model); in the other direction the classifier is clearly better (+0.10 to +0.19). It needs labels from buildings like the ones it will watch.
- **It mostly learned the frozen-reading pattern.** Shuffling one input at a time on the test buildings, "hours unchanged" costs by far the most (average precision 0.68 → 0.25), then the change to the hour before and after. The earlier model's scores add little. So much of its gain is a better-set and better-combined version of what the rules check, learned from how LEAD's annotators label.
- **The isolation forest needs no labels and has the highest precision** at low rates (0.78 at 0.1%), but up to 0.5% it catches no more events than the rules (at 0.1%: 0.68 vs 0.71, −0.09 to +0.02); from 1% on it catches more.
- The test buildings slightly exceed the 1% limit for the classifier (1.08%) and classifier + rules (1.34%), as the earlier methods did. So the classifier was also compared with fewer false alarms than the rules: at its 0.5% setting (0.58% on the test buildings, the rules 0.80%) it still catches 0.88 of events against 0.81 (+0.02 to +0.11).

## Real data, no injection
The frozen rules on BDG2's published **cleaned** data (all 260 selected meters, 2016–2017):
- 2.3% of hours flagged (105,939 of 4.54 million), in 228 of 260 meters.
- **Stuck values:** 100,339 hours in 84 meters. The worst cases are dead meters: `Lamb_office_Gerardo` reads about zero for 6,383 hours in a row from 7 Mar 2017, `Lamb_education_Hubert` for 5,663 hours from 10 May 2017. They remain in the cleaned file because it only removed readings that were exactly zero (`results/real_stuck_examples.png`).
- **Spikes:** 5,600 single hours in 223 meters (per-rule split and the longest stuck runs: `results/data_checks.json`). Of 12 random flags inspected by eye (`results/real_flags_sample.png`), about 3 look like real glitches, about 4 look like false alarms on recurring peaks or very variable loads, and about 5 are unclear. So the spike rule needs a per-meter check of recurring peaks before it is used on its own.

## Limitations
- **Synthetic faults.** The injected faults follow simple shapes (drift is a step in the main test; a ramp is caught less often). Real faults are messier, so the recall numbers are an upper guide, not a promise.
- **"Normal" data is not clean.** False alarms are measured on real 2017 data, which contains real faults (see above), so false-alarm rates are overstated for some meters.
- **Tuning saw the fault lengths.** The combined method chose a 12-hour stuck rule, which equals the shortest injected stuck fault. Real stuck runs shorter than 12 hours would be missed.
- **Grid edges.** Every rule setting chosen (zero run 1 h, stuck 6 h, spike 8) and the model's point threshold (5) are the lowest values in their grids; lower values might have done better.
- **Uneven false alarms.** The budget is on the median building. 29 (rules), 83 (model) and 82 (both) of the 200 test buildings exceed 1%. The model's extra background flags also raise its chance hits (see the second scoring); `equal_fa.py` compares the methods at equal false-alarm rates.
- **Test-year information in meter selection.** Meters had to have 95% of 2017 hours present. Because the cleaned file turned real zero runs into gaps, this also dropped some meters with long real faults in 2017.
- **One injection draw.** Each split has one random set of faults (2 per type per meter), only upward spikes, and 16 stuck and 16 shift events in the test set happened to change no value. The intervals resample buildings, not fault draws; repeating over several injection seeds would be the next check.
- **Freeze evidence.** The settings were saved before the test run (file times 01:56 vs 02:02 on 8 Dec 2026) and `run.py test` now refuses to run if their checksum changed, but the repository's history starts after both, so the order itself rests on file times.
- **Eye inspection is subjective.** The 12 judgements are saved in `results/real_flags_labels.json`.
- **Learning from LEAD's labels learns its annotators' habits.** The classifier copies how LEAD's annotators marked anomalies (mostly frozen readings); a pipeline with other fault types or other labelling rules would need its own labels.
- **One dataset, one year.** BDG2 is mostly university and public buildings in North America and Europe; results may differ elsewhere.

## Audit
- Settings were chosen on the 60 tuning meters only and saved to `results/frozen_params.json` before the test run. SHA-256: `4483c3f6d0de00da1cacb3f794d4165ca0445cb5180d5f589103faa3fe5814a8` (a copy is in `results/frozen_params.locked.json`).
- `run.py test` checks that file's SHA-256 and that the test meters are the ones listed in it, then runs. The tuning scores of each chosen setting are stored in `frozen_params.json` (`tuning_summary`); `results/test_log.txt` is the test run. `results/tune_log_first_attempt_failed.txt` keeps the first tuning attempt, which found no setting within the false-alarm limit and led to the near-dead-meter screen and the median-building limit.
- Random seeds are fixed (meter split 42, faults 1 for tuning and 2 for test).

## How this was built
Haseeb Ur Rehman designed the question and owns the project. The code and the first draft of this write-up were produced with an AI coding assistant (Claude, Anthropic). Every number above comes from the scripts in this repository and can be reproduced with the commands below.

## How to run
```
# Python 3.14.7; requirements.txt pins every package
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
mkdir -p data && B=https://media.githubusercontent.com/media/buds-lab/building-data-genome-project-2/master/data
curl -L -o data/electricity_cleaned.csv $B/meters/cleaned/electricity_cleaned.csv
curl -L -o data/electricity_raw.csv     $B/meters/raw/electricity.csv
curl -L -o data/weather.csv             $B/weather/weather.csv
curl -L -o data/metadata.csv            $B/metadata/metadata.csv
mkdir -p data/lead && curl -L -o data/lead/lead1.0-small.zip https://raw.githubusercontent.com/samy101/lead-dataset/main/data/lead1.0-small.zip && (cd data/lead && unzip lead1.0-small.zip)
(cd data && shasum -a 256 -c SHA256SUMS)
.venv/bin/python -m pytest -q          # 14 tests (about 20–40 s)
.venv/bin/python run.py tune           # picks and saves settings (tuning meters only; a few minutes)
.venv/bin/python run.py test           # applies saved settings once to the test meters (about 6 min)
.venv/bin/python make_report.py        # results/summary.md + chart
.venv/bin/python real_check.py         # rules on the published cleaned data
.venv/bin/python rescore.py            # second scoring (new flags only), paired intervals, false alarms per building
.venv/bin/python data_checks.py        # raw vs cleaned, per-rule split on the cleaned data
.venv/bin/python extension.py          # follow-up: profile baseline and |error| window, all re-tuned (several minutes)
.venv/bin/python review_checks.py      # prevalence, spike sizes, raw zeros, near-dead screen
.venv/bin/python lead_score.py         # frozen settings on LEAD1.0's hand-labelled anomalies (about 5 min)
.venv/bin/python lead_tune.py          # tune on half of LEAD, test on the rest; and by site group (about 15 min)
.venv/bin/python equal_fa.py           # every method at six false-alarm limits, injected and real faults (about 15 min)
.venv/bin/python explain.py            # which check fired; one-page plain-words reports (results/flag_reports/; seconds)
.venv/bin/python fault_tests.py        # ramp drift vs step; time shifts seen by a 24-hour window alone (seconds)
.venv/bin/python learned_detectors.py  # classifier trained on LEAD labels, isolation forest (about 10 min)
```

The scripts run from any folder. `TEST_SCENARIOS.md` records a full fresh-clone run (every result reproduced byte for byte), missing-data and wrong-argument cases, and odd meters.

Licence: MIT for the code (see `LICENSE`). The BDG2 data keeps its own licence.
