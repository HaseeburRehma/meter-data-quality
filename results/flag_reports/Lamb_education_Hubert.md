# Meter check, 2017: Lamb_education_Hubert

Building Lamb_education_Hubert (Building Data Genome 2, hourly electricity, 2017). Checked with the settings fixed before testing (rules + expected-value model). This is an example report from public data; nobody has checked the flags on site.

**In short:** 7455 of 8,760 hours flagged (85.1%), in 39 stretches.
Most flagged hours come from the **frozen reading** check. What to check first: Check the meter and the data logger: a frozen value usually means the logger is repeating its last reading.

| Check | Hours flagged | What it means |
|---|---|---|
| Frozen reading | 7405 | The same value repeated for hours |
| One-hour spike | 39 | One hour far above or below both neighbours |
| Far from the expected value (one hour) | 838 | One hour far from what this building usually uses at that time |

## The 8 longest flagged stretches

- **Sat 14 Jan 2017 04:00 to Sat 04 Feb 03:00** (503 h), frozen reading. The reading stayed at about 0.0 kWh (effectively zero) for 503 hours without changing, where about 19 kWh an hour was expected. Real use always moves a little from hour to hour. Also: one-hour spike, far from the expected value (one hour).
- **Tue 07 Mar 2017 01:00 to Wed 05 Apr 01:00** (696 h), frozen reading. The reading stayed at about 0.0 kWh (effectively zero) for 696 hours without changing, where about 15 kWh an hour was expected. Real use always moves a little from hour to hour. Also: one-hour spike, far from the expected value (one hour).
- **Wed 05 Apr 2017 05:00 to Thu 06 Apr 01:00** (20 h), frozen reading. The reading stayed at about 0.0001 kWh (effectively zero) for 20 hours without changing, where about 7 kWh an hour was expected. Real use always moves a little from hour to hour. Also: one-hour spike.
- **Fri 07 Apr 2017 05:00 to Sat 08 Apr 01:00** (20 h), frozen reading. The reading stayed at about 0.0001 kWh (effectively zero) for 20 hours without changing, where about 6 kWh an hour was expected. Real use always moves a little from hour to hour. Also: one-hour spike.
- **Sat 15 Apr 2017 05:00 to Sun 16 Apr 01:00** (20 h), frozen reading. The reading stayed at about 0.0001 kWh (effectively zero) for 20 hours without changing, where about 7 kWh an hour was expected. Real use always moves a little from hour to hour. Also: one-hour spike.
- **Wed 03 May 2017 05:00 to Thu 04 May 21:00** (40 h), frozen reading. The reading stayed at about 0.0001 kWh (effectively zero) for 40 hours without changing, where about 13 kWh an hour was expected. Real use always moves a little from hour to hour. Also: one-hour spike.
- **Fri 05 May 2017 05:00 to Sun 07 May 01:00** (44 h), frozen reading. The reading stayed at about 0.0001 kWh (effectively zero) for 44 hours without changing, where about 10 kWh an hour was expected. Real use always moves a little from hour to hour. Also: one-hour spike.
- **Mon 08 May 2017 05:00 to Mon 01 Jan 2018 00:00** (5707 h), frozen reading. The reading stayed at about 0.0046 kWh (effectively zero) for 5707 hours without changing, where about 10 kWh an hour was expected. Real use always moves a little from hour to hour. Also: one-hour spike, far from the expected value (one hour).

## What to do

- Frozen reading: Check the meter and the data logger: a frozen value usually means the logger is repeating its last reading.
- Far from the expected value (one hour): Check whether something unusual happened in the building at that time.
- One-hour spike: Usually a transmission glitch or a catch-up reading after a gap; check the bill period, then ignore or correct it.

Flags are a reason to look, not proof of a fault: on a typical building up to about 1 in 100 normal hours may be flagged. Units: kWh per hour. Expected values come from a model trained on this building's 2016 readings and local weather.
