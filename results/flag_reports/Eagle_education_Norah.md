# Meter check, 2017: Eagle_education_Norah

Building Eagle_education_Norah (Building Data Genome 2, hourly electricity, 2017). Checked with the settings fixed before testing (rules + expected-value model). This is an example report from public data; nobody has checked the flags on site.

**In short:** 62 of 8,734 hours flagged (0.7%), in 10 stretches.
Most flagged hours come from the **frozen reading** check. What to check first: Check the meter and the data logger: a frozen value usually means the logger is repeating its last reading.

| Check | Hours flagged | What it means |
|---|---|---|
| Frozen reading | 48 | The same value repeated for hours |
| One-hour spike | 3 | One hour far above or below both neighbours |
| Far from the expected value (one hour) | 14 | One hour far from what this building usually uses at that time |

## The 8 longest flagged stretches

- **Tue 31 Jan 2017, 14:00–15:00** (1 h), far from the expected value (one hour). At 14:00 the reading was 335.0 kWh where about 485.1 kWh was expected for that hour, weekday, season and weather.
- **Thu 20 Apr 2017 02:00 to Thu 20 Apr 15:00** (13 h), frozen reading. The reading stayed at about 462.0 kWh for 13 hours without changing, where about 478 kWh an hour was expected. Real use always moves a little from hour to hour.
- **Fri 16 Jun 2017, 11:00–12:00** (1 h), one-hour spike. At 11:00 the reading was 131.0 kWh, against 475.0 kWh in the hours either side. Also: far from the expected value (one hour).
- **Tue 20 Jun 2017 05:00 to Wed 21 Jun 16:00** (35 h), frozen reading. The reading stayed at about 476.0 kWh for 35 hours without changing, where about 515 kWh an hour was expected. Real use always moves a little from hour to hour.
- **Sat 01 Jul 2017, 08:00–09:00** (1 h), far from the expected value (one hour). At 08:00 the reading was 515.0 kWh where about 376.7 kWh was expected for that hour, weekday, season and weather.
- **Sun 02 Jul 2017 00:00 to Sun 02 Jul 09:00** (9 h), far from the expected value (one hour). At 08:00 the reading was 535.0 kWh where about 370.0 kWh was expected for that hour, weekday, season and weather.
- **Sun 02 Jul 2017 13:00 to Mon 03 Jul 00:00** (11 h), far from the expected value (one hour). At 23:00 the reading was 534.0 kWh where about 372.3 kWh was expected for that hour, weekday, season and weather.
- **Fri 14 Jul 2017, 10:00–11:00** (1 h), one-hour spike. At 10:00 the reading was 244.0 kWh, against 474.0 kWh in the hours either side. Also: far from the expected value (one hour).

## What to do

- Frozen reading: Check the meter and the data logger: a frozen value usually means the logger is repeating its last reading.
- Far from the expected value (one hour): Check whether something unusual happened in the building at that time.
- One-hour spike: Usually a transmission glitch or a catch-up reading after a gap; check the bill period, then ignore or correct it.

Flags are a reason to look, not proof of a fault: on a typical building up to about 1 in 100 normal hours may be flagged. Units: kWh per hour. Expected values come from a model trained on this building's 2016 readings and local weather.
