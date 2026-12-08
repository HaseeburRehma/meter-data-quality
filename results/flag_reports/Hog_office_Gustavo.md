# Meter check, 2017: Hog_office_Gustavo

Building Hog_office_Gustavo (Building Data Genome 2, hourly electricity, 2017). Checked with the settings fixed before testing (rules + expected-value model). This is an example report from public data; nobody has checked the flags on site.

**In short:** 1 of 8,760 hours flagged (0.0%), in 1 stretch.
Most flagged hours come from the **one-hour spike** check. What to check first: Usually a transmission glitch or a catch-up reading after a gap; check the bill period, then ignore or correct it.

| Check | Hours flagged | What it means |
|---|---|---|
| One-hour spike | 1 | One hour far above or below both neighbours |

## Flagged stretches

- **Sun 05 Nov 2017, 02:00–03:00** (1 h), one-hour spike. At 02:00 the reading was 1,080.9 kWh, against 547.1 kWh in the hours either side. This was the night US clocks went back: if the building is there, two hours of use were probably logged as one.

## What to do

- One-hour spike: Usually a transmission glitch or a catch-up reading after a gap; check the bill period, then ignore or correct it.

Flags are a reason to look, not proof of a fault: on a typical building up to about 1 in 100 normal hours may be flagged. Units: kWh per hour. Expected values come from a model trained on this building's 2016 readings and local weather.
