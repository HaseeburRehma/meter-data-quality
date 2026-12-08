"""Plain-words flag report (added 8 Dec 2026). The main frozen result is not changed.

A flag is only useful if the person who gets it knows why it was raised and what to check. This script:
1. Says which check fired. The frozen rules + model settings are applied to the 200 test meters; for each injected
   fault type it counts which checks raised the flags that caught it, and which checks raise the false alarms
   on the clean series.
2. Writes a one-page report per building in plain words for a facility manager, from the real 2017 readings
   (no injected faults): every flagged stretch with the check that fired, what it means, and what to check first.
   Three test buildings are shown: the one with the most flagged hours, a typical one (median), and the one
   with the fewest flags that still has some.

Input:  data/prepared_seed2_200.pkl (from run.py), results/frozen_params.json
Output: results/explain.json, results/flag_reports/<building>.md
"""
import json
import os

import numpy as np
import pandas as pd

import mdq

CHECKS = ["negative", "zero_run", "stuck", "spike", "far_from_expected_hour", "far_from_expected_day"]
NAMES = {"negative": "negative reading", "zero_run": "run of zeros", "stuck": "frozen reading",
         "spike": "one-hour spike", "far_from_expected_hour": "far from the expected value (one hour)",
         "far_from_expected_day": "far from the expected value (24-hour average)"}
TODO = {"negative": "Check the meter's wiring and whether it was swapped or reset.",
        "zero_run": "Check whether the meter or its data link was down; if the building was really shut, no action.",
        "stuck": "Check the meter and the data logger: a frozen value usually means the logger is repeating its last reading.",
        "spike": "Usually a transmission glitch or a catch-up reading after a gap; check the bill period, then ignore or correct it.",
        "far_from_expected_hour": "Check whether something unusual happened in the building at that time.",
        "far_from_expected_day": "Check for a real change (new equipment, changed opening hours, a closed wing) "
                                 "or a meter that was swapped or rescaled."}
HOURS = pd.date_range("2017-01-01", periods=8760, freq="h")
CLOCK_CHANGES = {"2017-03-12": "US clocks went forward", "2017-11-05": "US clocks went back",
                 "2017-03-26": "European clocks went forward", "2017-10-29": "European clocks went back"}


def kwh(v):
    return f"{v:g} kWh" if abs(v) < 0.01 else f"{v:,.1f} kWh"


def clock_night(t):
    """The clock-change night this hour falls in (00:00-04:59), or None. BDG2 readings are in local time."""
    return CLOCK_CHANGES.get(f"{HOURS[t]:%Y-%m-%d}") if HOURS[t].hour <= 4 else None


def reasons(y, sd, z, zw, rp, mp):
    r = mdq.rule_reasons(y, sd, rp)
    v = ~np.isnan(y)
    r["far_from_expected_hour"] = v & (np.abs(z) > mp["k_point"])
    r["far_from_expected_day"] = v & (np.abs(np.nan_to_num(zw)) > mp["k_window"])
    return r


def when(t0, t1):
    a, b = HOURS[t0], HOURS[t1 - 1] + pd.Timedelta(hours=1)
    if t1 - t0 == 1:
        return f"{a:%a %d %b %Y}, {a:%H}:00–{b:%H}:00"
    yr = f" {b:%Y}" if b.year != a.year else ""
    return f"{a:%a %d %b %Y %H}:00 to {b:%a %d %b}{yr} {b:%H}:00"


def sentence(check, y, pred, s, e):
    seg, exp = y[s:e], pred[s:e]
    L = e - s
    if check == "negative":
        return f"The meter reported negative use (as low as {kwh(np.nanmin(seg))}). A consumption meter can't run backwards."
    if check == "zero_run":
        return f"The reading was exactly 0 for {L} hour{'s' * (L > 1)}, where about {np.nanmean(exp):.0f} kWh an hour was expected."
    if check == "stuck":
        v = np.nanmedian(seg)
        dead = " (effectively zero)" if v < 0.01 * np.nanmean(exp) else ""
        return (f"The reading stayed at about {kwh(v)}{dead} for {L} hours without changing, where about "
                f"{np.nanmean(exp):,.0f} kWh an hour was expected. Real use always moves a little from hour to hour.")
    if check == "spike":
        t = s + int(np.nanargmax(np.abs(seg - exp)))
        nb = np.nanmean([y[t - 1], y[min(t + 1, len(y) - 1)]])
        txt = f"At {HOURS[t]:%H}:00 the reading was {kwh(y[t])}, against {kwh(nb)} in the hours either side."
        if clock_night(t):
            txt += (f" This was the night {clock_night(t)}: if the building is there, two hours of use were "
                    "probably logged as one.")
        return txt
    pct = 100 * (np.nansum(seg) / np.nansum(exp) - 1)
    word = "more" if pct > 0 else "less"
    if check == "far_from_expected_hour":
        t = s + int(np.nanargmax(np.abs(seg - exp)))
        return (f"At {HOURS[t]:%H}:00 the reading was {kwh(y[t])} where about {kwh(pred[t])} was expected "
                f"for that hour, weekday, season and weather.")
    return (f"Over these {L} hours the building used {abs(pct):.0f}% {word} than expected for the time of year, "
            "weekday and weather.")


def stretches(r, y, pred, merge=3):
    """Flagged hours grouped into stretches (gaps of up to `merge` hours joined); main check = most hours."""
    any_f = np.zeros(len(y), bool)
    for k in CHECKS:
        any_f |= r[k]
    s, e = mdq._runs(any_f)
    groups = []
    for a, b in zip(s, e):
        if groups and a - groups[-1][1] <= merge:
            groups[-1][1] = b
        else:
            groups.append([a, b])
    out = []
    for a, b in groups:
        hrs = {k: int(r[k][a:b].sum()) for k in CHECKS if r[k][a:b].any()}
        main = max(hrs, key=lambda k: (hrs[k], -CHECKS.index(k)))
        out.append(dict(start=int(a), end=int(b), hours=int(b - a), checks=hrs, main=main,
                        when=when(a, b), text=sentence(main, y, pred, a, b)))
    return out


def building_page(meter, y, pred, r, st):
    valid = int((~np.isnan(y)).sum())
    flagged = np.zeros(len(y), bool)
    for k in CHECKS:
        flagged |= r[k]
    by_check = {k: int(r[k].sum()) for k in CHECKS if r[k].any()}
    top = max(by_check, key=by_check.get) if by_check else None
    L = [f"# Meter check, 2017: {meter}", "",
         f"Building {meter} (Building Data Genome 2, hourly electricity, 2017). Checked with the settings fixed before testing "
         f"(rules + expected-value model). This is an example report from public data; nobody has checked the flags on site.", "",
         f"**In short:** {int(flagged.sum())} of {valid:,} hours flagged ({flagged.sum() / valid:.1%}), in {len(st)} "
         f"stretch{'es' * (len(st) != 1)}."]
    if top:
        L.append(f"Most flagged hours come from the **{NAMES[top]}** check. What to check first: {TODO[top]}")
    L += ["", "| Check | Hours flagged | What it means |", "|---|---|---|"]
    meaning = {"negative": "Use below zero, which a consumption meter can't record",
               "zero_run": "Exactly zero, hour after hour",
               "stuck": "The same value repeated for hours",
               "spike": "One hour far above or below both neighbours",
               "far_from_expected_hour": "One hour far from what this building usually uses at that time",
               "far_from_expected_day": "A whole day above or below the usual level"}
    for k in CHECKS:
        if k in by_check:
            L.append(f"| {NAMES[k].capitalize()} | {by_check[k]} | {meaning[k]} |")
    show = sorted(st, key=lambda x: -x["hours"])[:8]
    L += ["", f"## The {len(show)} longest flagged stretches" if len(st) > len(show) else "## Flagged stretches", ""]
    for x in sorted(show, key=lambda x: x["start"]):
        others = [NAMES[k] for k in x["checks"] if k != x["main"]]
        L.append(f"- **{x['when']}** ({x['hours']} h), {NAMES[x['main']]}. {x['text']}"
                 + (f" Also: {', '.join(others)}." if others else ""))
    L += ["", "## What to do", ""]
    for k in sorted(by_check, key=lambda k: -by_check[k]):
        L.append(f"- {NAMES[k].capitalize()}: {TODO[k]}")
    L += ["", "Flags are a reason to look, not proof of a fault: on a typical building up to about 1 in 100 normal hours may be flagged. "
          "Units: kWh per hour. Expected values come from a model trained on this building's 2016 readings and local weather.", ""]
    return "\n".join(L)


def main():
    fz = json.load(open("results/frozen_params.json"))
    rp, mp = fz["params"]["hybrid"]["rules"], fz["params"]["hybrid"]["model"]
    data = mdq.load_prepared(2, len(fz["test_meters"]))
    assert [d["meter"] for d in data] == fz["test_meters"] and len(data[0]["y_clean"]) == len(HOURS)

    # 1. which check catches which injected fault, and which check raises the false alarms
    caught = {k: {c: 0 for c in CHECKS} for k in mdq.FAULT_TYPES}
    n_caught = {k: 0 for k in mdq.FAULT_TYPES}
    fa = {c: 0 for c in CHECKS}
    fa_any = 0
    for d in data:
        rf = reasons(d["y_fault"], d["sd"], d["z_fault"], d["zw_fault"], rp, mp)
        rc = reasons(d["y_clean"], d["sd"], d["z_clean"], d["zw_clean"], rp, mp)
        any_c = np.logical_or.reduce([rc[c] for c in CHECKS])
        new = {c: rf[c] & ~any_c for c in CHECKS}  # new flags only, as in the stricter score
        for e in d["events"]:
            fired = [c for c in CHECKS if mdq.event_hit(new[c], e)]
            if fired:
                n_caught[e.kind] += 1
                for c in fired:
                    caught[e.kind][c] += 1
        fa_any += int(any_c.sum())
        for c in CHECKS:
            fa[c] += int(rc[c].sum())
    attribution = {k: {"caught": n_caught[k], **{c: round(caught[k][c] / max(1, n_caught[k]), 3) for c in CHECKS}}
                   for k in mdq.FAULT_TYPES}
    false_alarm_share = {c: round(fa[c] / fa_any, 3) for c in CHECKS}

    # 2. one page per building, from the real 2017 readings (no injected faults)
    pages = []
    for d in data:
        pred, _ = mdq.expected_from_prepared(d)
        r = reasons(d["y_clean"], d["sd"], d["z_clean"], d["zw_clean"], rp, mp)
        share = np.logical_or.reduce([r[c] for c in CHECKS]).sum() / (~np.isnan(d["y_clean"])).sum()
        pages.append((float(share), d["meter"], d, pred, r))
    pages.sort(key=lambda x: (x[0], x[1]))
    spikes = [(m, t) for _, m, _, _, r in pages for t in np.flatnonzero(r["spike"])]
    on_clock_nights = [(m, f"{HOURS[t]:%Y-%m-%d %H}:00") for m, t in spikes if clock_night(t)]
    nonzero = [p for p in pages if p[0] > 0]
    pick = {"most_flags": pages[-1], "typical_median": pages[len(pages) // 2], "fewest_flags_with_any": nonzero[0]}
    os.makedirs("results/flag_reports", exist_ok=True)
    examples = {}
    for role, (share, m, d, pred, r) in pick.items():
        st = stretches(r, d["y_clean"], pred)
        open(f"results/flag_reports/{m}.md", "w").write(building_page(m, d["y_clean"], pred, r, st))
        examples[role] = {"building": m, "flagged_share": round(share, 4), "stretches": len(st),
                          "first_stretch": st[0]["when"] + ": " + st[0]["text"] if st else None}

    out = {"note": __doc__.strip().splitlines()[0], "settings": {"rules": rp, "model": mp},
           "share_of_caught_faults_where_each_check_fired": attribution,
           "share_of_false_alarm_hours_by_check": false_alarm_share,
           "buildings_with_no_flag_in_2017": sum(p[0] == 0 for p in pages),
           "median_flagged_share_real_2017": round(float(np.median([p[0] for p in pages])), 4),
           "real_2017_spike_hours": len(spikes), "real_2017_spike_hours_on_clock_change_nights": len(on_clock_nights),
           "buildings_with_a_spike_on_a_clock_change_night": len({m for m, _ in on_clock_nights}),
           "clock_change_spikes_by_night": {k: sum(h.startswith(k) for _, h in on_clock_nights) for k in CLOCK_CHANGES},
           "clock_change_spikes_expected_by_chance": round(len(spikes) * 4 * 5 / len(HOURS), 1),
           "example_reports": examples}
    json.dump(out, open("results/explain.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
