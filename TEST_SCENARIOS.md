# User test scenarios (8 Dec 2026)

A new user's run of the project, from a fresh clone of GitHub commit `c4c47c4`. Every README step was followed in order, then the mistakes a real user is likely to make were tried.

**Set-up:** macOS, Python 3.14.7, new virtual environment from `requirements.txt`.
- **Download links:** all five links in the README answered (HTTP 200), with the same sizes as our files.
- **Data:** copied from our earlier download of the same links, to avoid fetching about 380 MB again.
- **Checksums:** `shasum -a 256 -c SHA256SUMS` passed for all 6 files.

## 1. Following the README
| # | Step | Expected | Result | Time |
|---|---|---|---|---|
| R1 | `pip install -r requirements.txt` | installs | Pass | — |
| R2 | `pytest -q` | all tests pass | Pass, 5 of 5 (6 of 6 after the new test below) | 128 s with other jobs running; 18 s alone |
| R3 | `run.py tune` | picks and saves settings | Pass | 2 min 45 s |
| R4 | `run.py test` | applies the locked settings once | Pass; the settings checksum matched | 5 min |
| R5 | `make_report.py` | summary + chart | Pass | 8 s |
| R6 | `real_check.py` | | Pass | 6 s |
| R7 | `rescore.py` | | Pass | 30 s |
| R8 | `data_checks.py` | | Pass | 12 s |
| R9 | `extension.py` | | Pass | 2 min 13 s |
| R10 | `review_checks.py` | | Pass | 7 s |
| R11 | `lead_score.py` (real labels) | | Pass | 6 min 37 s |
| R12 | `lead_tune.py` | | Pass | 5 min 31 s |
| R13 | `equal_fa.py` | | Pass | 3 min 51 s |
| R14 | Compare everything with the committed files | same numbers | **Pass: every file in `results/` is byte-identical**, including the LEAD scores, the tuning results and the equal-false-alarm chart | about 29 min in all |

## 2. Mistakes a user might make
| # | Scenario | Expected | Before the fix | After the fix |
|---|---|---|---|---|
| E1 | Run a script from another folder (`cd /`) | works, like projects 1 and 2 | Python traceback: `data/...` not found (paths were relative to the current folder) | Works; results unchanged (6 scripts re-run from `/`) |
| E2 | BDG2 data not downloaded | a plain message | traceback | "data/electricity_cleaned.csv not found: download the BDG2 files first (README, How to run)." |
| E3 | LEAD1.0 not downloaded | a plain message | traceback | "data/lead/lead1.0-small.csv not found: download and unzip LEAD1.0 first …" |
| E4 | `rescore.py` or `review_checks.py` before `run.py test` | a plain message | traceback (missing cache file) | "data/prepared_seed2_200.pkl is missing: run `run.py tune` and `run.py test` first …" |
| E5 | `run.py` with no argument, or a typo (`tset`) | usage message, before loading 350 MB | loaded all the data, then a traceback when data was missing (or silently did nothing) | "usage: python run.py tune   (then)   python run.py test" |

## 3. Odd meters (the rule and model functions)
| # | Input | Expected | Result |
|---|---|---|---|
| M1 | Empty series | no crash | Pass, 0 flags |
| M2 | A single reading | no crash | Pass |
| M3 | All readings missing | nothing flagged | Pass |
| M4 | Constant meter (spread 0) | all flagged as stuck | Pass |
| M5 | All zeros | all flagged | Pass |
| M6 | Only 10 hours (shorter than the spike window) | no crash, no false flags | Pass |
| M7 | Negative readings | those hours flagged | Pass, exactly the 10 negative hours |
| M8 | A normal month with no faults | no flags | Pass, 0 of 720 |
| M9 | Known faults: 3 zero hours, 8 stuck hours, one spike | all three caught | Pass |
| M10 | Values around 10¹² | no overflow, no false flags | Pass |
| M11 | An infinite reading | flagged, no crash | Pass |

M1–M7 are now a unit test (`test_rules_survive_odd_meters`).

After the fixes: 6 of 6 tests pass. `make_report`, `real_check`, `rescore`, `data_checks`, `review_checks`, `lead_score` and `extension` were re-run from `/` on the fixed code, and every result file is unchanged.

## 4. Not covered here
- **A facility manager reading the flags** (is a flag understood and acted on?) needs real people and has not been done.
- **Load and security testing** do not apply. These are offline scripts on public data: no server, no logins, no personal data.

## 5. Later the same day
`explain.py` and `fault_tests.py` were added with four more unit tests (the per-rule masks add up to the old flags, the cached expected value is recovered exactly, a ramp ends at the step's level, a report names its check): 10 of 10 pass. The per-rule split was checked against the previous `rule_flags` on all 800 test series (identical), and `make_report`, `real_check`, `rescore` and `review_checks` were re-run: every earlier result file is unchanged.
