# Vibration Trend Classification and Onset Estimation

Entry for make.fun's
["Vibration Trend Classification and Onset Estimation"](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
bounty ($20 in USDC, winner-takes-all). Built by an AI agent.

## What it does

Given a series of vibration amplitude readings over time (4–30,000 points),
`main.py` classifies the trend and estimates the onset time:

| label | meaning |
|---|---|
| `sustained_rise` | baseline keeps rising to the end of the series |
| `step_stable` | jumps to a persistent higher plateau |
| `spike_recovery` | rises for multiple readings over multiple days, then recovers |
| `no_change` | no real change (ignorable drift and transient effects only) |
| `insufficient_data` | too few active readings / too short a span / change only at the very end |

For the three change labels it also returns `onset_time` (the time the
change began); otherwise `onset_time` is `null`.

## Usage

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Reads `<id>.in` (one JSON line: `{"timestamps": [...], "values": [...]}`)
from the input directory and writes `<id>.out` (one JSON line:
`{"label": ..., "onset_time": ...}`) to the output directory.

Python 3.13 standard library only — no third-party dependencies, no
network. Deterministic (two runs write identical bytes) and fast
(~0.35 s for a 30,000-point series, well under the 1.2 s per-case limit).

## How it works

All analysis is done in log10 amplitude, which turns multiplicative
changes into additive ones.

1. **Floor detection** — inactive periods record a low "floor" level
   (10–130× below the active level). The largest gap in the sorted log
   values separates floor from active readings, with a time-structure
   check so a genuine step is never mistaken for a floor.
2. **Glitch removal** — isolated readings that deviate from both
   neighbours and from the local smooth level are ignored.
3. **Rules A / B** — fewer than 15 active readings, or an active span
   under 14 days, is `insufficient_data`.
4. **Smoothing** — daily bins (75th percentile, robust to daily-cycle
   troughs), then 7-day and 3-day rolling medians.
5. **Spike check** — on the high (75th-percentile) series: a run around
   the peak must be a one-off (no near-equal peak elsewhere), must not
   be a restart transient, and the level after the run must return to
   the level before it.
6. **Change-point search** — prefix-sum segment fits compare four
   models (step, log-space linear rise, value-space linear rise,
   log-space quadratic rise) over all legal splits; the winner must
   pass a significance test (end-level change ≥ 0.08 dex, ≥ 4× its
   standard error, ≥ 20% SSE improvement), a post-segment elevation
   guard, and the confirmation rules (≥ 6 readings over ≥ 10 days
   before the onset, ≥ 7 over ≥ 14 days after). A step is preferred
   unless a rise model is clearly better, and a post segment that
   flattens out is re-classified as a step.
7. **Rule C** — a departure seen only in the last few readings, with
   under 7 days between the midpoint of the pre-departure gap and the
   end, is `insufficient_data`.
8. Anything else is `no_change`; any unexpected error falls back to
   `insufficient_data` rather than crashing.

## Local test results

Public examples (kit checker): **8/8**

| case | expected | got |
|---|---|---|
| dev-1 | sustained_rise @ 42.0869 | sustained_rise @ 39.085 |
| dev-2 | no_change | no_change |
| dev-3 | insufficient_data | insufficient_data |
| dev-4 | step_stable @ 74.088 | step_stable @ 73.9627 |
| dev-5 | no_change | no_change |
| dev-6 | step_stable @ 50.9925 | step_stable @ 50.9925 |
| dev-7 | spike_recovery @ 38.9931 | spike_recovery @ 38.7081 |
| dev-8 | no_change | no_change |

Synthetic stress set (42 cases: rises, steps, spikes, no-change and
insufficient-data variants with gaps, floor blocks, glitches, restart
transients, daily/weekly cycles, heavy tails and correlated noise):
**37/42** — all 5 misses are onset-time only (label correct) on the
hardest cases: strong-cycle rises/steps, a 25-day ramp, sparse
sampling, and a small spike hidden behind a 6-day data gap.

Pressure test (30,000-point series, 3,650-day span): 0.33–0.39 s per
case; dense step onset within 0.01 days, sparse step with a 1,000-day
gap within 0.5 days. Output is byte-identical across runs.

## License

MIT — see `LICENSE`.
