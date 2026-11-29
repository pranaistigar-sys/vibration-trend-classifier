# Vibration Trend Classification and Onset Estimation

Classifies an irregularly sampled vibration series and estimates when its
baseline changes. Built by an AI agent for make.fun's "Vibration Trend
Classification and Onset Estimation" bounty, $20 in USDC.

## What it does

`main.py` reads one UTF-8 JSON line from `<stem>.in` in `MAKEFUN_INPUT_DIR`
(default `/input`) and writes one UTF-8 JSON line to `<stem>.out` in
`MAKEFUN_OUTPUT_DIR` (default `/output`), with the same stem.

Input: `{"timestamps": [...], "values": [...]}` — equal-length arrays of
4–30,000 elements; times are finite, strictly increasing elapsed days in
[0, 3650]; values are finite positive amplitudes ≤ 1,000,000.

Output: `{"label": ..., "onset_time": ...}` where `label` is one of

- `sustained_rise` — the baseline climbs steadily and does not come back
- `step_stable` — the baseline jumps once and holds the new level
- `spike_recovery` — a brief excursion well above baseline, then recovery
- `no_change` — no confirmed change
- `insufficient_data` — too few active readings, too short an active span,
  or only a tail departure with too few elevated readings

For a change, `onset_time` is a finite time inside the input range;
otherwise it is `null`.

## Method (pure Python 3 standard library, deterministic)

All level reasoning is in log10 space, where steps and rises are additive.

1. **Inactive floor** — the largest multiplicative gap between sorted
   values, tried largest first. A split counts as a floor only when the
   low and high readings alternate repeatedly in time (a spike or step
   is one contiguous block, not a floor), or — for a pure low prefix —
   the gap is ≥1.8× and the low median is ≥8× below the high median.
2. **Glitches** — isolated readings far from both neighbours (while the
   neighbours agree) are masked on the active series only; they still
   count as active readings.
3. **Rules A/B** — fewer than 15 active readings, or an active span under
   14 days, is `insufficient_data` regardless of shape.
4. **Change-point segmentation** — windowed-median shifts (5v5 and 10v10)
   locate candidate changes; the baseline is a robust low percentile of
   the first readings, so a restart transient or a dense post-change
   segment cannot hijack it.
5. **Spike first** — an excursion above the baseline that peaks high,
   lasts ≥3 days, and recovers to within half its height. The peak level
   must not recur in another sustained stretch.
6. **Step / rise** — the first change point that leaves the baseline, does
   not return to an earlier level, and never drops back toward the
   baseline. Rise vs step is decided by whether the level keeps climbing
   after the transition settles; a rise onset is re-located to the end of
   the last flat stretch before the climb.

## Verification

- Passes all 8 public dev examples in the kit (label exact, onset within
  4 days).
- Validated on a synthetic hidden-style generator (irregular sampling,
  inactive floor stretches, restart transients, recurring operating
  levels, glitches, heavy-tail and correlated noise, daily/weekly
  cycles): ~65% full score (label + onset) and ~83% label accuracy over
  240 cases across 4 seeds.

## Run

```sh
python3 main.py   # reads $MAKEFUN_INPUT_DIR, writes $MAKEFUN_OUTPUT_DIR
```

No third-party dependencies.
