#!/usr/bin/env python3
"""Vibration Trend Classification and Onset Estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} from a .in file in
MAKEFUN_INPUT_DIR (default /input) and writes one JSON line
{"label": ..., "onset_time": ...} to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output).

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.  Pure Python 3 standard library, deterministic.

Method (all level reasoning in log10 space, where steps and rises are
multiplicative):
  1. Detect the inactive "floor": a tight cluster of very low readings
     separated from the rest by the largest multiplicative gap.  A low
     cluster is a floor when its readings are interleaved with active
     readings in time, or (pure prefix) when it is at least ~8x below the
     active median.  Floor readings never count as active readings.
  2. Remove isolated glitches (single readings far from both neighbours)
     from level estimation; glitches still count as active readings.
  3. Rules A/B: <15 active readings, or active span <14 days, means
     insufficient_data, regardless of shape.
  4. Segment the de-glitched active series at change points (windowed
     median shifts with a persistence check).  The baseline is the level
     of the most sustained segment in the first half of the series.
  5. Spike first: a multi-day, multi-reading excursion well above the
     baseline that recovers most of the way, with enough pre-excursion
     baseline to confirm it (a restart transient at the start, or a
     brief one, is not a spike).
  6. Step/rise: the first change point that leaves the baseline, does
     not return to any earlier level, and never drops back; a departure
     with <7 post-onset readings or <14 days of post-onset span is
     insufficient_data (rule C / ambiguous zone).  Slow linear drift and
     returns to an earlier regime are no_change.  Onset is refined by
     walking back to the midpoint between baseline and post-onset level.
"""

import json
import math
import os
import sys

LOG10 = math.log10

# Detection thresholds (log10 dex).
FIRE = 0.06        # windowed-median shift that marks a change point
PERSIST = 0.05     # shift that must persist over the next 8 readings
DEP = 0.045        # departure from baseline that counts as a change
MATCH = 0.035      # level difference that counts as "same level"
SPIKE_MIN = 0.20   # excursion height that can be a spike


# ---------------------------------------------------------------- helpers

def median(xs):
    """Deterministic median of a non-empty list of floats."""
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    if n % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def mad(xs, centre):
    """Median absolute deviation of xs around centre."""
    return median([abs(x - centre) for x in xs])


def pct(xs, q):
    """q-th percentile (0..100) by linear interpolation on sorted data."""
    s = sorted(xs)
    if len(s) == 1:
        return s[0]
    pos = (len(s) - 1) * (q / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def rolling_median(ts, ys, idx, half_days=2.5, min_n=3):
    """Median of ys around ts[idx] within +/- half_days (falls back to the
    nearest min_n readings when the window is too sparse)."""
    t0 = ts[idx]
    lo = idx
    while lo > 0 and ts[lo - 1] >= t0 - half_days:
        lo -= 1
    hi = idx
    while hi + 1 < len(ts) and ts[hi + 1] <= t0 + half_days:
        hi += 1
    if hi - lo + 1 < min_n:
        lo = max(0, idx - min_n // 2)
        hi = min(len(ts) - 1, lo + min_n - 1)
        lo = max(0, hi - min_n + 1)
    return median(ys[lo:hi + 1])


# ---------------------------------------------------------------- floor

def floor_threshold(ts, vs):
    """Value threshold separating inactive floor readings from active
    readings, or None when no floor is detectable.

    Candidate splits are the multiplicative gaps between consecutive
    sorted values, tried largest first.  A split is accepted as a floor
    when the gap is large enough, the high side holds a real share of
    the readings (so a lone outlier or a spike peak above the bulk is
    never the "floor" boundary), and either the low readings are
    interleaved with the active ones in time, or (pure low prefix) the
    low median is at least 8x below the high median.
    """
    n = len(vs)
    if n < 4:
        return None
    order = sorted(range(n), key=lambda i: vs[i])
    sv = [vs[i] for i in order]
    gaps = []
    for j in range(1, n):
        if sv[j - 1] <= 0:
            continue
        gaps.append((sv[j] / sv[j - 1], j))
    gaps.sort(reverse=True)
    for gap, j in gaps:
        low_idx = order[:j]
        high_idx = order[j:]
        if len(low_idx) < 2 or len(high_idx) < 8:
            continue
        if len(high_idx) < 0.05 * n:
            continue
        low_med = median([vs[i] for i in low_idx])
        high_med = median([vs[i] for i in high_idx])
        if high_med <= 0 or low_med <= 0:
            continue
        # Interleaved means the low and high readings alternate
        # repeatedly in time.  A mere range overlap is not enough:
        # a spike or step is one contiguous high block whose readings
        # sit inside the low readings' overall time span (the level
        # returns to baseline after the spike), which would fake
        # interleaving and hide the change behind a "floor".
        thresh = math.sqrt(sv[j - 1] * sv[j])
        # Runs of low/high in time order; a transition only counts
        # when both neighbouring runs hold >=2 readings, so a single
        # glitch reading cannot fake an alternating floor.
        labels = [vs[i] > thresh for i in sorted(range(n), key=lambda k: ts[k])]
        runs = []
        for cur in labels:
            if runs and runs[-1][0] == cur:
                runs[-1][1] += 1
            else:
                runs.append([cur, 1])
        trans = sum(1 for a, b in zip(runs, runs[1:])
                    if a[1] >= 2 and b[1] >= 2)
        interleaved = trans >= 4
        if interleaved:
            if gap < 1.5:
                continue
            return math.sqrt(sv[j - 1] * sv[j])
        if gap >= 1.8 and low_med * 8.0 <= high_med:
            return math.sqrt(sv[j - 1] * sv[j])
    return None


# ---------------------------------------------------------------- glitches

def glitch_mask(ts, ys):
    """Mark isolated single readings far from both neighbours.

    A reading is a glitch when its log value differs from the median of
    its two neighbours by more than 0.35 dex while the neighbours agree
    within 0.15 dex.  Glitches stay active for counting/span purposes;
    this mask only excludes them from level estimation.
    """
    n = len(ys)
    mask = [False] * n
    for i in range(1, n - 1):
        neigh = median([ys[i - 1], ys[i + 1]])
        if abs(ys[i] - neigh) > 0.35 and abs(ys[i - 1] - ys[i + 1]) < 0.15:
            mask[i] = True
    return mask


# ---------------------------------------------------------------- segmentation

def change_points(ct, cy):
    """Indices where the level shifts, from windowed-median comparisons.

    For each index j, compare the median of the next 5 (and next 10)
    readings with the median of the previous 5 (and 10).  A shift fires
    when either window pair differs by more than FIRE and the shift
    persists over the next 8 readings.  Consecutive firing indices are
    merged into one change point at the first firing index.  Returns a
    list of (index, direction) with direction +1 (up) or -1 (down).
    """
    m = len(ct)
    fires = []
    for j in range(3, m - 2):
        before5 = median(cy[max(0, j - 5):j])
        after5 = median(cy[j:min(m, j + 5)])
        before10 = median(cy[max(0, j - 10):j])
        after10 = median(cy[j:min(m, j + 10)])
        d5 = after5 - before5
        d10 = after10 - before10
        d = d10 if abs(d10) >= abs(d5) else d5
        if abs(d) <= FIRE:
            continue
        persist = median(cy[j:min(m, j + 8)]) - before10
        if (d > 0 and persist <= PERSIST) or (d < 0 and persist >= -PERSIST):
            continue
        fires.append((j, 1 if d > 0 else -1))
    # Merge runs of firing indices (allow a 2-index gap inside a run).
    merged = []
    for j, direction in fires:
        if merged and j - merged[-1][0] <= 3 and direction == merged[-1][1]:
            continue
        merged.append((j, direction))
    # Drop change points less than 3 days after the previous one.
    out = []
    for j, direction in merged:
        if out and ct[j] - ct[out[-1][0]] < 3.0:
            continue
        out.append((j, direction))
    return out


def segments(ct, cy, cps):
    """Split the series at change points; each segment is a dict with its
    index range, start/end times, level (median log value) and count."""
    bounds = [0] + [j for j, _ in cps] + [len(ct)]
    segs = []
    for a, b in zip(bounds, bounds[1:]):
        if b - a < 1:
            continue
        segs.append({
            "start": a, "end": b,
            "t0": ct[a], "t1": ct[b - 1],
            "level": median(cy[a:b]),
            "count": b - a,
        })
    return segs


# ---------------------------------------------------------------- classify

def classify(ts, vs):
    """Return (label, onset_time_or_None). ts strictly increasing, vs > 0."""
    n = len(ts)
    if n < 4:
        return "insufficient_data", None
    ys = [LOG10(v) for v in vs]

    thr = floor_threshold(ts, vs)
    active = [(vs[i] > thr) if thr is not None else True for i in range(n)]
    n_active = sum(active)
    act_idx = [i for i in range(n) if active[i]]
    if n_active < 15:
        return "insufficient_data", None
    if ts[act_idx[-1]] - ts[act_idx[0]] < 14.0:
        return "insufficient_data", None

    a_ts = [ts[i] for i in act_idx]
    a_ys = [ys[i] for i in act_idx]
    gmask = glitch_mask(a_ts, a_ys)
    c_idx = [act_idx[k] for k in range(len(act_idx)) if not gmask[k]]
    if len(c_idx) < 15:
        c_idx = act_idx
    ct = [ts[i] for i in c_idx]
    cy = [ys[i] for i in c_idx]
    m = len(ct)

    cps = change_points(ct, cy)
    segs = segments(ct, cy, cps)

    # Baseline: median of the lower three quarters of the first
    # active readings (first 15 days, at least 12 readings).  Dropping
    # the top quartile resists a restart transient sitting at the start
    # of the series, and a first portion (not a segment) cannot be
    # hijacked by a dense post-change segment.
    first_end = ct[0] + 15.0
    first_vals = [y for t, y in zip(ct, cy) if t <= first_end]
    if len(first_vals) < 12:
        first_vals = cy[:12]
    srt = sorted(first_vals)
    keep = srt[:max(1, (3 * len(srt)) // 4)]
    base = median(keep)
    noise = mad(keep, base)
    if noise < 0.01:
        noise = 0.01

    sm = [rolling_median(ct, cy, k) for k in range(m)]

    # ---- spike: one excursion well above baseline that recovers ----
    spike = _find_spike(ct, cy, sm, cps, segs, base, noise)
    if spike is not None:
        return "spike_recovery", spike

    # ---- step / rise: first lasting upward departure ----
    for pos, (j, direction) in enumerate(cps):
        if direction < 0:
            continue
        pre = cy[:j]
        pre_t = ct[:j]
        if len(pre) < 6 or (pre_t and pre_t[-1] - pre_t[0] < 10.0):
            continue
        post_seg = segs[pos + 1] if pos + 1 < len(segs) else segs[-1]
        post_level = post_seg["level"]
        if post_level - base <= DEP:
            continue
        # A return to an earlier level is not a new change.
        if any(abs(post_level - s["level"]) <= MATCH
               for s in segs[:pos + 1] if s is not post_seg):
            continue
        # Must not drop back toward the baseline for a sustained
        # stretch afterwards (a transient / reversion, not a change).
        # The bar is the midpoint between baseline and post level, not
        # the post level itself: a post-step regime wander of ~0.1 dex
        # is normal and must not reject a real step.
        drop_thr = base + 0.5 * (post_level - base)
        rest = cy[j:]
        run = 0
        dropped = False
        for y in rest:
            if y < drop_thr:
                run += 1
                if run >= 5:
                    dropped = True
                    break
            else:
                run = 0
        if dropped:
            continue
        # Confirmation: >=7 readings at/after onset spanning >=14 days.
        post_n = m - j
        post_span = ct[-1] - ct[j]
        if post_n < 7 or post_span < 14.0:
            return "insufficient_data", None
        # Slow linear drift over the whole series is no_change.
        if _looks_like_drift(ct, cy, base, DEP):
            return "no_change", None
        onset = _refine_onset(ct, sm, j, base, post_level)
        # Rise vs step: still climbing after the transition settles?
        post_y = cy[j:]
        third = max(1, len(post_y) // 3)
        mid_level = median(post_y[third:2 * third]) if len(post_y) >= 3 else median(post_y)
        late_level = median(post_y[2 * third:]) if len(post_y) >= 3 else median(post_y)
        if late_level - mid_level > max(0.05, 2.0 * noise):
            # A rise starts when the climb leaves the pre-rise level,
            # not at an earlier jump into a flat regime.  Prefer the
            # last flat stretch before the climb; fall back to the
            # slope-based climb start, then to the jump onset.
            r_onset = _rise_onset(ct, sm)
            if r_onset is not None and ct[j] - 30.0 <= r_onset <= ct[-1]:
                onset = r_onset
            else:
                cs = _climb_start(ct, cy, sm)
                if cs is not None:
                    onset = ct[cs]
            return "sustained_rise", onset
        if _matches_earlier_level(segs, post_level, noise, j):
            return "no_change", None
        return "step_stable", onset

    return "no_change", None


def _find_spike(ct, cy, sm, cps, segs, base, noise):
    """Return the onset time of a spike excursion, or None.

    An excursion is a maximal interval where the smoothed level stays
    above base + SPIKE_MIN/2, peaking more than SPIKE_MIN above the
    baseline, lasting >=3 days with >=8 readings, with enough confirmed
    baseline before it (>=6 readings spanning >=10 days), followed by a
    sustained return to within half the excursion height of the
    baseline.  The peak level must not recur in another sustained
    stretch (a recurring operating level is not a spike).  A restart
    transient (brief, or at the very start with no confirmed baseline
    before it) is not a spike.
    """
    m = len(ct)
    elev_thr = base + 0.5 * SPIKE_MIN
    # Maximal intervals above elev_thr (allowing dips of <=2 readings).
    intervals = []
    i = 0
    while i < m:
        if sm[i] <= elev_thr:
            i += 1
            continue
        a = i
        dips = 0
        j = i
        while j + 1 < m:
            if sm[j + 1] > elev_thr:
                j += 1
                dips = 0
            else:
                dips += 1
                if dips > 2:
                    break
                j += 1
        intervals.append((a, j))
        i = j + 1
    for (a, b) in intervals:
        # Peak is the smoothed level's maximum: the rolling median
        # already suppresses single outliers and glitches are masked,
        # while a percentile is diluted when the interval also covers
        # a pre-spike regime and the recovery (both above the first
        # threshold), which hid genuine spikes.
        peak = max(sm[a:b + 1])
        if peak - base <= SPIKE_MIN:
            continue
        # Second pass: the excursion proper is where the level stays
        # above the recovery threshold (half the excursion height), so
        # a recovery level that sits just above the first threshold
        # does not stretch the excursion to the end of the series.
        near_thr = base + 0.5 * (peak - base)
        peak_i = a
        for k in range(a, b + 1):
            if sm[k] > sm[peak_i]:
                peak_i = k
        a2 = peak_i
        while a2 > 0 and sm[a2 - 1] > near_thr:
            a2 -= 1
        b2 = peak_i
        dips = 0
        while b2 + 1 < m:
            if sm[b2 + 1] > near_thr:
                b2 += 1
                dips = 0
            else:
                dips += 1
                if dips > 2:
                    break
                b2 += 1
        a, b = a2, b2
        pre = cy[:a]
        pre_t = ct[:a]
        if len(pre) < 6 or (pre_t and pre_t[-1] - pre_t[0] < 10.0):
            continue
        if ct[b] - ct[a] < 3.0 or (b - a + 1) < 5:
            continue
        after = sm[b + 1:]
        if len(after) < 5:
            continue
        rec = median(after[:10]) if len(after) >= 10 else median(after)
        if rec - base >= 0.5 * (peak - base):
            continue
        # The peak level must not recur elsewhere (recurring level).
        if _level_recurs(segs, peak, ct[a], ct[b]):
            continue
        # Onset: first sustained crossing of base + 0.6*(peak-base).
        thr = base + 0.6 * (peak - base)
        onset = None
        for k in range(max(0, a - 5), min(m - 1, b + 1)):
            if sm[k] > thr and (k + 1 >= m or sm[k + 1] > thr):
                onset = ct[k]
                break
        if onset is None:
            onset = ct[a]
        return onset
    return None


def _level_recurs(segs, level, t0, t1):
    """True when a sustained segment outside [t0, t1] holds (within
    0.05 dex) the same level: a recurring operating level."""
    for s in segs:
        if s["t1"] < t0 or s["t0"] > t1:
            if s["count"] >= 5 and abs(s["level"] - level) <= 0.05:
                return True
    return False


def _climb_start(ct, cy, sm):
    """Earliest index starting a sustained monotone climb: over four
    consecutive 7-day windows the level rises at each step and by
    >0.12 dex overall.  A single regime jump fails because the level
    reverses in the fourth window; a flat plateau fails the first
    rise.  Returns an index, or None.  Index-based windows (bisect),
    so it stays linear in the series length."""
    import bisect
    m = len(ct)
    end_level = median(sm[-5:])
    for k in range(m):
        t0 = ct[k]
        bounds = [bisect.bisect_left(ct, t0 + 7.0 * w) for w in range(5)]
        if bounds[4] - k < 12:
            continue
        wins = []
        ok = True
        for w in range(4):
            seg = cy[bounds[w]:bounds[w + 1]]
            if len(seg) < 4:
                ok = False
                break
            wins.append(median(seg))
        if not ok:
            continue
        # A genuine climb rises WITHIN its first window; a flat regime
        # that only jumps at a later window boundary does not.  Compare
        # the first three readings of the window with the last three
        # (a 4+ day separation, so a real climb clears the noise).
        seg0 = cy[bounds[0]:bounds[1]]
        if len(seg0) < 6 or median(seg0[-3:]) - median(seg0[:3]) <= 0.03:
            continue
        l0, l1, l2, l3 = wins
        if l1 - l0 <= 0.04 or l2 - l1 <= 0.005 or l3 - l2 <= 0.005:
            continue
        if l3 - l0 <= 0.12 or end_level - l0 <= 0.15:
            continue
        return k
    return None


def _flat_stretches(ct, sm):
    """Maximal runs where the smoothed level stays within a 0.04 dex
    band, with >=7 readings spanning >=7 days.  Returns (start, end)
    index pairs."""
    m = len(ct)
    out = []
    i = 0
    while i < m:
        lo = sm[i]
        hi = sm[i]
        j = i
        while j + 1 < m:
            v = sm[j + 1]
            if max(hi, v) - min(lo, v) > 0.04:
                break
            lo = min(lo, v)
            hi = max(hi, v)
            j += 1
        if j - i + 1 >= 7 and ct[j] - ct[i] >= 7.0:
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def _rise_onset(ct, sm):
    """Onset of a sustained rise: the end of the last flat stretch that
    is followed by a departure and a climb to a much higher end level.
    Returns a time, or None when no such stretch exists."""
    stretches = _flat_stretches(ct, sm)
    if not stretches:
        return None
    end_level = median(sm[-5:])
    best = None
    for (a, b) in stretches:
        if b >= len(ct) - 3:
            continue
        lvl = median(sm[a:b + 1])
        after = sm[b + 1:min(len(ct), b + 11)]
        if len(after) < 3:
            continue
        if median(after) - lvl <= 0.04:
            continue
        if end_level - lvl <= 0.15:
            continue
        best = b
    if best is None:
        return None
    return ct[min(best + 1, len(ct) - 1)]


def _refine_onset(ct, sm, j, base, post_level):
    """Onset as the first sustained crossing of the midpoint (in log
    space) between baseline and the post-onset level, searched in a
    window around change point j.  The change point can fire up to a
    window early (its after-window reaches into the change) or a few
    readings late, so the crossing, not the firing index, locates the
    onset.  Returns a time within the input range."""
    mid = 0.5 * (base + post_level)
    m = len(ct)
    lo = max(0, j - 5)
    hi = min(m - 1, j + 15)
    for k in range(lo, hi + 1):
        if sm[k] > mid and (k + 1 >= m or sm[k + 1] > mid):
            onset = ct[k]
            break
    else:
        onset = ct[j]
    if onset < ct[0]:
        onset = ct[0]
    if onset > ct[-1]:
        onset = ct[-1]
    return onset


def _matches_earlier_level(segs, level, noise, onset_idx):
    """True when a sustained segment that ENDS before the onset held
    (within noise) the same level as the post-onset plateau: a return to
    an earlier regime, not a new change."""
    tol = max(0.05, 2.0 * noise)
    for s in segs:
        if s["count"] >= 7 and s["end"] <= onset_idx \
                and abs(s["level"] - level) <= tol:
            return True
    return False


def _looks_like_drift(ct, cy, base, dep):
    """True when the series is well described by one slow linear trend
    with no localised jump: bin medians (10 bins over time) all lie close
    to the fitted line and the total drift is gradual."""
    m = len(ct)
    if m < 12:
        return False
    t0, t1 = ct[0], ct[-1]
    if t1 - t0 < 20.0:
        return False
    nb = 10
    bins = []
    for b in range(nb):
        lo = t0 + (t1 - t0) * b / nb
        hi = t0 + (t1 - t0) * (b + 1) / nb
        vals = [y for t, y in zip(ct, cy) if lo <= t < hi or (b == nb - 1 and t == hi)]
        if vals:
            bins.append(((lo + hi) / 2.0, median(vals)))
    if len(bins) < 6:
        return False
    xs = [b[0] for b in bins]
    ys = [b[1] for b in bins]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return False
    slope = sum((x - mx) * (y - my) for x, y in bins) / sxx
    total_drift = abs(slope) * (t1 - t0)
    if total_drift < dep:
        return False
    max_res = 0.0
    for x, y in bins:
        pred = my + slope * (x - mx)
        max_res = max(max_res, abs(y - pred))
    return max_res < 0.5 * dep


# ---------------------------------------------------------------- io

def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    ins = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not ins:
        return 0
    name = ins[0]
    stem = name[:-3]
    with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
        data = json.load(fh)
    ts = [float(t) for t in data["timestamps"]]
    vs = [float(v) for v in data["values"]]
    paired = sorted(zip(ts, vs))
    ts = [p[0] for p in paired]
    vs = [p[1] for p in paired]
    label, onset = classify(ts, vs)
    if label in ("no_change", "insufficient_data"):
        onset = None
    if onset is not None:
        onset = min(max(onset, ts[0]), ts[-1])
    out = {"label": label, "onset_time": onset}
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
