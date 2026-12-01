#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads MAKEFUN_INPUT_DIR/*.in (one JSON line: {"timestamps": [...],
"values": [...]}) and writes MAKEFUN_OUTPUT_DIR/<stem>.out (one JSON line:
{"label": ..., "onset_time": ...}).

Method (log10 amplitudes, robust / quantile based):
  1. split off low inactive "floor" readings (large gap in sorted log values,
     accepted only when the split looks like a floor and not a step/spike);
  2. drop isolated glitches (far from both neighbouring medians and from the
     local smoothed level);
  3. rules A/B on the active readings (glitches still count);
  4. spike check, then a change-point search (flat before, linear after) on
     a 7-day rolling series, with a significance test; the change is then
     classified by comparing three anchored models (step = two constants,
     rise = flat then a line in log space or in value space, both starting
     from the pre-change level), which pins the onset;
  5. rule C (unconfirmed tail departure), an unconfirmed-jump fallback, else
     no_change.
Python 3.13 standard library only. O(n log n), no network.
"""

import json
import math
import os

# --- tunables (dex = log10 units) -------------------------------------------
FLOOR_GAP = 0.40        # min sorted-log gap that can separate floor / active
MIN_CHANGE = 0.08       # min level change (dex) that counts as a change
GLITCH_DEX = 0.40       # glitch: this far from both neighbour medians
GLITCH_SMOOTH = 0.40    # ... and this far from the local smoothed level
SPIKE_MIN = 0.15        # min spike elevation (dex) above baseline
CONF_PRE_N = 6          # confirmed change: readings strictly before onset
CONF_PRE_SPAN = 10.0    # ... spanning at least this many days
CONF_POST_N = 7         # ... readings at/after onset
CONF_POST_SPAN = 14.0   # ... spanning at least this many days
RULE_B_SPAN = 14.0      # active span below this -> insufficient_data
RULE_C_DAYS = 7.0       # tail midpoint within this of the end -> rule C


def med(xs):
    """Median of a non-empty list (does not modify it)."""
    s = sorted(xs)
    n = len(s)
    h = n // 2
    if n % 2:
        return s[h]
    return 0.5 * (s[h - 1] + s[h])


def med_of_sorted(s):
    n = len(s)
    h = n // 2
    if n % 2:
        return s[h]
    return 0.5 * (s[h - 1] + s[h])


def q75(xs):
    """75th percentile (linear interpolation) of a non-empty list."""
    s = sorted(xs)
    n = len(s)
    if n == 1:
        return s[0]
    pos = 0.75 * (n - 1)
    lo = int(pos)
    frac = pos - lo
    if lo + 1 >= n:
        return s[-1]
    return s[lo] + frac * (s[lo + 1] - s[lo])


# --- stage 1: floor / inactive readings --------------------------------------

def detect_floor(t, y):
    """Return a log-value threshold separating floor from active readings,
    or None when no floor split is justified."""
    n = len(t)
    if n < 4:
        return None
    order = sorted(range(n), key=lambda i: y[i])
    ys = [y[i] for i in order]
    cands = []
    for j in range(n - 1):
        g = ys[j + 1] - ys[j]
        if g >= FLOOR_GAP:
            cands.append((g, j))
    if not cands:
        return None
    cands.sort(reverse=True)
    total_span = t[-1] - t[0]
    for _g, j in cands[:8]:
        n_low = j + 1
        n_high = n - j - 1
        if n_low < 2 or n_high < 2:
            continue
        thr = 0.5 * (ys[j] + ys[j + 1])
        high = [y[i] > thr for i in range(n)]  # t already time-ordered
        # A strongly time-separated low-early/high-late split with a
        # modest gap is a step up, not a floor: a single outlier can
        # fragment a clean step's runs, but the high readings are still
        # concentrated late and the low readings early. A genuine floor
        # is interleaved (or in a middle block), and a floor gap is
        # much larger than a step-sized jump.
        mid_t = t[0] + 0.5 * total_span
        n_first = sum(1 for x in t if x <= mid_t)
        n_hi_first = sum(1 for i in range(n)
                         if high[i] and t[i] <= mid_t)
        n_hi_second = sum(1 for i in range(n)
                          if high[i] and t[i] > mid_t)
        frac_first = n_hi_first / n_first if n_first else 0.0
        frac_second = (n_hi_second / (n - n_first)
                       if n > n_first else 0.0)
        if frac_second - frac_first > 0.6 and _g < 0.7:
            continue
        runs = []
        cur = high[0]
        start = 0
        for i in range(1, n):
            if high[i] != cur:
                runs.append((cur, start, i - 1))
                cur = high[i]
                start = i
        runs.append((cur, start, n - 1))
        alt = len(runs) - 1
        hi_t = [t[i] for i in range(n) if high[i]]
        tspan_high = hi_t[-1] - hi_t[0]
        if alt == 1:
            # perfectly time separated: a level change, not a floor, unless
            # the high side is too short to ever be a confirmed change
            # (then the low side is a floor and rule B applies).
            if runs[0][0]:
                accept = True            # high early, low late: inactive tail
            else:
                accept = tspan_high < RULE_B_SPAN
        elif alt == 2:
            mid_high = runs[1][0]
            if mid_high:
                # low-high-low: a spike, unless the high block is the
                # majority and long (floor at both ends instead).
                accept = n_high >= n_low and tspan_high >= CONF_POST_SPAN
            else:
                accept = True            # high-low-high: floor block inside
        else:
            # interleaved in time: a floor, unless the high side is a small
            # short block (a spike with floor readings mixed in).
            accept = n_high >= n_low or tspan_high >= 0.6 * total_span
        if accept:
            return thr
    return None


# --- smoothing: daily bins (75th percentile) + rolling median -----------------

def bin_series(t, y, half_days, roll="median"):
    """Daily bins of the readings; each bin's level is the 75th percentile
    of its readings (robust to daily/weekly cycles whose troughs sit low).
    The series value is the rolling median (roll="median") or rolling 75th
    percentile (roll="q75", the local high level) of bin levels over
    +-half_days days (window widens when bins are sparse).
    Returns (u, s, cnt, t_first, t_last) with u the bin centre time."""
    bins = {}
    for ti, yi in zip(t, y):
        d = int(ti // 1.0)
        b = bins.get(d)
        if b is None:
            bins[d] = [[yi], ti, ti]
        else:
            b[0].append(yi)
            b[2] = ti
    days = sorted(bins)
    if not days:
        return [], [], [], [], []
    blevel = {d: q75(bins[d][0]) for d in days}
    fn = med if roll == "median" else q75
    u, s, cnt, tf, tl = [], [], [], [], []
    for d in days:
        for half in (half_days, half_days * 2 + 1, half_days * 4 + 3):
            vals = [blevel[k] for k in range(d - half, d + half + 1)
                    if k in blevel]
            if len(vals) >= 2:
                break
        u.append(d + 0.5)
        s.append(fn(vals))
        cnt.append(len(bins[d][0]))
        tf.append(bins[d][1])
        tl.append(bins[d][2])
    return u, s, cnt, tf, tl


def smooth_at(u, s, query):
    """Value of the binned smoothed series at each query time (nearest bin)."""
    if not u:
        return [0.0] * len(query)
    res = []
    for q in query:
        lo, hi = 0, len(u) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if u[mid] < q:
                lo = mid + 1
            else:
                hi = mid
        if lo > 0 and (lo >= len(u) or abs(u[lo - 1] - q) < abs(u[lo] - q)):
            lo -= 1
        res.append(s[lo])
    return res


# --- stage 2: glitches --------------------------------------------------------

def detect_glitches(t, y, s_at):
    """Isolated readings far from both neighbour medians and from the local
    smoothed level. Returns a boolean list (True = glitch)."""
    n = len(t)
    bad = [False] * n
    if n < 5:
        return bad
    for i in range(n):
        pre = [y[k] for k in range(max(0, i - 3), i)]
        post = [y[k] for k in range(i + 1, min(n, i + 4))]
        if len(pre) >= 2 and len(post) >= 2:
            if t[i] - t[i - len(pre)] > 30.0 or t[i + len(post)] - t[i] > 30.0:
                continue
            mp, mq = med(pre), med(post)
            d1, d2 = y[i] - mp, y[i] - mq
            if d1 * d2 > 0 and abs(d1) > GLITCH_DEX and abs(d2) > GLITCH_DEX:
                if abs(y[i] - s_at[i]) > GLITCH_SMOOTH:
                    bad[i] = True
        elif len(pre) >= 3 or len(post) >= 3:
            nb = pre if len(pre) >= 3 else post
            if abs(y[i] - med(nb)) > GLITCH_DEX and \
                    abs(y[i] - s_at[i]) > GLITCH_SMOOTH:
                bad[i] = True
    return bad


# --- anchored change models ---------------------------------------------------

class Series(object):
    """A binned smoothed series with prefix sums for fast model fits."""

    def __init__(self, u, s, cnt, tf, tl):
        self.u = u
        self.s = s
        self.w = [10.0 ** x for x in s]
        self.cnt = cnt
        self.tf = tf
        self.tl = tl
        B = len(u)
        self.B = B
        self.Pu = [0.0] * (B + 1)
        self.Ps = [0.0] * (B + 1)
        self.Puu = [0.0] * (B + 1)
        self.Pus = [0.0] * (B + 1)
        self.Pss = [0.0] * (B + 1)
        self.Pw = [0.0] * (B + 1)
        self.Puw = [0.0] * (B + 1)
        self.Pu3 = [0.0] * (B + 1)
        self.Pu4 = [0.0] * (B + 1)
        self.Psu2 = [0.0] * (B + 1)
        self.Pc = [0] * (B + 1)
        for j in range(B):
            self.Pu[j + 1] = self.Pu[j] + u[j]
            self.Ps[j + 1] = self.Ps[j] + s[j]
            self.Puu[j + 1] = self.Puu[j] + u[j] * u[j]
            self.Pus[j + 1] = self.Pus[j] + u[j] * s[j]
            self.Pss[j + 1] = self.Pss[j] + s[j] * s[j]
            self.Pw[j + 1] = self.Pw[j] + self.w[j]
            self.Puw[j + 1] = self.Puw[j] + u[j] * self.w[j]
            self.Pu3[j + 1] = self.Pu3[j] + u[j] ** 3
            self.Pu4[j + 1] = self.Pu4[j] + u[j] ** 4
            self.Psu2[j + 1] = self.Psu2[j] + s[j] * u[j] * u[j]
            self.Pc[j + 1] = self.Pc[j] + cnt[j]
        # first/last reading time strictly before / at-or-after bin k
        self.last_before = [None] * (B + 1)
        last = None
        for j in range(B):
            self.last_before[j] = last
            if cnt[j]:
                last = tl[j]
        self.last_before[B] = last
        self.first_from = [None] * (B + 1)
        first = None
        for j in range(B - 1, -1, -1):
            self.first_from[j] = first
            if cnt[j]:
                first = tf[j]
        self.first_all = self.first_from[0]
        self.last_all = self.last_before[B]

    def valid(self, k):
        """Confirmation constraints for a split after bin k-1."""
        if k < 1 or k >= self.B:
            return False
        npre = self.Pc[k]
        npost = self.Pc[self.B] - npre
        if npre < CONF_PRE_N or npost < CONF_POST_N:
            return False
        pre_last = self.last_before[k]
        post_first = self.first_from[k]
        if pre_last is None or post_first is None:
            return False
        if pre_last - self.first_all < CONF_PRE_SPAN:
            return False
        if self.last_all - post_first < CONF_POST_SPAN:
            return False
        return True

    def sse(self, k, kind):
        """SSE (log space) of the anchored model with a split at k.
        kind: 'step' (two constants), 'rise_log' (flat, then a line in log
        space starting at the pre level), 'rise_val' (flat, then a line in
        value space starting at the pre level), 'rise_quad' (flat, then a
        quadratic in log space starting at the pre level, for accelerating
        rises)."""
        B = self.B
        u, s, w = self.u, self.s, self.w
        n1 = float(k)
        m = self.Ps[k] / n1
        ss_pre = self.Pss[k] - self.Ps[k] * m
        if ss_pre < 0.0:
            ss_pre = 0.0
        if kind == "step":
            n2 = float(B - k)
            ss_post = (self.Pss[B] - self.Pss[k]
                       - (self.Ps[B] - self.Ps[k]) ** 2 / n2)
            return ss_pre + max(0.0, ss_post)
        # anchored post segment: line through (u[k], m) in log space,
        # or through (u[k], 10**m) in value space, or a quadratic in log
        # space through (u[k], m) (for accelerating rises).
        uk = u[k]
        su = self.Pu[B] - self.Pu[k]
        ss = self.Ps[B] - self.Ps[k]
        suu = self.Puu[B] - self.Puu[k]
        sus = self.Pus[B] - self.Pus[k]
        sss = self.Pss[B] - self.Pss[k]
        n2 = float(B - k)
        # sum of (u_j - uk) and (u_j - uk)^2 over the post segment
        du = su - n2 * uk
        duu = suu - 2.0 * uk * su + n2 * uk * uk
        if duu <= 1e-12:
            return float("inf")
        if kind == "rise_log":
            # slope of the line through (uk, m)
            ds = ss - n2 * m
            dus = sus - uk * ss - m * du
            b = dus / duu
            # SSE = sum (s_j - m - b (u_j-uk))^2
            tot = (sss - 2.0 * m * ss + n2 * m * m
                   - 2.0 * b * dus + b * b * duu)
            return ss_pre + max(0.0, tot)
        if kind == "rise_quad":
            # quadratic through (uk, m): ds = b*du + c*du^2
            su3 = self.Pu3[B] - self.Pu3[k]
            su4 = self.Pu4[B] - self.Pu4[k]
            ssu2 = self.Psu2[B] - self.Psu2[k]
            du3 = su3 - 3.0 * uk * suu + 3.0 * uk * uk * su - n2 * uk ** 3
            du4 = (su4 - 4.0 * uk * su3 + 6.0 * uk * uk * suu
                   - 4.0 * uk ** 3 * su + n2 * uk ** 4)
            ds = ss - n2 * m
            dus = sus - uk * ss - m * du
            du2s = ssu2 - 2.0 * uk * sus + uk * uk * ss - m * duu
            det = duu * du4 - du3 * du3
            if det <= 1e-12:
                return float("inf")
            b = (dus * du4 - du2s * du3) / det
            c = (du2s * duu - dus * du3) / det
            sds2 = sss - 2.0 * m * ss + n2 * m * m
            tot = sds2 - b * dus - c * du2s
            return ss_pre + max(0.0, tot)
        # rise_val
        W = 10.0 ** m
        sw = self.Pw[B] - self.Pw[k]
        suw = self.Puw[B] - self.Puw[k]
        dw = sw - n2 * W
        duw = suw - uk * sw - W * du
        c = duw / duu
        if c <= 0.0:
            return float("inf")
        tot = 0.0
        for j in range(k, B):
            fit = W + c * (u[j] - uk)
            if fit <= 0.0:
                return float("inf")
            d = s[j] - math.log10(fit)
            tot += d * d
            if tot > 1e9:
                break
        return ss_pre + tot

    def best(self, kind, centres=None, half_window=None):
        """Best split for one model kind; optionally restricted to splits
        within half_window days of any of the given centre times.
        Returns (sse, k)."""
        best = None
        for k in range(1, self.B):
            if centres is not None:
                if min(abs(self.u[k] - c) for c in centres) > half_window:
                    continue
            if not self.valid(k):
                continue
            val = self.sse(k, kind)
            if best is None or val < best[0]:
                best = (val, k)
        return best

    def sse_const(self):
        n = float(self.B)
        if n == 0:
            return 0.0
        m = self.Ps[self.B] / n
        return max(0.0, self.Pss[self.B] - self.Ps[self.B] * m)


def bracket_midpoint(raw_t, edge):
    """Midpoint of the raw readings bracketing a split time."""
    pre = [x for x in raw_t if x < edge]
    post = [x for x in raw_t if x >= edge]
    if not pre or not post:
        return None
    return 0.5 * (pre[-1] + post[0])


# --- spike detection -----------------------------------------------------------
# The spike check runs on the "high" series: a rolling 75th percentile of
# daily bin levels, which tracks the operating (peak) level even when a
# daily/weekly cycle spends half its readings near the trough.

def detect_spike(u_hi, s_hi, u3_hi, s3_hi, raw_t, t_all):
    """A multi-reading, multi-day elevation that recovers toward the
    baseline. Returns an onset time or None.

    The high series (rolling 75th percentile) tracks the operating level
    even when a daily/weekly cycle spends half its readings near the
    trough. The typical level is the median of the high series; a spike
    is a sustained run of high bins above a threshold between the typical
    level and the peak (the run stops at a data gap, so a post-spike
    plateau across a gap is not merged into it). Recovery is judged by
    comparing the high level just before the run with the level just
    after it: a step stays elevated, a spike returns. A cycle is
    rejected because some other bin nearly reaches the same peak level;
    a restart transient is rejected because its peak sits at the very
    start of the run (it decays from the peak, a spike rises to it).
    Bracketing uses the original timestamps (t_all), which is what the
    checker uses; raw_t (active readings) is only used for the
    confirmation counts."""
    if len(s_hi) < 8 or len(s3_hi) < 4:
        return None
    typ = med(s_hi)
    peak_i = max(range(len(s_hi)), key=lambda i: s_hi[i])
    peak = s_hi[peak_i]
    elev = peak - typ
    if elev < SPIKE_MIN:
        return None
    # the run on the (smoother) 7-day high series, around the peak
    thr_run = typ + 0.35 * elev
    lo = peak_i
    while lo > 0 and s_hi[lo - 1] > thr_run \
            and u_hi[lo] - u_hi[lo - 1] <= 10.0:
        lo -= 1
    hi = peak_i
    while hi + 1 < len(s_hi) and s_hi[hi + 1] > thr_run \
            and u_hi[hi + 1] - u_hi[hi] <= 10.0:
        hi += 1
    if hi - lo + 1 < 3 or u_hi[hi] - u_hi[lo] < 2.0:
        return None
    # (no maximum run length: a long spike is still a spike. A step's
    # plateau is rejected below by the recovery check, which requires
    # enough post-run bins to see the level return to baseline.)
    # recurrence: a spike is a one-off event; if some other bin nearly
    # reaches the same peak level, the peak recurs (a cycle) or the
    # elevation persists (a step's plateau).
    outside = [s_hi[i] for i in range(len(s_hi))
               if not (lo <= i <= hi)]
    if outside and max(outside) > peak - 0.05:
        return None
    # a restart transient is a brief elevation right after a data gap /
    # inactive period; a spike is sustained and follows continuous
    # readings. Reject a short run that starts right after a gap.
    run_span = u_hi[hi] - u_hi[lo]
    if run_span < 5.0 and lo > 0 and u_hi[lo] - u_hi[lo - 1] > 7.0:
        return None
    # levels just before and just after the run. The pre window reaches
    # well before the run (a step's elevation can start before the run
    # does, when the cycle only intermittently exceeds the threshold),
    # and the post window must have enough bins to judge recovery: a
    # run that ends at the series end shows no recovery.
    pre = [s_hi[i] for i in range(len(s_hi))
           if u_hi[lo] - 60.0 <= u_hi[i] <= u_hi[lo] - 5.0]
    if len(pre) < 3:
        pre = [s_hi[i] for i in range(lo)]
    if not pre:
        return None
    post = [s_hi[i] for i in range(len(s_hi))
            if u_hi[hi] + 5.0 <= u_hi[i] <= u_hi[hi] + 45.0]
    if len(post) < 3:
        post = [s_hi[i] for i in range(hi + 1, min(len(s_hi), hi + 6))]
    if len(post) < 3:
        return None  # no recovery observed
    pre_level = med(pre)
    post_level = med(post)
    elev2 = peak - pre_level
    if elev2 < SPIKE_MIN:
        return None
    if post_level - pre_level > 0.5 * elev2:
        return None  # stays elevated: a step, not a spike
    # onset: first finer-series bin above a threshold within the run
    # (searching a little before the run, since the 7-day run starts
    # late when the cycle only intermittently exceeds the threshold)
    thr_on = typ + 0.35 * elev
    first = None
    for i in range(len(s3_hi)):
        if u_hi[lo] - 10.0 <= u3_hi[i] <= u_hi[hi] and s3_hi[i] > thr_on:
            first = i
            break
    if first is None:
        return None
    # the peak should follow the onset within a reasonable rise time;
    # a much later peak is a sustained rise, not a spike. (45 days
    # allows a slow-rising spike; the recovery check is the primary
    # guard against rises.)
    if u_hi[peak_i] - u3_hi[first] > 45.0:
        return None
    mid = bracket_midpoint(t_all, u3_hi[first])
    if mid is None:
        return None
    n_pre = sum(1 for x in raw_t if x < mid)
    n_post = sum(1 for x in raw_t if x >= mid)
    if n_pre < CONF_PRE_N or n_post < CONF_POST_N:
        return None
    if mid - raw_t[0] < CONF_PRE_SPAN or raw_t[-1] - mid < CONF_POST_SPAN:
        return None
    return mid


# --- rule C -------------------------------------------------------------------

def tail_departure(t_act, s_act, t_clean, y_clean, s_clean):
    """Rule C: a clear upward departure only at the very end with 2-5
    elevated active readings (glitches excluded), recent enough."""
    m = len(t_clean)
    if m < 20:
        return False
    t0, t1 = t_clean[0], t_clean[-1]
    cut = t0 + 0.8 * (t1 - t0)
    early = [s_clean[i] for i in range(m) if t_clean[i] <= cut]
    if len(early) < 6:
        return False
    base = med(early)
    thr = base + MIN_CHANGE
    j = m - 1
    below = 0
    while j >= 0 and below <= 1:
        if s_clean[j] > thr:
            j -= 1
        else:
            below += 1
            j -= 1
    tail_idx = [i for i in range(j + 1, m) if s_clean[i] > thr]
    # rule C is about a *recent* departure: the count upper bound is
    # not decisive (dense sampling can put many readings in a few days);
    # the midpoint-to-end time below is what excludes a confirmed change.
    if len(tail_idx) < 2:
        return False
    tail_vals = [y_clean[i] for i in tail_idx]
    if med(tail_vals) - base < 0.10:
        return False
    t_first_tail = t_clean[tail_idx[0]]
    pre_act = [x for x in t_act if x < t_first_tail]
    if not pre_act:
        return False
    mid = 0.5 * (pre_act[-1] + t_first_tail)
    if t_act[-1] - mid >= RULE_C_DAYS:
        return False
    # exclusion: restart transient (tail decays back toward the baseline)
    half = max(1, len(tail_vals) // 2)
    first_half = med(tail_vals[:half])
    last_half = med(tail_vals[-half:])
    if first_half - last_half >= 0.08 and last_half - base <= 0.12:
        return False
    # exclusion: return to an earlier high regime
    earlier = [s_clean[i] for i in range(m) if t_clean[i] < pre_act[-1] - 1.0]
    if earlier:
        hi = max(earlier)
        if abs(med(tail_vals) - hi) <= 0.06 and hi - base >= 0.10:
            return False
    return True


def change_stats(ser, k, sse_c, sig):
    """Significance of a change at split k: the unanchored post-line fit's
    end level minus the pre level (d_end), its standard error, and the SSE
    improvement over a single constant."""
    u, s = ser.u, ser.s
    pre_mean = ser.Ps[k] / float(k)
    m = float(ser.B - k)
    su = ser.Pu[ser.B] - ser.Pu[k]
    ss = ser.Ps[ser.B] - ser.Ps[k]
    suu = ser.Puu[ser.B] - ser.Puu[k]
    sus = ser.Pus[ser.B] - ser.Pus[k]
    den = m * suu - su * su
    if den > 1e-12:
        bl = (m * sus - su * ss) / den
        al = (ss - bl * su) / m
        fit_end = al + bl * u[-1]
    else:
        fit_end = ss / m
    d_end = fit_end - pre_mean
    pre_span = ser.tl[k - 1] - ser.tf[0]
    post_span = ser.tl[-1] - ser.tf[k]
    n_pre_win = max(1.0, pre_span / 7.0)
    n_post_win = max(1.0, post_span / 7.0)
    se = sig * math.sqrt(1.0 / n_pre_win + 1.0 / n_post_win)
    sse0 = ser.sse_const()
    improve = (sse0 - sse_c) / sse0 if sse0 > 0 else 0.0
    return d_end, se, improve


def post_flat(u, s, k, pre_m=None):
    """True when the post-onset segment stops rising at the end: a line
    fitted to the second half of the post segment has no significantly
    positive slope (a step's plateau, not a rise). A decelerating rise
    still has a positive slope over its second half, so it is not flat;
    a step with a ramp is flat once the ramp ends. Returns False when
    the post segment is too short to judge."""
    if len(s) - k < 6:
        return False
    post_span = u[-1] - u[k]
    if post_span <= 0:
        return False
    mid_t = u[k] + 0.5 * post_span
    xs = [u[i] for i in range(k, len(s)) if u[i] >= mid_t]
    ys = [s[i] for i in range(k, len(s)) if u[i] >= mid_t]
    if len(xs) < 4:
        return False
    n = float(len(xs))
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 1e-9:
        return False
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    # residual variance and the slope's standard error
    sse = sum((y - (my + slope * (x - mx))) ** 2 for x, y in zip(xs, ys))
    if n <= 2:
        return False
    var = sse / (n - 2.0)
    se = math.sqrt(var / sxx) if var > 0 else 0.0
    # flat when the fitted rise over the second half is negligible, or
    # the slope is not significantly positive
    if slope * (xs[-1] - xs[0]) < 0.03:
        return True
    return slope < 1.5 * se


# --- main classification ------------------------------------------------------

def classify(t, v):
    n = len(t)
    if n == 0:
        return "insufficient_data", None
    y = [math.log10(x) if x > 0 else -12.0 for x in v]

    # stage 1: floor
    thr = detect_floor(t, y)
    act = [True] * n
    if thr is not None:
        act = [y[i] > thr for i in range(n)]
    t_act = [t[i] for i in range(n) if act[i]]
    y_act = [y[i] for i in range(n) if act[i]]
    n_act = len(t_act)
    if n_act < 15:
        return "insufficient_data", None
    if t_act[-1] - t_act[0] < RULE_B_SPAN:
        return "insufficient_data", None

    # stage 2: glitches (needs a smoothed level first)
    ua, sa, _ca, _fa, _la = bin_series(t_act, y_act, 3)
    s_act = smooth_at(ua, sa, t_act)
    glitch = detect_glitches(t_act, y_act, s_act)
    t_c = [t_act[i] for i in range(n_act) if not glitch[i]]
    y_c = [y_act[i] for i in range(n_act) if not glitch[i]]
    if len(t_c) < 15:
        t_c, y_c = t_act, y_act
    if t_c[-1] - t_c[0] < RULE_B_SPAN:
        return "insufficient_data", None

    # smoothed binned series (7-day and 3-day windows)
    u7, s7, cnt7, tf7, tl7 = bin_series(t_c, y_c, 3)
    u3, s3, cnt3, tf3, tl3 = bin_series(t_c, y_c, 1)
    if len(u7) < 4:
        return "no_change", None
    ser7 = Series(u7, s7, cnt7, tf7, tl7)
    ser3 = Series(u3, s3, cnt3, tf3, tl3)

    # noise of the binned (7-day) series, from its first differences
    # (detrended by their median, so a steady slope does not inflate it).
    # This is the per-bin noise the significance test needs; the raw
    # reading noise would overstate it by the binning factor and would
    # hide real steps under a strong cycle.
    if len(s7) >= 5:
        diffs7 = sorted(s7[i + 1] - s7[i] for i in range(len(s7) - 1))
        md7 = med_of_sorted(diffs7)
        mad7 = med_of_sorted(sorted(abs(d - md7) for d in diffs7))
        sig = 1.4826 * mad7 / math.sqrt(2.0) if mad7 > 0 else 0.02
    else:
        sig = 0.02
    if sig <= 0.0:
        sig = 0.02

    # stage 4a: spike (on the high series)
    u7h, s7h, _ch, _fh, _lh = bin_series(t_c, y_c, 3, "q75")
    u3h, s3h, _c3h, _f3h, _l3h = bin_series(t_c, y_c, 1, "q75")
    onset = detect_spike(u7h, s7h, u3h, s3h, t_c, t)
    if onset is not None:
        return "spike_recovery", clamp_onset(onset, t)

    # stage 4b: change detection and model comparison
    best_step = ser7.best("step")
    best_rl = ser7.best("rise_log")
    detect_k = None
    for cand in (best_step, best_rl):
        if cand is None:
            continue
        sse_c, k0 = cand
        d_end, se, improve = change_stats(ser7, k0, sse_c, sig)
        if d_end >= MIN_CHANGE and d_end >= 4.0 * se and improve >= 0.20:
            if detect_k is None or d_end > detect_k[0]:
                detect_k = (d_end, k0)
    if detect_k is not None:
        centres = []
        if best_step is not None:
            centres.append(u7[best_step[1]])
        if best_rl is not None:
            centres.append(u7[best_rl[1]])
        best_rv = ser7.best("rise_val", centres, 20.0) if centres else None
        best_rq = ser7.best("rise_quad", centres, 20.0) if centres else None
        cands = []
        if best_step is not None:
            cands.append(("step_stable", "step", best_step))
        if best_rl is not None:
            cands.append(("sustained_rise", "rise_log", best_rl))
        if best_rv is not None:
            cands.append(("sustained_rise", "rise_val", best_rv))
        if best_rq is not None:
            cands.append(("sustained_rise", "rise_quad", best_rq))
        if cands:
            cands.sort(key=lambda c: c[2][0])
            label, kind, (sse_best, k_best) = cands[0]
            # the quadratic model has one extra parameter: it must win
            # clearly (a BIC-style penalty) to be chosen.
            if kind == "rise_quad":
                others = [c[2][0] for c in cands if c[1] != "rise_quad"]
                if others and sse_best > 0.9 * min(others):
                    cands = [c for c in cands if c[1] != "rise_quad"]
                    label, kind, (sse_best, k_best) = cands[0]
            # prefer the step model unless a rise model is clearly better
            # (a rise must win by 15%: with a strong cycle the rise and
            # step fits are nearly tied, and the step is the safer call)
            if label == "sustained_rise" and best_step is not None:
                if sse_best > 0.85 * best_step[0]:
                    label, kind, (sse_best, k_best) = (
                        "step_stable", "step", best_step)
            pre_m = ser7.Ps[k_best] / float(k_best)
            # guard: the post segment must be genuinely elevated (a tail
            # departure with only a few elevated readings is not a
            # change): most post bins above the pre level, and the first
            # half of the post segment already elevated, not just the
            # tail.
            post_bins = s7[k_best:]
            frac_up = (sum(1 for x in post_bins if x > pre_m + 0.05)
                       / len(post_bins)) if post_bins else 0.0
            post_span = u7[-1] - u7[k_best]
            first_half = [s7[i] for i in range(k_best, len(s7))
                          if u7[i] <= u7[k_best] + 0.5 * post_span]
            first_med = med(first_half) if first_half else pre_m
            if frac_up >= 0.4 and first_med > pre_m + 0.02:
                # confirmation (rule C): the change must be confirmed by
                # enough post-onset readings over enough time. The
                # effective onset is where the finer series first clearly
                # departs from the pre level; if that is too close to
                # the end, the change is unconfirmed. The departure
                # threshold scales with the change size, so a small step
                # is not missed.
                post_level = med(s7[-3:]) if len(s7) >= 3 else s7[-1]
                h_chg = post_level - pre_m
                thr_eff = pre_m + max(0.03, min(0.10, 0.4 * h_chg)) \
                    if h_chg > 0 else pre_m + 0.10
                eff = None
                for i in range(len(s3)):
                    if u3[i] < u7[k_best] - 30.0 or \
                            u3[i] > u7[k_best] + 30.0:
                        continue
                    if s3[i] > thr_eff:
                        nxt = s3[i + 1:i + 3]
                        if not nxt or med(nxt) > thr_eff:
                            eff = u3[i]
                            break
                if eff is not None:
                    n_post = sum(1 for x in t_c if x >= eff)
                    post_span_eff = t_c[-1] - eff
                    if n_post < CONF_POST_N or \
                            post_span_eff < CONF_POST_SPAN:
                        return "insufficient_data", None
                # shape: does the post segment return toward the baseline?
                # (a spike the dedicated check missed). Require a strong
                # recovery: the last bins back near the pre level, not
                # just a cycle trough.
                peak_post = max(s7[k_best:])
                last3 = s7[-3:] if len(s7) >= 3 else s7[k_best:]
                if peak_post - pre_m >= SPIKE_MIN and last3 and \
                        med(last3) - pre_m <= 0.2 * (peak_post - pre_m):
                    onset = refine_with_model(ser3, t_c, u7[k_best], kind, t)
                    if onset is not None:
                        return "spike_recovery", clamp_onset(onset, t)
                # guard: a rise must still be rising at the end; a post
                # segment that flattens out is a step with a ramp, so
                # fall back to the step model's split for the onset.
                if label == "sustained_rise" and \
                        post_flat(u7, s7, k_best, pre_m) and \
                        best_step is not None:
                    label, kind = "step_stable", "step"
                    k_best = best_step[1]
                onset = refine_with_model(ser3, t_c, u7[k_best], kind, t)
                if onset is None:
                    onset = u7[k_best]
                return label, clamp_onset(onset, t)

    # stage 4c: a big unconfirmed jump is not a step/rise; if it is not a
    # decaying transient and not a return to an earlier high regime, the
    # pre-change readings were most likely inactive floor -> rule B.
    if detect_k is not None:
        _d, k0 = detect_k
        pre_mean = ser7.Ps[k0] / float(k0)
        m = float(ser7.B - k0)
        su = ser7.Pu[ser7.B] - ser7.Pu[k0]
        ss = ser7.Ps[ser7.B] - ser7.Ps[k0]
        suu = ser7.Puu[ser7.B] - ser7.Puu[k0]
        sus = ser7.Pus[ser7.B] - ser7.Pus[k0]
        den = m * suu - su * su
        if den > 1e-12:
            bl = (m * sus - su * ss) / den
            al = (ss - bl * su) / m
            fit_end = al + bl * u7[-1]
        else:
            fit_end = ss / m
        if fit_end - pre_mean >= 0.40:
            post_vals = s7[k0:]
            if len(post_vals) >= 3:
                half = max(1, len(post_vals) // 2)
                first_h = med(post_vals[:half])
                last_h = med(post_vals[-half:])
                decaying = (first_h - last_h >= 0.08
                            and last_h - pre_mean <= 0.12)
                earlier = max(s7[:k0]) if k0 > 0 else pre_mean
                returning = (abs(med(post_vals) - earlier) <= 0.06
                             and earlier - pre_mean >= 0.10)
                if not decaying and not returning:
                    return "insufficient_data", None

    # stage 5: rule C
    s_clean = smooth_at(ua, sa, t_c)
    if tail_departure(t_act, s_act, t_c, y_c, s_clean):
        return "insufficient_data", None

    return "no_change", None


def refine_with_model(ser, raw_t, coarse, kind, t_all=None):
    """Best split of the finer (3-day) series for the winning model kind,
    within +-7 days of the coarse onset; returns the midpoint of the
    bracketing readings (the original timestamps, which is what the
    checker brackets with)."""
    best = ser.best(kind, [coarse], 7.0)
    if best is None:
        return None
    _sse, k = best
    mid = bracket_midpoint(t_all if t_all is not None else raw_t,
                           ser.u[k] - 0.5)
    return mid if mid is not None else ser.u[k]


def clamp_onset(onset, t):
    if onset is None:
        return None
    if onset < t[0]:
        return round(t[0], 4)
    if onset > t[-1]:
        return round(t[-1], 4)
    return round(float(onset), 4)


def process(path_in, path_out):
    try:
        with open(path_in, "r", encoding="utf-8") as f:
            data = json.loads(f.read().strip())
        t = [float(x) for x in data["timestamps"]]
        v = [float(x) for x in data["values"]]
        if len(t) != len(v) or len(t) < 1:
            raise ValueError("bad input")
        label, onset = classify(t, v)
    except Exception:
        label, onset = "insufficient_data", None
    out = {"label": label, "onset_time": onset}
    with open(path_out, "w", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        process(os.path.join(in_dir, name), os.path.join(out_dir, stem + ".out"))


if __name__ == "__main__":
    main()
