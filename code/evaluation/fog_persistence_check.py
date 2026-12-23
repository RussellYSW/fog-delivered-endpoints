"""Do short freezes cross the detector threshold, and would a shorter confirmation catch them?

Missed episodes shorter than 4 s usually push the score over the participant's threshold, but
only briefly, while the alarm requires about 4 s of sustained evidence. That observation is only
useful if brief crossings are rarer during non-freezing time; otherwise the confirmation rule is
doing its job. This compares how long the score stays above threshold inside freezing episodes,
by duration, with how often runs of each length occur in freeze-free recording, and tabulates
the trade-off a shorter confirmation would make.

    python fog_persistence_check.py [weargait|zhang]
"""
import os, sys  # sibling folders on the import path
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d) for d in ('common', 'training')]
import collections
import warnings

import numpy as np

import sys

import fog_common as F
if len(sys.argv) > 1 and sys.argv[1] == "zhang":
    import fog_multimodal as M
else:
    import fog_multimodal_weargait as M

warnings.filterwarnings("ignore")
LENGTHS = [0.5, 0.75, 1.0, 2.0, 3.0, 4.0]


def runs(mask, t):
    """(start, end, length in seconds) of each consecutive True stretch."""
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            out.append((t[i], t[j], (j - i + 1) * M.HOP))
            i = j + 1
        else:
            i += 1
    return out


def main():
    recs, names, owner = M.load(False)
    recs = M.normalise(recs)
    e = collections.Counter()
    for r in recs:
        e[r["subj"]] += len(r["ivs"])
    recs = [r for r in recs if e[r["subj"]] >= M.MIN_EP]
    for r in recs:
        r.pop("p", None)
    M.run(recs, np.ones(len(names), bool))
    by = collections.defaultdict(list)
    for r in recs:
        by[r["subj"]].append(r)
    pooled = np.concatenate([r["p"] for r in recs])
    q = np.unique(np.concatenate([np.geomspace(1e-4, .5, 40), np.linspace(.5, 1., 10)]))
    G = np.quantile(pooled, 1 - q)
    thr = {}
    for s, rows in by.items():
        chosen = None
        for th in G:
            fp = 0; hrs = 0.
            for r in rows:
                a = F.alarm_starts(r["p"], r["t"], th, n_of_m=M.CONF, thr_lo=th * .9, refractory=3.)
                hrs += r["nonfog_h"]; ok = np.zeros(len(a), bool)
                for on, off in r["ivs"]:
                    if len(a):
                        ok |= (a >= on - .5) & (a <= off + M.WIN)
                fp += int((~ok).sum()) if len(a) else 0
            if hrs > 0 and fp / hrs > 8.0:
                chosen = chosen if chosen is not None else th
                break
            chosen = th
        thr[s] = chosen

    ep_max = []                      # (duration, longest above-threshold run inside the episode)
    free_runs = []                   # run lengths in freeze-free time
    free_h = 0.0
    above_frac_free = []
    for r in recs:
        th = thr[r["subj"]]
        above = r["p"] >= th
        near = np.zeros(len(r["t"]), bool)
        for on, off in r["ivs"]:
            near |= (r["t"] >= on - .5) & (r["t"] <= off + M.WIN)
        for on, off in r["ivs"]:
            m = (r["t"] >= on - .5) & (r["t"] <= off + M.WIN)
            rr = runs(above & m, r["t"])
            ep_max.append((off - on, max([x[2] for x in rr], default=0.0)))
        free = ~near
        free_h += r["nonfog_h"]
        above_frac_free.append((int((above & free).sum()), int(free.sum())))
        free_runs += [x[2] for x in runs(above & free, r["t"])]

    num = sum(a for a, _ in above_frac_free); den = sum(b for _, b in above_frac_free)
    print(f"freeze-free recording {free_h:.2f} h; score above threshold in {num / den:.1%} of "
          f"freeze-free decisions")
    print(f"\n{'confirmation':>13}  {'short episodes (<4 s) with a run':>34}  "
          f"{'episodes 4 s or longer':>24}  {'freeze-free runs per hour':>26}")
    short = [m for d, m in ep_max if d < 4]
    longe = [m for d, m in ep_max if d >= 4]
    for L in LENGTHS:
        cs = sum(m >= L for m in short); cl = sum(m >= L for m in longe)
        fr = sum(x >= L for x in free_runs) / free_h if free_h else float("nan")
        print(f"{L:>11.2f} s  {cs:>20}/{len(short)} ({cs / len(short):.0%}){'':>6}"
              f"{cl:>12}/{len(longe)} ({cl / len(longe):.0%})  {fr:>20.1f}")
    print(f"\nlongest above-threshold run, median: episodes <4 s {np.median(short):.2f} s; "
          f"episodes >=4 s {np.median(longe):.2f} s; freeze-free runs {np.median(free_runs) if free_runs else 0:.2f} s "
          f"(n={len(free_runs)})")


if __name__ == "__main__":
    main()
