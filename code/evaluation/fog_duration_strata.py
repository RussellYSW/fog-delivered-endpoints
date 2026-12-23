"""Detection by episode duration for the two supervised multimodal detectors.

The Discussion argues that many freezing episodes end before any wearable signature can be
distinguished from ordinary step initiation. This file tests that claim with data. It takes
the detector reported in Table 3 for each cohort, sweeps each participant's threshold to the
same cap of 8 false alarms per non-freezing hour, and tabulates what happened to every
episode by its annotated duration: detected at all, cued within 4 s of onset, cued before
the episode ended, and the latency of the first alarm.

    python fog_duration_strata.py zhang
    python fog_duration_strata.py weargait
"""
import os, sys  # sibling folders on the import path
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d) for d in ('common', 'training')]
import collections
import sys
import warnings

import numpy as np

import fog_common as F

warnings.filterwarnings("ignore")

CAP = 8.0
BINS = [(0, 2, "<2 s"), (2, 4, "2-4 s"), (4, 8, "4-8 s"), (8, 16, "8-16 s"),
        (16, 1e9, ">=16 s")]


def main():
    which = sys.argv[1]
    if which == "zhang":
        import fog_multimodal as M
        label = "Zhang, all four modalities"
    else:
        import fog_multimodal_weargait as M
        label = "WearGait-PD, all fourteen devices"
    recs, names, owner = M.load(False)
    recs = M.normalise(recs)
    n_ep = collections.Counter()
    for r in recs:
        n_ep[r["subj"]] += len(r["ivs"])
    recs = [r for r in recs if n_ep[r["subj"]] >= M.MIN_EP]
    for r in recs:
        r.pop("p", None)
    M.run(recs, np.ones(len(names), bool))
    by = collections.defaultdict(list)
    for r in recs:
        by[r["subj"]].append(r)
    pooled = np.concatenate([r["p"] for r in recs])
    q = np.unique(np.concatenate([np.geomspace(1e-4, 0.5, 40), np.linspace(0.5, 1.0, 10)]))
    G = np.quantile(pooled, 1 - q)                     # same grid as Table 3

    events, FP, HR, rates = [], 0, 0.0, []
    for s, rows in by.items():
        chosen = None
        for th in G:
            cur, fp, hrs = [], 0, 0.0
            for r in rows:
                a = F.alarm_starts(r["p"], r["t"], th, n_of_m=M.CONF,
                                   thr_lo=th * 0.9, refractory=3.0)
                hrs += r["nonfog_h"]
                ok = np.zeros(len(a), bool)
                for on, off in r["ivs"]:
                    hit = ((a >= on - 0.5) & (a <= off + M.WIN)) if len(a) \
                        else np.zeros(0, bool)
                    if len(a):
                        ok |= hit
                    lat = float(a[hit].min() - on) if len(a) and hit.any() else None
                    cur.append((s, off - on, lat))
                fp += int((~ok).sum()) if len(a) else 0
            rate = fp / hrs if hrs > 0 else np.inf
            if np.isfinite(rate) and rate > CAP:
                if chosen is None:                      # strictest threshold already over cap
                    chosen = (cur, fp, hrs, rate)
                break
            chosen = (cur, fp, hrs, rate)
        cur, fp, hrs, rate = chosen
        events += cur
        FP += fp
        HR += hrs
        rates.append(rate)

    n = len(events)
    det = [e for e in events if e[2] is not None]
    c4 = sum(1 for e in det if e[2] <= 4.0)
    ce = sum(1 for e in det if e[2] <= min(4.0, e[1]))
    print(f"{label}: {len(by)} participants, {n} episodes, cap {CAP:.0f} false alarms per "
          f"non-freezing hour")
    print(f"  detected {len(det)} ({len(det) / n:.3f}); cued within 4 s {c4} ({c4 / n:.3f}); "
          f"cued before the episode ended {ce} ({ce / n:.3f})")
    print(f"  false alarms per non-freezing hour: pooled {FP / HR:.1f}; mean of per-participant "
          f"rates {np.mean([x for x in rates if np.isfinite(x)]):.1f}")
    print(f"  {'duration':<9}{'episodes':>9}{'participants':>13}{'detected':>9}{'missed':>8}"
          f"{'cued<=4 s':>10}{'cued before end':>16}{'median latency s':>17}")
    for lo, hi, lab in BINS:
        g = [e for e in events if lo <= e[1] < hi]
        if not g:
            continue
        dg = [e for e in g if e[2] is not None]
        g4 = sum(1 for e in dg if e[2] <= 4.0)
        ge = sum(1 for e in dg if e[2] <= min(4.0, e[1]))
        med = float(np.median([e[2] for e in dg])) if dg else float("nan")
        print(f"  {lab:<9}{len(g):>9}{len({e[0] for e in g}):>13}{len(dg):>9}"
              f"{(len(g) - len(dg)) / len(g):>8.0%}{g4:>10}{ge:>16}{med:>17.1f}")


if __name__ == "__main__":
    main()
