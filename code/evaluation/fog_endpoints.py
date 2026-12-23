"""The endpoints a device is judged by, recomputed after the second review.

Four things the first version of this analysis got wrong or left out, all raised in review
and all confirmed:

PRECISION MEASURED IN ONE UNIT. The first version divided detected EPISODES by raised
ALARMS, which mixes units, and the conclusion drawn from it was wrong in direction. At
these operating points only about 5 of 287 alarms in one cohort are counted as false, so
roughly 98% of alarms fall inside a real episode: the detector does not invent episodes,
it fragments real ones, because a 3 s refractory period inside a 9 s freeze produces
several rising edges. Three quantities are reported instead, each in a single unit: alarm
precision, the share of alarms falling inside a real episode; the count a monitor would
report, after collapsing alarm starts within a merge window into one event; and the error
in that count against the annotation. The last of these is the one that decides whether a
device-derived freezing burden could serve as a trial endpoint, and it points the opposite
way from the first version: the detector under-reports heavily.

THE DELIVERED RATE, NOT THE TARGET. Sweeping to a cap of 8 false alarms per hour does not
deliver 8 per hour. The delivered rates were 2.9 and 1.2 per hour in the two cohorts, so
describing them as matched was wrong, and the two cohorts differ from each other by more
than the spread the matching was meant to remove. Every figure below is reported with the
rate actually delivered.

THE CONFIRMATION POLICY IS PART OF THE RESULT. The multimodal analyses inherited a
16-of-20 persistence rule from the single-accelerometer work. At a 0.25 s hop that asks for
4 s of accumulated evidence, which is the whole of the endpoint it is being scored on. It
suppresses timely recall roughly fourfold at no gain in false alarms, so the policy is
swept here rather than fixed, and the sensitivity is reported.

BURDEN ERROR. A monitor's clinical output is an episode count and a time-frozen fraction.
Both are computable against the annotation from data already in hand, and neither had been
reported.

    python fog_endpoints.py [rate]
"""
import os, sys  # sibling folders on the import path
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d) for d in ('common', 'training')]
import collections
import sys
import warnings

import numpy as np

import fog_common as F

warnings.filterwarnings("ignore")

COHORTS = [("Zhang", "fog_multimodal"), ("WearGait-PD", "fog_multimodal_weargait")]
POLICIES = [((1, 1), "none"), ((4, 6), "4 of 6"), ((8, 12), "8 of 12"), ((16, 20), "16 of 20")]
MERGE = 10.0            # alarm starts closer than this are one reported event


def merge(a, gap=MERGE):
    if not len(a) or gap <= 0:
        return a
    keep = [a[0]]
    for x in a[1:]:
        if x - keep[-1] > gap:
            keep.append(x)
    return np.array(keep)


def score(M, recs, cap, conf, gap=MERGE):
    by = collections.defaultdict(list)
    for r in recs:
        by[r["subj"]].append(r)
    pooled = np.concatenate([r["p"] for r in recs])
    q = np.unique(np.concatenate([np.geomspace(1e-4, 0.5, 40), np.linspace(0.5, 1.0, 10)]))
    G = np.quantile(pooled, 1 - q)
    T = collections.Counter()
    lat, burden = [], []
    for s, rows in by.items():
        best = None
        for th in G:
            ep = inep = cue4 = tp = ev = fp = 0
            hrs = 0.0
            L, dev_n, dev_t, tru_n, tru_t = [], 0, 0.0, 0, 0.0
            for r in rows:
                a = merge(F.alarm_starts(r["p"], r["t"], th, n_of_m=conf,
                                         thr_lo=th * 0.9, refractory=3.0), gap)
                hrs += r["nonfog_h"]
                ev += len(a)
                dev_n += len(a)
                ok = np.zeros(len(a), bool)
                for on, off in r["ivs"]:
                    ep += 1
                    tru_n += 1
                    tru_t += off - on
                    if len(a):
                        h = (a >= on - 0.5) & (a <= off + M.WIN)
                        ok |= h
                        if h.any():
                            tp += 1
                            d = a[h].min() - on
                            L.append(d)
                            inep += int(d <= min(4.0, off - on))
                            cue4 += int(d <= 4.0)
                fp += int((~ok).sum()) if len(a) else 0
            fa = fp / hrs if hrs > 0 else np.inf
            if np.isfinite(fa) and fa > cap:
                break
            best = (ep, inep, cue4, tp, ev, fp, hrs, L, dev_n, tru_n, tru_t)
        if best is None:
            continue
        ep, inep, cue4, tp, ev, fp, hrs, L, dev_n, tru_n, tru_t = best
        for k, v in zip(("ep", "inep", "cue4", "tp", "ev", "fp"),
                        (ep, inep, cue4, tp, ev, fp)):
            T[k] += v
        T["hrs"] += hrs
        lat += L
        if tru_n:
            burden.append((dev_n, tru_n))
    return T, np.array(lat), burden


def main():
    cap = float(sys.argv[1]) if len(sys.argv) > 1 else 8.0
    print(f"Threshold swept to a cap of {cap:.0f} false alarms per non-freezing hour; the "
          f"rate actually delivered is reported for every row.\nAlarm starts within "
          f"{MERGE:.0f} s of one another are collapsed into one reported event.\n")
    for tag, mod in COHORTS:
        M = __import__(mod)
        recs, names, owner = M.load(False)
        recs = M.normalise(recs)
        e = collections.Counter()
        for r in recs:
            e[r["subj"]] += len(r["ivs"])
        recs = [r for r in recs if e[r["subj"]] >= M.MIN_EP]
        for r in recs:
            r.pop("p", None)
        M.run(recs, np.ones(len(names), bool))
        d = np.array([off - on for r in recs for on, off in r["ivs"]])
        print(f"{tag}: {len({r['subj'] for r in recs})} participants, {len(d)} episodes, "
              f"{len(names)} features, median episode {np.median(d):.1f} s "
              f"({(d >= 4).mean():.0%} last 4 s or longer)")
        print(f"  {'confirmation':<14}{'recall':>8}{'cue<=min(4s,':>12}{'cue<=4s':>9}"
              f"{'alarm prec':>11}{'FA/h':>7}{'min lat':>9}{'med lat':>9}")
        print(f"  {'':<14}{'':>8}{'episode)':>12}")
        for conf, lab in POLICIES:
            T, lat, burden = score(M, recs, cap, conf)
            if not T["ep"]:
                continue
            alarm_prec = (T['ev'] - T['fp']) / max(T['ev'], 1)
            print(f"  {lab:<14}{T['tp'] / T['ep']:>8.3f}{T['inep'] / T['ep']:>12.3f}"
                  f"{T['cue4'] / T['ep']:>9.3f}{alarm_prec:>11.3f}"
                  f"{T['fp'] / T['hrs']:>7.1f}"
                  f"{(lat.min() if len(lat) else np.nan):>9.2f}"
                  f"{(np.median(lat) if len(lat) else np.nan):>9.2f}")
        T, lat, burden = score(M, recs, cap, (8, 12))
        dev = np.array([b[0] for b in burden], float)
        tru = np.array([b[1] for b in burden], float)
        err = (dev - tru) / np.maximum(tru, 1)
        print(f"  burden error, 8-of-12 policy: device reports {dev.sum():.0f} events "
              f"against {tru.sum():.0f} annotated episodes; per participant relative error "
              f"median {np.median(err):+.0%}, range {err.min():+.0%} to {err.max():+.0%}\n")


if __name__ == "__main__":
    main()
