"""Detection by episode duration across false-alarm caps, including a zero-false-alarm point.

Asks whether long freezing episodes remain detectable when the detector is set so strictly
that it raises no false alarm at all, and reports the non-freezing exposure over which "no
false alarm" was observed, because zero false alarms in under an hour is weak evidence of a
low rate. For the long-episode bins it lists which participants the episodes came from,
because a result carried by one or two participants should not be stated as a property of
the detector.

    python fog_duration_caps.py weargait
    python fog_duration_caps.py zhang
"""
import os, sys  # sibling folders on the import path
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d) for d in ('common', 'training')]
import collections
import sys
import warnings

import numpy as np

import fog_common as F

warnings.filterwarnings("ignore")

CAPS = [0.0, 2.0, 8.0]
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
    G = np.quantile(pooled, 1 - q)

    for cap in CAPS:
        events, FP, HR = [], 0, 0.0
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
                if np.isfinite(rate) and rate > cap:
                    if chosen is None:
                        chosen = (cur, fp, hrs)
                    break
                chosen = (cur, fp, hrs)
            cur, fp, hrs = chosen
            events += cur
            FP += fp
            HR += hrs
        n = len(events)
        det = [e for e in events if e[2] is not None]
        c4 = sum(1 for e in det if e[2] <= 4.0)
        print(f"\n{label}, cap {cap:.0f} false alarms per non-freezing hour")
        print(f"  false alarms {FP} over {HR:.2f} non-freezing hours ({HR * 60:.0f} min), "
              f"pooled {FP / HR:.1f}/h; detected {len(det)}/{n}; cued within 4 s {c4}/{n}")
        print(f"  {'duration':<9}{'episodes':>9}{'participants':>13}{'detected':>9}{'missed':>7}"
              f"{'cued<=4 s':>10}   by participant, detected/total")
        for lo, hi, lab in BINS:
            g = [e for e in events if lo <= e[1] < hi]
            if not g:
                continue
            dg = [e for e in g if e[2] is not None]
            g4 = sum(1 for e in dg if e[2] <= 4.0)
            who = ""
            if lo >= 8:
                tot = collections.Counter(e[0] for e in g)
                hit = collections.Counter(e[0] for e in dg)
                who = ", ".join(f"{s} {hit[s]}/{k}" for s, k in tot.most_common())
            print(f"  {lab:<9}{len(g):>9}{len({e[0] for e in g}):>13}{len(dg):>9}"
                  f"{len(g) - len(dg):>7}{g4:>10}   {who}")


if __name__ == "__main__":
    main()
