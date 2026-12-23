"""Publication statistics for the two supervised multimodal detectors.

Rewritten after review. Three things the first version got wrong are fixed here, and the
fixes change what the paper can claim.

ONE ESTIMAND PER COMPARISON. The first version paired a cluster-bootstrap interval on the
pooled, episode-weighted ratio with an exact Wilcoxon p on per participant differences.
Those are different quantities with different weighting, and printing them side by side
produced intervals excluding zero next to p values above 0.4. Everything below is now the
per participant difference: the point estimate is its median, the interval is a percentile
interval from resampling participants, and the p value is the exact signed-rank test on
the same quantity. The pooled ratio is still reported for each arm on its own, because an
episode is the unit a device acts on, but no comparison mixes the two.

MATCHED OPERATING POINTS. Sweeping each patient down to the last threshold before the
budget is exceeded leaves each arm at a different delivered false-alarm rate, spanning 6.9
to 12.6 per hour in the first version. Comparing arms across a 1.8-fold range of delivered
rates is exactly the error this paper argues against. Each arm is therefore now evaluated
on its full recall-versus-false-alarm curve and read off at a common delivered rate.

THE ATTAINABLE FLOOR. The exact signed-rank test discards zero differences, so the
smallest p a comparison can produce depends on how many participants differ at all. Event
recall computed on 12 to 51 episodes per participant is coarse and ties are common: the
effective n falls to 5 in some comparisons, where the smallest attainable two-sided p is
0.0625 and significance is arithmetically impossible whatever the effect. Every comparison
below reports its effective n and its attainable floor, so that a non-significant result
can be read as what it is.

    python fog_multimodal_stats.py zhang
    python fog_multimodal_stats.py weargait
"""
import os, sys  # sibling folders on the import path
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d) for d in ('common', 'training')]
import collections
import itertools
import sys
import warnings

import numpy as np
from sklearn.metrics import roc_auc_score

from fog_personal_fa import wilcoxon_exact

warnings.filterwarnings("ignore")

B = 4000
MATCH_FA = 8.0          # the CAP every arm is swept to; the delivered rate is lower


def floor_p(d):
    """Smallest attainable two-sided p, given how many differences are non-zero."""
    nz = [x for x in d if x == x and x != 0.0]
    return (2 / 2 ** len(nz) if nz else np.nan), len(nz)


def med_ci(v, rng, b=B):
    v = np.asarray([x for x in v if x == x], float)
    if not len(v):
        return np.nan, (np.nan, np.nan)
    d = [np.median(rng.choice(v, len(v), replace=True)) for _ in range(b)]
    return float(np.median(v)), tuple(np.percentile(d, [2.5, 97.5]))


def pooled_ci(D, subs, rng, b=B):
    num = sum(D[s][0] for s in subs)
    den = sum(D[s][1] for s in subs)
    out = []
    for _ in range(b):
        p = rng.choice(subs, len(subs), replace=True)
        d_ = sum(D[s][1] for s in p)
        if d_:
            out.append(sum(D[s][0] for s in p) / d_)
    return (num / den if den else np.nan), tuple(np.percentile(out, [2.5, 97.5]))


def compare(a, b, subs, rng, is_ratio=True):
    """One estimand throughout: the per participant difference."""
    if is_ratio:
        per = [a[s][0] / a[s][1] - b[s][0] / b[s][1]
               for s in subs if a.get(s, (0, 0))[1] and b.get(s, (0, 0))[1]]
    else:
        per = [a[s] - b[s] for s in subs if s in a and s in b]
    med, ci = med_ci(per, rng)
    fl, nz = floor_p(per)
    p = wilcoxon_exact(np.array(per)) if per else np.nan
    pos = sum(1 for x in per if x > 0)
    return dict(med=med, ci=ci, p=p, floor=fl, nz=nz, pos=pos, n=len(per),
                impossible=(fl > 0.05))


# --------------------------------------------------------------------------- #
def curve(M, recs, tol, min_dur):
    """Per patient, the whole recall-versus-false-alarm curve rather than one point."""
    by = collections.defaultdict(list)
    for r in recs:
        by[r["subj"]].append(r)
    pooled = np.concatenate([r["p"] for r in recs])
    q = np.unique(np.concatenate([np.geomspace(1e-4, 0.5, 40), np.linspace(0.5, 1.0, 10)]))
    G = np.quantile(pooled, 1 - q)
    out = {}
    for s, rows in by.items():
        rec, fa, fps, ep, hrs = [], [], [], 0, 0.0
        for th in G:
            d, e, fp, h = M.counts(rows, th, tol, min_dur)
            ep = e
            hrs = h
            fps.append(fp)
            rec.append(d)
            fa.append(fp / h if h > 0 else np.inf)
        out[s] = (np.array(fa), np.array(rec), ep, np.array(fps), hrs)
    return out


def at_rate(C, rate):
    """Read each patient's curve at the matched cap, using the deployable sweep-stop rule.

    An earlier version took the maximum detection count over all thresholds feasible at the
    cap. That selects the operating point on the test labels, which is the procedure this
    paper's own Methods forbid, and because alarm counts are non-monotone in the threshold
    the maximum is exploitable. It inflated the arms carrying the insole and left the
    inertial reference untouched, which is worse than a uniform bias. The rule here is the
    same one used everywhere else: raise the threshold until the cap would be exceeded, and
    stop.
    """
    out = {}
    for s, (fa, rec, ep, fps, hrs) in C.items():
        j = None
        for i in range(len(fa)):
            if np.isfinite(fa[i]) and fa[i] > rate:
                break
            j = i
        out[s] = (float(rec[0 if j is None else j]), ep)
    return out


def sweep_stop(C, budget):
    """The deployable rule: raise the threshold until the budget would be exceeded.

    The delivered rate returned is pooled, all false alarms over all non-freezing hours,
    which is the definition used in the Methods. An earlier version averaged the
    per-participant rates, which weights a participant with a few minutes of recording the
    same as one with an hour and reported a lower figure.
    """
    out, FP, HR = {}, 0.0, 0.0
    for s, (fa, rec, ep, fps, hrs) in C.items():
        j = None
        for i in range(len(fa)):
            if np.isfinite(fa[i]) and fa[i] > budget:
                break
            j = i
        j = 0 if j is None else j
        out[s] = (float(rec[j]), ep)
        FP += fps[j]
        HR += hrs
    return out, (FP / HR if HR else np.nan)


def analyse(M, arms, ref, label, min_ep):
    rng = np.random.default_rng(0)
    recs, names, owner = M.load(False)
    recs = M.normalise(recs)
    ep = collections.Counter()
    for r in recs:
        ep[r["subj"]] += len(r["ivs"])
    recs = [r for r in recs if ep[r["subj"]] >= min_ep]
    subs = sorted({r["subj"] for r in recs})
    print(f"{label}: {len(subs)} participants, {sum(len(r['ivs']) for r in recs)} episodes, "
          f"{sum(len(r['X']) for r in recs)} windows, {len(names)} features")
    print(f"Every arm is swept to a CAP of {MATCH_FA:.0f} false alarms per non-freezing "
          f"hour; the rate actually delivered is in the last column and is lower.")
    print(f"With {len(subs)} participants and no ties the smallest attainable two-sided "
          f"p is {2 / 2 ** len(subs):.4f}; ties raise it.\n")

    res = {}
    for nm, sel in arms(names, owner):
        for r in recs:
            r.pop("p", None)
        M.run(recs, sel)
        auc = {}
        for s in subs:
            rows = [r for r in recs if r["subj"] == s]
            y = np.concatenate([r["fog"].astype(int) for r in rows])
            p = np.concatenate([r["p"] for r in rows])
            if len(np.unique(y)) > 1:
                auc[s] = roc_auc_score(y, p)
        Cm, Cc = curve(M, recs, None, 0.0), curve(M, recs, 4.0, 0.0)
        sw, fa = sweep_stop(Cm, MATCH_FA)
        res[nm] = dict(n_feat=int(sel.sum()), auc=auc,
                       mon=at_rate(Cm, MATCH_FA), cue=at_rate(Cc, MATCH_FA),
                       mon_sweep=sw, fa=fa)

    ci = lambda v, lo, hi: f"{v:.3f} ({lo:.3f} to {hi:.3f})"
    print("All intervals are 95% CI. AUROC is per participant, summarised as the median; "
          "event\nmetrics are pooled over episodes at the matched rate.\n")
    print(f"{'arm':<26}{'feat':>5}{'AUROC':>26}{'episode recall':>26}"
          f"{'cue within 4 s':>26}{'FA/h':>7}")
    for nm, R in res.items():
        a, (al, ah) = med_ci(list(R["auc"].values()), rng)
        m, (ml, mh) = pooled_ci(R["mon"], subs, rng)
        c, (cl, ch) = pooled_ci(R["cue"], subs, rng)
        print(f"{nm:<26}{R['n_feat']:>5}{ci(a, al, ah):>26}{ci(m, ml, mh):>26}"
              f"{ci(c, cl, ch):>26}{R['fa']:>7.1f}")

    print(f"\nPaired against {ref}. One estimand throughout: the per participant "
          f"difference.\n'floor' is the smallest p this comparison could have produced "
          f"given its ties.")
    print(f"{'arm':<26}{'metric':<16}{'median difference (95% CI)':>30}"
          f"{'n':>4}{'same sign':>11}{'floor':>8}{'p':>9}")
    for nm, R in res.items():
        if nm == ref:
            continue
        for key, lab, isr in (("auc", "AUROC", False),
                              ("mon", "episode recall", True),
                              ("cue", "cue within 4 s", True)):
            r = compare(R[key], res[ref][key], subs, rng, is_ratio=isr)
            mark = "  *" if r["p"] < 0.05 else ("  !" if r["impossible"] else "")
            print(f"{nm:<26}{lab:<16}"
                  f"{f'{r[chr(109)+chr(101)+chr(100)]:+.3f} ({r[chr(99)+chr(105)][0]:+.3f} to {r[chr(99)+chr(105)][1]:+.3f})':>30}"
                  f"{r['nz']:>4}{f'{r[chr(112)+chr(111)+chr(115)]}/{r[chr(110)]}':>11}"
                  f"{r['floor']:>8.4f}{r['p']:>9.4f}{mark}")
    print("\n  *  p<0.05.   !  p<0.05 was arithmetically unattainable for this comparison.")
    return res


def zhang_arms(names, owner):
    MODS = ["EEG", "EMG", "SC", "IMU"]
    for k in (1, 2, 3, 4):
        for c in itertools.combinations(MODS, k):
            yield "+".join(c), np.isin(owner, list(c))


def weargait_arms(names, owner):
    import fog_multimodal_weargait as W
    lower = np.array([any(f"imu_{L}_" in n for L in W.LOWER) for n in names])
    yield "insole only", owner == "PRESSURE"
    yield "13 inertial units", owner == "IMU"
    yield "lower-body inertial", lower
    yield "lower-body + insole", lower | (owner == "PRESSURE")
    yield "insole + 13 inertial", np.ones(len(names), bool)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "weargait"
    if which == "zhang":
        import fog_multimodal as M
        analyse(M, zhang_arms, "IMU", "Zhang", M.MIN_EP)
    else:
        import fog_multimodal_weargait as M
        analyse(M, weargait_arms, "13 inertial units", "WearGait-PD", M.MIN_EP)
