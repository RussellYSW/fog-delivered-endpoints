"""Per-episode and per-participant detector outcomes for both multimodal cohorts, cached once.

The five submission figures draw on the same detector runs from several angles: every episode's
duration and first-alarm latency, every participant's device-derived episode count and time
frozen against annotation, and the raw score traces behind the signal examples. Fitting the
models once and saving these avoids refitting inside every figure script, and guarantees that
all panels describe the same run.

Definitions match the manuscript. Thresholds are swept per participant and stopped at the last
value before the cap would be exceeded. Detection uses the 16-of-20 persistence rule. The
episode count uses the 8-of-12 rule with alarms within 10 s collapsed into one reported event,
and time frozen is the time the score spends above the 16-of-20 threshold, as in the Results.

    python fog_outcome_cache.py
"""
import os, sys  # sibling folders on the import path
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d) for d in ('common', 'training')]
import collections, glob, os, warnings
import numpy as np
import fog_common as F

warnings.filterwarnings("ignore")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "outcome_cache.npz")
q = np.unique(np.concatenate([np.geomspace(1e-4, .5, 40), np.linspace(.5, 1., 10)]))


def sweep(M, by, conf, cap):
    pooled = np.concatenate([r["p"] for rows in by.values() for r in rows])
    G = np.quantile(pooled, 1 - q)
    thr = {}
    for s, rows in by.items():
        chosen = None
        for th in G:
            fp = 0; hrs = 0.
            for r in rows:
                a = F.alarm_starts(r["p"], r["t"], th, n_of_m=conf, thr_lo=th * .9, refractory=3.)
                hrs += r["nonfog_h"]; ok = np.zeros(len(a), bool)
                for on, off in r["ivs"]:
                    if len(a): ok |= (a >= on - .5) & (a <= off + M.WIN)
                fp += int((~ok).sum()) if len(a) else 0
            if hrs > 0 and fp / hrs > cap:
                chosen = chosen if chosen is not None else th
                break
            chosen = th
        thr[s] = chosen
    return thr


def merge(a, gap=10.0):
    if not len(a): return a
    keep = [a[0]]
    for x in a[1:]:
        if x - keep[-1] > gap: keep.append(x)
    return np.array(keep)


def cohort(name):
    if name == "zhang":
        import fog_multimodal as M
    else:
        import fog_multimodal_weargait as M
    recs, names, owner = M.load(False)
    recs = M.normalise(recs)
    e = collections.Counter()
    for r in recs: e[r["subj"]] += len(r["ivs"])
    recs = [r for r in recs if e[r["subj"]] >= M.MIN_EP]
    for r in recs: r.pop("p", None)
    M.run(recs, np.ones(len(names), bool))
    by = collections.defaultdict(list)
    for r in recs: by[r["subj"]].append(r)

    episodes = []
    for cap in (8.0, 0.0):
        thr = sweep(M, by, M.CONF, cap)
        for r in recs:
            th = thr[r["subj"]]
            a = F.alarm_starts(r["p"], r["t"], th, n_of_m=M.CONF, thr_lo=th * .9, refractory=3.)
            for on, off in r["ivs"]:
                hit = ((a >= on - .5) & (a <= off + M.WIN)) if len(a) else np.zeros(0, bool)
                lat = float(a[hit].min() - on) if len(a) and hit.any() else np.nan
                episodes.append((name, cap, r["subj"], float(on), float(off - on), lat))

    thr16 = sweep(M, by, M.CONF, 8.0)
    thr8 = sweep(M, by, (8, 12), 8.0)
    burden = []
    for s, rows in by.items():
        true_n = sum(len(r["ivs"]) for r in rows)
        true_t = sum(off - on for r in rows for on, off in r["ivs"])
        dev_n = sum(len(merge(F.alarm_starts(r["p"], r["t"], thr8[s], n_of_m=(8, 12),
                                              thr_lo=thr8[s] * .9, refractory=3.))) for r in rows)
        dev_t = sum(float((r["p"] >= thr16[s]).sum()) * M.HOP for r in rows)
        rec_t = sum(len(r["t"]) * M.HOP for r in rows)
        burden.append((name, s, true_n, dev_n, true_t, dev_t, rec_t))

    traces = []
    if name == "weargait":
        for r in recs:
            traces.append(dict(subj=r["subj"], t=r["t"].astype(np.float32),
                               p=r["p"].astype(np.float32), ivs=list(r["ivs"]),
                               thr=float(thr16[r["subj"]]), n_windows=len(r["t"])))
    print(f"{name}: {len(recs)} recordings, {len(by)} participants, "
          f"{sum(1 for x in episodes if x[1] == 8.0)} episodes cached", flush=True)
    return episodes, burden, traces


def main():
    ep, bu, tr = [], [], []
    for name in ("weargait", "zhang"):
        a, b, c = cohort(name)
        ep += a; bu += b; tr += c
    np.savez(OUT,
             episodes=np.array(ep, dtype=object),
             episode_cols=np.array(["cohort", "cap", "subject", "onset_s", "duration_s", "latency_s"]),
             burden=np.array(bu, dtype=object),
             burden_cols=np.array(["cohort", "subject", "true_count", "device_count",
                                   "true_frozen_s", "device_frozen_s", "recorded_s"]),
             traces=np.array(tr, dtype=object))
    print("saved", os.path.normpath(OUT))


if __name__ == "__main__":
    main()
