"""Inference for the axis-decomposition result: 95% CIs and p-values.

Point estimates alone are not reportable.  This computes, for every cohort:

  * a subject-level (cluster) bootstrap 95% CI for each arm's metric, and
  * a PAIRED bootstrap of the difference between arms -- the same resampled subjects
    are scored under both arms, so the pairing that makes the comparison powerful is
    preserved -- giving a CI and a two-sided p for the difference, and
  * across the six cohorts, an exact Wilcoxon signed-rank test on the six paired
    differences (n = 6, so the smallest attainable two-sided p is 0.031).

To make 2000 bootstrap replicates feasible, per-subject / per-threshold COUNTS are
tabulated once (episodes, detections, timely detections, false-alarm events, non-freezing
hours).  A bootstrap replicate is then a sum over resampled subjects, which is exact --
no re-scoring, no approximation.
"""
import os, sys  # sibling folders on the import path
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d) for d in ('common', 'training')]
import os, sys, time
import numpy as np
from scipy.stats import wilcoxon
import fog_common as F
import fog_stageK as K
import fog_stageK6 as K6

B_BOOT = 2000
BUDGETS = [10.0, 15.0, 20.0]
RNG = np.random.default_rng(0)
ARMS = ["K0 magnitude only (all prior stages)", "K1 per-axis features",
        "K2 K1 + explicit ML-vs-AP mismatch"]


def tabulate(bundles, tol, guard=F.WIN_S, n_thr=160):
    """-> thresholds, and per-subject count arrays [n_subj, n_thr]."""
    pooled = np.sort(np.concatenate([r["sc"] for recl in bundles for r in recl]))
    al = np.unique(np.concatenate([np.geomspace(1e-5, 0.5, n_thr),
                                   np.linspace(0.5, 1.0, 20)]))
    thr = np.array([float(np.quantile(pooled, 1 - min(a, 1.0))) for a in al])
    S = len(bundles)
    n_ep = np.zeros(S); det = np.zeros((S, len(thr))); tim = np.zeros((S, len(thr)))
    fp = np.zeros((S, len(thr))); hrs = np.zeros(S); wal = np.zeros((S, len(thr)))
    wtot = np.zeros(S)
    for i, recl in enumerate(bundles):
        for r in recl:
            hrs[i] += r["nonfog_h"]
            n_ep[i] += len(r["ivs"])
            wtot[i] += len(r["sc"])
            for j, th in enumerate(thr):
                st = F.alarm_starts(r["sc"], r["t"], th)
                wal[i, j] += int((r["sc"] >= th).sum())
                for on, off in r["ivs"]:
                    if len(st) and np.any((st >= on - 0.5) & (st <= off + guard)):
                        det[i, j] += 1
                    if len(st) and np.any((st >= on - 0.5) & (st <= on + tol)):
                        tim[i, j] += 1
                if len(st):
                    ok = np.zeros(len(st), bool)
                    for on, off in r["ivs"]:
                        ok |= (st >= on - 0.5) & (st <= off + guard)
                    fp[i, j] += int((~ok).sum())
    return dict(thr=thr, n_ep=n_ep, det=det, tim=tim, fp=fp, hrs=hrs,
                wal=wal, wtot=wtot)


def metric_at(T, idx, budget, key="det"):
    """Best recall/timely over thresholds meeting the FA budget, for a subject subset."""
    ep = T["n_ep"][idx].sum()
    h = T["hrs"][idx].sum()
    if ep == 0 or h <= 0:
        return np.nan
    rec = T[key][idx].sum(0) / ep
    fa = T["fp"][idx].sum(0) / h
    burden = T["wal"][idx].sum(0) / max(T["wtot"][idx].sum(), 1)
    ok = (fa <= budget) & (burden <= 0.5) & np.isfinite(rec)
    return float(np.nanmax(rec[ok])) if ok.any() else np.nan


def paired_boot(TA, TB, budget, key, n=B_BOOT):
    """Paired subject-level bootstrap: same resampled subjects scored under both arms."""
    S = len(TA["n_ep"])
    a0 = metric_at(TA, np.arange(S), budget, key)
    b0 = metric_at(TB, np.arange(S), budget, key)
    da, db, dd = [], [], []
    for _ in range(n):
        idx = RNG.integers(0, S, S)
        va = metric_at(TA, idx, budget, key)
        vb = metric_at(TB, idx, budget, key)
        if va == va and vb == vb:
            da.append(va); db.append(vb); dd.append(vb - va)
    da, db, dd = np.array(da), np.array(db), np.array(dd)
    if len(dd) < 50:
        return None
    # two-sided bootstrap p for "no difference": how often the sign flips
    p = 2 * min((dd <= 0).mean(), (dd >= 0).mean())
    p = min(max(p, 1.0 / len(dd)), 1.0)
    return dict(a=a0, a_ci=np.percentile(da, [2.5, 97.5]),
                b=b0, b_ci=np.percentile(db, [2.5, 97.5]),
                d=b0 - a0, d_ci=np.percentile(dd, [2.5, 97.5]), p=p)


def main(cohorts=K6.COH):
    out = {}
    for c in cohorts:
        t0 = time.time()
        recs = K6.build(c)
        if not recs:
            continue
        T = {}
        for nm in ARMS:
            b = K.loso(recs, K.ARMS[nm])
            if b:
                T[nm] = {tol: tabulate(b, tol) for tol in (2.0, 4.0)}
        if len(T) < 2:
            continue
        out[c] = T
        print(f"{F.NAME[c]:<10} tabulated {len(T)} arms, "
              f"{len(T[ARMS[0]][2.0]['n_ep'])} subjects ({time.time()-t0:.0f}s)", flush=True)

    print(f"\n{'='*118}")
    print("PAIRED SUBJECT-LEVEL BOOTSTRAP  (2000 replicates)  --  K1 per-axis  vs  "
          "K0 magnitude")
    print(f"{'='*118}")
    tests = {}
    for key, tol, lbl in [("det", 2.0, "MONITORING episode recall"),
                          ("tim", 4.0, "CUEING timely recall, 4 s")]:
        for bud in BUDGETS:
            print(f"\n--- {lbl}, at <= {int(bud)} false alarms/hour ---")
            print(f"{'cohort':<10}{'K0 magnitude (95% CI)':>28}{'K1 per-axis (95% CI)':>28}"
                  f"{'difference (95% CI)':>28}{'p':>9}")
            print("-" * 118)
            diffs = []
            for c in out:
                r = paired_boot(out[c][ARMS[0]][tol], out[c][ARMS[1]][tol], bud, key)
                if r is None:
                    continue
                diffs.append(r["d"])
                sa = "%.3f (%.3f-%.3f)" % (r["a"], r["a_ci"][0], r["a_ci"][1])
                sb = "%.3f (%.3f-%.3f)" % (r["b"], r["b_ci"][0], r["b_ci"][1])
                sd = "%+.3f (%+.3f to %+.3f)" % (r["d"], r["d_ci"][0], r["d_ci"][1])
                print(f"{F.NAME[c]:<10}{sa:>28}{sb:>28}{sd:>28}{r['p']:>9.3f}")
            if len(diffs) >= 5:
                st = wilcoxon(diffs, alternative="two-sided",
                              zero_method="wilcox", method="exact")
                smed = "median %+.3f" % np.median(diffs)
                print(f"{'ALL 6':<10}{'':>28}{'':>28}{smed:>28}"
                      f"{st.pvalue:>9.3f}   Wilcoxon signed-rank, n={len(diffs)}")
                tests[(lbl, bud)] = (np.median(diffs), st.pvalue, diffs)
    np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "..", "..", "data", "stats_axis.npz"),
             tests=np.array(tests, dtype=object),
             raw=np.array({c: {a: {t: out[c][a][t] for t in out[c][a]}
                               for a in out[c]} for c in out}, dtype=object))
    print("\n  Note: with six cohorts the smallest attainable two-sided Wilcoxon p is 0.031.")
    print("  saved stats_axis.npz")


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if x in K6.COH]
    main(a or K6.COH)
