"""Every AUROC in the revised paper, with a subject-level bootstrap 95% CI.

Three arms per cohort, all leave-one-subject-out, all scored on the same windows:
    frozen    frozen MOMENT embedding + MLP head          (the original submission)
    magnitude hand-crafted features from |a|              (the previous feature baseline)
    per-axis  the same features resolved into V / ML / AP (the revision)

CIs come from a cluster bootstrap over subjects (2000 replicates): subjects are resampled
with replacement and the pooled AUROC recomputed, so the interval reflects between-subject
variability rather than treating windows as independent.  Differences are tested paired,
resampling the same subjects under both arms.
"""
import os, sys  # sibling folders on the import path
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d) for d in ('common', 'training')]
import os, sys, time
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier
from scipy.stats import wilcoxon
import fog_common as F
import fog_stageK as K
import fog_stageK6 as K6

B = 2000
RNG = np.random.default_rng(0)
COH = K6.COH


def loso_scores(recs, keys):
    """-> per-subject list of (y, score) for the onset-aligned target."""
    cnt = {}
    for r in recs:
        cnt[r["subj"]] = cnt.get(r["subj"], 0) + int(r["y_maj"].sum())
    subs = [k for k, v in cnt.items() if v >= K.MIN_FOG_WIN]
    out = []
    for te in subs:
        tr = [r for r in recs if r["subj"] != te and r["subj"] in subs]
        ts = [r for r in recs if r["subj"] == te]
        if not tr or not ts:
            continue
        f = lambda r: np.concatenate([r[k] for k in keys], 1)
        X = np.concatenate([f(r) for r in tr])
        y = np.concatenate([r["y_on"] for r in tr])
        m = ~np.concatenate([r["drop"] for r in tr])
        X, y = X[m], y[m]
        if y.sum() < 5:
            continue
        w = np.where(y > 0, (len(y) - y.sum()) / max(y.sum(), 1), 1.0)
        clf = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06,
                                             max_leaf_nodes=15, l2_regularization=2.0,
                                             random_state=0).fit(X, y, sample_weight=w)
        Xt = np.concatenate([f(r) for r in ts])
        yt = np.concatenate([r["y_on"] for r in ts])
        mt = ~np.concatenate([r["drop"] for r in ts])
        if mt.sum() < 5 or len(np.unique(yt[mt])) < 2:
            continue
        out.append((yt[mt], clf.predict_proba(Xt[mt])[:, 1]))
    return out


def auroc_ci(per_subj, n=B):
    y = np.concatenate([a for a, _ in per_subj])
    p = np.concatenate([b for _, b in per_subj])
    pt = roc_auc_score(y, p)
    S = len(per_subj)
    vals = []
    for _ in range(n):
        idx = RNG.integers(0, S, S)
        yy = np.concatenate([per_subj[i][0] for i in idx])
        pp = np.concatenate([per_subj[i][1] for i in idx])
        if len(np.unique(yy)) == 2:
            vals.append(roc_auc_score(yy, pp))
    v = np.array(vals)
    return pt, np.percentile(v, [2.5, 97.5]), v


def paired_auroc(A, Bs, n=B):
    S = min(len(A), len(Bs))
    a0 = roc_auc_score(*[np.concatenate(x) for x in zip(*[(a, b) for a, b in A])][:2]) \
        if False else roc_auc_score(np.concatenate([a for a, _ in A]),
                                    np.concatenate([b for _, b in A]))
    b0 = roc_auc_score(np.concatenate([a for a, _ in Bs]),
                       np.concatenate([b for _, b in Bs]))
    d = []
    for _ in range(n):
        idx = RNG.integers(0, S, S)
        ya = np.concatenate([A[i][0] for i in idx]); pa = np.concatenate([A[i][1] for i in idx])
        yb = np.concatenate([Bs[i][0] for i in idx]); pb = np.concatenate([Bs[i][1] for i in idx])
        if len(np.unique(ya)) == 2 and len(np.unique(yb)) == 2:
            d.append(roc_auc_score(yb, pb) - roc_auc_score(ya, pa))
    d = np.array(d)
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return b0 - a0, np.percentile(d, [2.5, 97.5]), min(max(p, 1 / len(d)), 1.0)


def frozen_auroc():
    """AUROC of the original frozen-encoder detector, from its cached OOF predictions."""
    z = np.load(os.path.join(F.CODE, "oof_predictions_6cohort.npz"), allow_pickle=True)
    out = {}
    for c in COH:
        a = z[c]
        y = np.array(a[0], int); p = np.array(a[1], float); s = np.array(a[2])
        per = [(y[s == u], p[s == u]) for u in np.unique(s)
               if (s == u).sum() > 30 and len(np.unique(y[s == u])) == 2]
        if len(per) < 3:
            continue
        pt, ci, _ = auroc_ci(per)
        out[c] = (pt, ci, len(per))
    return out


def main():
    fr = frozen_auroc()
    print(f"{'='*104}\nAUROC with subject-level bootstrap 95% CI "
          f"({B} replicates)\n{'='*104}")
    print(f"{'cohort':<10}{'n':>4}{'frozen MOMENT (window label)':>32}"
          f"{'magnitude (onset label)':>28}{'per-axis (onset label)':>28}")
    print("-" * 104)
    res, diffs = {}, []
    for c in COH:
        t0 = time.time()
        recs = K6.build(c)
        A = loso_scores(recs, K.ARMS["K0 magnitude only (all prior stages)"])
        Bx = loso_scores(recs, K.ARMS["K1 per-axis features"])
        if not A or not Bx:
            continue
        pa, cia, _ = auroc_ci(A)
        pb, cib, _ = auroc_ci(Bx)
        d, dci, dp = paired_auroc(A, Bx)
        diffs.append(d)
        f = fr.get(c)
        sf = f"{f[0]:.3f} ({f[1][0]:.3f}-{f[1][1]:.3f})" if f else "n/a"
        sa = f"{pa:.3f} ({cia[0]:.3f}-{cia[1]:.3f})"
        sb = f"{pb:.3f} ({cib[0]:.3f}-{cib[1]:.3f})"
        print(f"{F.NAME[c]:<10}{len(A):>4}{sf:>32}{sa:>28}{sb:>28}")
        res[c] = dict(frozen=f, mag=(pa, cia), axis=(pb, cib), diff=(d, dci, dp),
                      n=len(A))
    print("\npaired difference, per-axis minus magnitude (same resampled subjects):")
    print(f"{'cohort':<10}{'difference (95% CI)':>34}{'p':>9}")
    print("-" * 104)
    for c in res:
        d, dci, dp = res[c]["diff"]
        print(f"{F.NAME[c]:<10}{f'{d:+.3f} ({dci[0]:+.3f} to {dci[1]:+.3f})':>34}{dp:>9.3f}")
    if len(diffs) >= 5:
        st = wilcoxon(diffs, alternative="two-sided", zero_method="wilcox", method="exact")
        print(f"{'ALL 6':<10}{f'median {np.median(diffs):+.3f}':>34}{st.pvalue:>9.3f}"
              f"   Wilcoxon signed-rank, n={len(diffs)}")
    np.savez(os.path.join(F.CODE, "auroc_ci.npz"), res=np.array(res, dtype=object))
    print("\nsaved auroc_ci.npz")


if __name__ == "__main__":
    main()
