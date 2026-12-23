"""Every arm scored on the same onset-aligned target.

An earlier table placed the frozen foundation model's AUROC (measured on the WINDOW /
majority label: "is at least half of this 8 s window freezing?") beside the hand-crafted
arms (measured on the harder ONSET-aligned label: "did an onset occur in the last 4 s?").
Those are different questions, so the column was not comparable.

Here every arm answers the SAME onset-aligned question over the same leave-one-subject-out
participants:

    frozen MOMENT (512-d)   the cached foundation-model embedding
    magnitude               hand-crafted features from the vector magnitude only
    per-axis                the same features resolved into V / ML / AP
    MOMENT + per-axis       both, concatenated

What the encoder was given: MOMENT receives the full triaxial window ([3, 512]), so axis
information is not withheld from it.  It instance-normalises and pools the channels into a
single 512-d vector and is never asked the mediolateral-versus-anteroposterior question.
This measures whether that pooling costs anything.

Caveat reported with the result: for Daphnet, the turning cohort and FoG-STAR the cached
embeddings and the raw signal were segmented by different loaders, so those two arms sit on
slightly different window grids over the same participants; the fusion arm is therefore
restricted to the three cohorts whose grids were verified identical.
"""
import os, sys  # sibling folders on the import path
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d) for d in ('common', 'training')]
import os, sys, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from scipy.stats import wilcoxon
import fog_common as F
import fog_stageB as B
import fog_stageK as K
import fog_stageK6 as K6
import fog_stageE as E
import fog_auroc as AU

COH = K6.COH
ALIGNED_OK = ["zhang", "tdcsfog", "defog"]
HDR = ["frozen MOMENT (512-d)", "magnitude", "per-axis", "MOMENT + per-axis"]


def aligned(cohort):
    seqs = B.make_seqs(cohort)
    for s in seqs:
        s["k"] = E.subj_key(cohort, s["subj"])
    recs = K6.build(cohort)
    for r in recs:
        r["k"] = E.subj_key(cohort, r["subj"])
    idx = {}
    for s in seqs:
        idx.setdefault((s["k"], len(s["t"]), round(float(s["t"][0]), 3)), []).append(s)
    out = []
    for r in recs:
        key = (r["k"], len(r["t"]), round(float(r["t"][0]), 3))
        if idx.get(key):
            out.append((idx[key].pop(), r))
    return out


def loso_auc(seqs, keys):
    cnt = {}
    for s in seqs:
        cnt[s["k"]] = cnt.get(s["k"], 0) + int(s["y_maj"].sum())
    subs = [k for k, v in cnt.items() if v >= K.MIN_FOG_WIN]
    out = []
    for te in subs:
        tr = [s for s in seqs if s["k"] != te and s["k"] in subs]
        ts = [s for s in seqs if s["k"] == te]
        if not tr or not ts:
            continue
        def f(s):
            return np.concatenate([s[k] for k in keys], 1)
        X = np.concatenate([f(s) for s in tr])
        y = np.concatenate([s["y_on"] for s in tr])
        m = ~np.concatenate([s["drop"] for s in tr])
        X, y = X[m], y[m]
        if y.sum() < 5:
            continue
        w = np.where(y > 0, (len(y) - y.sum()) / max(y.sum(), 1), 1.0)
        clf = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06,
                                             max_leaf_nodes=15, l2_regularization=2.0,
                                             random_state=0).fit(X, y, sample_weight=w)
        Xt = np.concatenate([f(s) for s in ts])
        yt = np.concatenate([s["y_on"] for s in ts])
        mt = ~np.concatenate([s["drop"] for s in ts])
        if mt.sum() < 5 or len(np.unique(yt[mt])) < 2:
            continue
        out.append((yt[mt], clf.predict_proba(Xt[mt])[:, 1]))
    return out


def main():
    print("Every arm on the SAME onset-aligned target and the same LOSO participants.")
    print("Fusion arm restricted to cohorts with provably identical window grids.")
    print("")
    print(("%-10s" % "cohort") + "".join(("%28s" % h) for h in HDR))
    print("-" * (10 + 28 * len(HDR)))
    res = {}
    per = dict((h, []) for h in HDR)
    for c in COH:
        t0 = time.time()
        seqs = B.make_seqs(c)
        for s in seqs:
            s["k"] = E.subj_key(c, s["subj"])
        recs = K6.build(c)
        for r in recs:
            r["k"] = E.subj_key(c, r["subj"])
        row = {}
        for nm, src, keys in [(HDR[0], seqs, ["X"]),
                              (HDR[1], recs, ["X_mag"]),
                              (HDR[2], recs, ["X_mag", "X_ax"])]:
            ps = loso_auc(src, keys)
            if ps:
                pt, ci, _ = AU.auroc_ci(ps, n=1500)
                row[nm] = (pt, ci)
                per[nm].append(pt)
        if c in ALIGNED_OK:
            pr = aligned(c)
            if len(pr) >= 5:
                merged = [dict(b, X=a["X"]) for a, b in pr]
                ps = loso_auc(merged, ["X", "X_mag", "X_ax"])
                if ps:
                    pt, ci, _ = AU.auroc_ci(ps, n=1500)
                    row[HDR[3]] = (pt, ci)
                    per[HDR[3]].append(pt)
        res[c] = row
        cells = []
        for h in HDR:
            if h in row:
                cells.append("%28s" % ("%.3f (%.3f-%.3f)"
                                       % (row[h][0], row[h][1][0], row[h][1][1])))
            else:
                cells.append("%28s" % "-")
        print(("%-10s" % F.NAME[c]) + "".join(cells)
              + ("   [%.0fs]" % (time.time() - t0)), flush=True)

    cells = []
    for h in HDR:
        if per[h]:
            cells.append("%28s" % ("%.3f (n=%d)" % (np.mean(per[h]), len(per[h]))))
        else:
            cells.append("%28s" % "-")
    print("")
    print(("%-10s" % "mean") + "".join(cells))

    print("")
    print("paired difference, per-axis minus frozen MOMENT:")
    d = [res[c][HDR[2]][0] - res[c][HDR[0]][0] for c in res
         if HDR[2] in res[c] and HDR[0] in res[c]]
    if len(d) >= 5:
        st = wilcoxon(d, alternative="two-sided", zero_method="wilcox", method="exact")
        print("  median %+.3f   Wilcoxon p = %.3f   per cohort: %s"
              % (np.median(d), st.pvalue, " ".join("%+.3f" % x for x in d)))
    d2 = [res[c][HDR[3]][0] - res[c][HDR[2]][0] for c in res
          if HDR[3] in res[c] and HDR[2] in res[c]]
    if d2:
        print("  fusion minus per-axis (n=%d): %s   median %+.3f"
              % (len(d2), " ".join("%+.3f" % x for x in d2), np.median(d2)))
    np.savez(os.path.join(F.CODE, "fairauc.npz"), res=np.array(res, dtype=object))
    print("")
    print("saved fairauc.npz")


if __name__ == "__main__":
    main()
