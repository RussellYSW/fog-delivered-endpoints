"""STAGE K -- the intention/execution split done with the AXES, not with EMG.

An earlier analysis used EMG as the intention channel and got AUC 0.55: weak.
The diagnosis was that EMG amplitude is not the same thing as an anticipatory postural
adjustment.  An APA is a LATERAL WEIGHT SHIFT -- the centre of mass moves sideways onto the
stance leg to unload the swing leg.  That is a direction, and direction is exactly what
every analysis in this project threw away by using the acceleration MAGNITUDE.

    intention (wanting to step) : mediolateral  (ML) oscillation -- repeated weight shifts
    execution (actually going)  : anteroposterior (AP) progression -- forward translation

    freeze          ML present, AP absent      <- the mismatch
    voluntary stop  ML absent,  AP absent
    normal walking  ML present, AP present

The tdcsFOG and deFOG releases label the axes explicitly (AccV / AccML / AccAP), so no
assumption about sensor orientation is needed.

Arms (LOSO, identical event metric to every other stage):
    K0  magnitude only                    -- what all previous stages used
    K1  per-axis features, no mismatch
    K2  K1 + explicit ML-vs-AP mismatch   <- the idea under test
    K3  mismatch features alone
"""
import os, sys  # sibling folders on the import path
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d) for d in ('common', 'evaluation')]
import sys, time
import numpy as np
from scipy.signal import butter, sosfilt
from sklearn.metrics import roc_auc_score
import fog_common as F
import fog_stageC as SC
import fog_stageH as H

FS = 64
HOP = 64
WIN = 8.0
TAU_LAB = 4.0
GUARD = 3.0
BASE = 20.0
MIN_FOG_WIN = 15
BUDGETS = [10.0, 15.0, 20.0, 30.0, 50.0]
COH = ["tdcsfog", "defog"]              # axes explicitly labelled V / ML / AP


def bp(x, lo, hi, fs=FS):
    sos = butter(2, [lo / (fs / 2), min(hi, fs / 2 * 0.95) / (fs / 2)],
                 btype="band", output="sos")
    return sosfilt(sos, np.nan_to_num(x))


def trail(x, sec, fs=FS):
    n = int(sec * fs)
    cs = np.concatenate([[0.0], np.cumsum(x)])
    a = np.clip(np.arange(len(x)) - n + 1, 0, None)
    z = np.arange(len(x)) + 1
    return (cs[z] - cs[a]) / np.maximum(z - a, 1)


AX = ["V", "ML", "AP"]


def axis_feats(acc):
    """Per-axis locomotion (0.5-3 Hz) and trembling (3-8 Hz) power, short window and
    ratio to the subject's own trailing 20 s baseline."""
    out = {}
    for j, nm in enumerate(AX):
        x = acc[:, j] - np.nanmean(acc[:, j])
        lo = bp(x, 0.5, 3.0) ** 2
        fz = bp(x, 3.0, 8.0) ** 2
        lo_s, lo_b = trail(lo, 2.0), trail(lo, BASE)
        fz_s, fz_b = trail(fz, 2.0), trail(fz, BASE)
        out[nm] = dict(lo_s=lo_s, fz_s=fz_s,
                       lo_r=np.log((lo_s + 1e-12) / (lo_b + 1e-12)),
                       fz_r=np.log((fz_s + 1e-12) / (fz_b + 1e-12)))
    return out


def build(cohort):
    L = SC.loaders()[cohort]
    recs = []
    for R in L():
        acc = np.asarray(R["acc"], float)          # columns are V, ML, AP
        lab = np.asarray(R["lab"]).astype(int)
        n = min(len(acc), len(lab))
        acc, lab = acc[:n], lab[:n]
        if n < 30 * FS or not np.isfinite(acc).all():
            continue
        A = axis_feats(acc)
        mag = np.linalg.norm(acc, axis=1); mag = mag - np.nanmean(mag)
        m_lo = trail(bp(mag, 0.5, 3.0) ** 2, 2.0)
        m_fz = trail(bp(mag, 3.0, 8.0) ** 2, 2.0)
        m_lo_b = trail(bp(mag, 0.5, 3.0) ** 2, BASE)

        X_mag = np.stack([np.log1p(m_lo), np.log1p(m_fz),
                          np.log((m_fz + 1e-12) / (m_lo + 1e-12)),
                          np.log((m_lo + 1e-12) / (m_lo_b + 1e-12))], 1)
        X_ax = np.stack([v for nm in AX for v in
                         (np.log1p(A[nm]["lo_s"]), np.log1p(A[nm]["fz_s"]),
                          A[nm]["lo_r"], A[nm]["fz_r"])], 1)
        # ---- the mismatch: lateral effort without forward progress ----
        ml, ap = A["ML"], A["AP"]
        mis = np.stack([
            np.log((ml["lo_s"] + 1e-12) / (ap["lo_s"] + 1e-12)),      # ML / AP, absolute
            ml["lo_r"] - ap["lo_r"],                                   # both vs own baseline
            np.log((ml["fz_s"] + 1e-12) / (ap["lo_s"] + 1e-12)),       # lateral tremble / forward
            np.maximum(ml["lo_r"], 0) * np.maximum(-ap["lo_r"], 0),    # soft AND
            np.log((A["V"]["fz_s"] + ml["fz_s"] + 1e-12) / (ap["lo_s"] + 1e-12)),
        ], 1)

        idx = np.arange(int(WIN * FS) - 1, n, HOP)
        if len(idx) < 8:
            continue
        t = idx / FS
        ivs = F.episodes(lab)
        Lw = int(WIN * FS)
        y_maj = np.array([1 if lab[max(e - Lw + 1, 0):e + 1].mean() >= 0.5 else 0
                          for e in idx], np.int8)
        y_on = np.zeros(len(idx), np.int8)
        drop = np.zeros(len(idx), bool); infog = np.zeros(len(idx), bool)
        for a, b in ivs:
            y_on[(t >= a) & (t <= a + TAU_LAB)] = 1
            drop |= (t > a + TAU_LAB) & (t <= a + TAU_LAB + GUARD)
            drop |= (t >= a - GUARD) & (t < a)
            infog |= (t >= a) & (t <= b)
        drop |= infog & (y_on == 0)
        rec_h = n / FS / 3600
        fog_h = sum(b - a for a, b in ivs) / 3600
        recs.append(dict(subj=R["subj"], t=t, X_mag=X_mag[idx], X_ax=X_ax[idx],
                         X_mis=mis[idx], y_on=y_on, y_maj=y_maj, drop=drop, ivs=ivs,
                         nonfog_h=max(rec_h - fog_h, 0.0)))
    return recs


MIS_NAMES = ["ML/AP locomotion power (absolute)",
             "ML vs AP, both vs own baseline",
             "ML trembling / AP locomotion",
             "soft AND(ML up, AP down)",
             "(V+ML tremble) / AP locomotion"]


def diagnose(recs, cohort):
    X = np.concatenate([r["X_mis"] for r in recs])
    y = np.concatenate([r["y_on"] for r in recs])
    k = (~np.concatenate([r["drop"] for r in recs])) & np.isfinite(X).all(1)
    Xa = np.concatenate([r["X_ax"] for r in recs])
    print(f"\n--- {F.NAME[cohort]}: per-feature AUC for the onset label "
          f"(n={int(k.sum())}, pos={int(y[k].sum())}) ---")
    print(f"{'feature':<44}{'AUC':>8}")
    ax_names = [f"{nm}_{t}" for nm in AX for t in ("loco", "tremble", "loco_r", "trem_r")]
    for i, nm in enumerate(ax_names):
        try:
            print(f"  {nm:<42}{roc_auc_score(y[k], Xa[k, i]):>8.3f}")
        except Exception:
            pass
    print("  " + "-" * 50)
    for i, nm in enumerate(MIS_NAMES):
        try:
            a = roc_auc_score(y[k], X[k, i])
            flag = "  <-- the idea" + ("  (NO SIGNAL)" if abs(a - 0.5) < 0.03 else "")
            print(f"  {nm:<42}{a:>8.3f}{flag}")
        except Exception:
            pass


ARMS = {"K0 magnitude only (all prior stages)": ["X_mag"],
        "K1 per-axis features": ["X_mag", "X_ax"],
        "K2 K1 + explicit ML-vs-AP mismatch": ["X_mag", "X_ax", "X_mis"],
        "K3 mismatch features alone": ["X_mis"]}


def loso(recs, keys):
    from sklearn.ensemble import HistGradientBoostingClassifier
    cnt = {}
    for r in recs:
        cnt[r["subj"]] = cnt.get(r["subj"], 0) + int(r["y_maj"].sum())
    subs = [k for k, v in cnt.items() if v >= MIN_FOG_WIN]
    bundles = []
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
                                             random_state=0)
        clf.fit(X, y, sample_weight=w)
        bundles.append([dict(t=r["t"], sc=clf.predict_proba(f(r))[:, 1], ivs=r["ivs"],
                             nonfog_h=r["nonfog_h"]) for r in ts])
    return bundles


def main(cohorts):
    allr = {}
    for c in cohorts:
        t0 = time.time()
        print(f"\n{'='*104}\n==== {F.NAME[c]} ====", flush=True)
        recs = build(c)
        print(f"  {len(recs)} recordings, {len({r['subj'] for r in recs})} subjects, "
              f"{sum(len(r['ivs']) for r in recs)} episodes ({time.time()-t0:.0f}s)", flush=True)
        diagnose(recs, c)
        row = {}
        for nm, keys in ARMS.items():
            b = loso(recs, keys)
            if not b:
                continue
            bc = H.calibrate(b)
            r = {}
            for tol, tl in [(2.0, "timely2"), (4.0, "timely4")]:
                for src in (b, bc):
                    fr = H.froc(src, tol)
                    for bu in BUDGETS:
                        r[(tl, bu)] = max(r.get((tl, bu), -1), H.best_at(fr, "timely", bu))
                    r["fa50_" + tl] = min(r.get("fa50_" + tl, 9e9),
                                          H.fa_needed(fr, "timely", 0.5))
                    if tol == 2.0:
                        for bu in BUDGETS:
                            r[("monitor", bu)] = max(r.get(("monitor", bu), -1),
                                                     H.best_at(fr, "recall", bu))
                        r["fa50_monitor"] = min(r.get("fa50_monitor", 9e9),
                                                H.fa_needed(fr, "recall", 0.5))
            row[nm] = r
            print(f"\n  {nm}", flush=True)
            for tl, lbl in [("monitor", "monitoring"), ("timely4", "cue @4 s "),
                            ("timely2", "cue @2 s ")]:
                fa = r["fa50_" + tl]
                print(f"     {lbl} " + "  ".join(f"@{int(x)}={r[(tl,x)]:.3f}" for x in BUDGETS)
                      + "   | FA/h for 0.50 = " + (f"{fa:.0f}" if fa < 1e8 else ">1000"),
                      flush=True)
        allr[c] = row
        np.savez(os.path.join(F.CODE, "stageK_results.npz"), res=np.array(allr, dtype=object))
    print("\nsaved stageK_results.npz")


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if x in COH]
    main(a or COH)
