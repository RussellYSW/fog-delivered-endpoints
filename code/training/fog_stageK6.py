"""STAGE K6 -- does the axis decomposition hold across all six cohorts?

Stage K showed, on the two cohorts whose axes are explicitly labelled, that splitting the
acceleration into mediolateral (the weight shift = wanting to step) and anteroposterior
(forward translation = actually stepping) is worth 2-3x over the magnitude that every
earlier stage used.  The question is whether that generalises.

Two cohorts label their axes; two document a convention in the source paper; two document
nothing.  So the axes are DERIVED FROM THE SIGNAL for every cohort, and the derivation is
checked against the documented conventions where they exist:

    vertical      the gravity direction (long-window mean acceleration)
    horizontal    what is left after projecting the vertical component out
    ML vs AP      within the horizontal plane, mediolateral acceleration is dominated by
                  the STRIDE frequency (one full gait cycle) while vertical and
                  anteroposterior are dominated by the STEP frequency (twice per cycle).
                  ML is therefore the horizontal direction that maximises
                  power(f_step/2) / power(f_step).

Documented conventions used for validation:
    Daphnet  x = horizontally forward (AP), y = vertical, z = horizontally lateral (ML)
    turning  y = vertical (down), z = anteroposterior, x = mediolateral (Physilog 5)
    tdcsFOG / deFOG  columns are literally AccV, AccML, AccAP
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
import fog_stageK as K

FS = 64
BUDGETS = [10.0, 15.0, 20.0, 30.0, 50.0]
COH = ["daphnet", "turning", "fogstar", "zhang", "tdcsfog", "defog"]

# columns of the loader output that correspond to (V, ML, AP), where documented
KNOWN = {"daphnet": (1, 2, 0),        # x fwd, y vert, z lateral -> V=y, ML=z, AP=x
         "turning": (1, 0, 2),        # y vert, x ML, z AP
         "tdcsfog": (0, 1, 2),        # AccV, AccML, AccAP
         "defog":   (0, 1, 2)}


def derive_axes(acc, fs=FS):
    """acc [N,3] -> [N,3] as (V, ML, AP), derived from the signal alone."""
    g = acc.mean(0)
    n = np.linalg.norm(g)
    if n < 1e-6:
        return acc.copy(), np.eye(3)
    v = g / n                                   # vertical = gravity direction
    a_v = acc @ v
    horiz = acc - np.outer(a_v, v)              # horizontal plane
    # an orthonormal basis of the horizontal plane
    tmp = np.array([1.0, 0, 0])
    if abs(v @ tmp) > 0.9:
        tmp = np.array([0, 1.0, 0])
    e1 = tmp - (tmp @ v) * v
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(v, e1)
    h1, h2 = horiz @ e1, horiz @ e2

    # dominant step frequency from the vertical axis
    x = a_v - a_v.mean()
    P = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    fr = np.fft.rfftfreq(len(x), 1 / fs)
    band = (fr >= 0.6) & (fr <= 3.0)
    if not band.any() or P[band].max() <= 0:
        return np.stack([a_v, h1, h2], 1), np.stack([v, e1, e2])
    f_step = fr[band][P[band].argmax()]
    f_stride = f_step / 2

    def bandpow(sig, f0, w=0.25):
        Q = np.abs(np.fft.rfft(sig * np.hanning(len(sig)))) ** 2
        m = (fr >= f0 - w) & (fr <= f0 + w)
        return Q[m].sum() if m.any() else 0.0

    # the horizontal direction whose stride/step power ratio is largest is mediolateral
    best, best_th = -1, 0.0
    for th in np.linspace(0, np.pi, 36, endpoint=False):
        s = np.cos(th) * h1 + np.sin(th) * h2
        s = s - s.mean()
        r = bandpow(s, f_stride) / (bandpow(s, f_step) + 1e-12)
        if r > best:
            best, best_th = r, th
    ml = np.cos(best_th) * h1 + np.sin(best_th) * h2
    ap = -np.sin(best_th) * h1 + np.cos(best_th) * h2
    e_ml = np.cos(best_th) * e1 + np.sin(best_th) * e2
    e_ap = -np.sin(best_th) * e1 + np.cos(best_th) * e2
    return np.stack([a_v, ml, ap], 1), np.stack([v, e_ml, e_ap])


def check_derivation(cohort, n_check=25):
    """Where a convention is documented, how well does the derivation agree with it?"""
    if cohort not in KNOWN:
        return None
    iv, iml, iap = KNOWN[cohort]
    L = SC.loaders()[cohort]
    cos_v, cos_ml = [], []
    for i, R in enumerate(L()):
        acc = np.asarray(R["acc"], float)
        if len(acc) < 30 * FS or not np.isfinite(acc).all():
            continue
        _, B = derive_axes(acc)
        ev = np.zeros(3); ev[iv] = 1.0
        eml = np.zeros(3); eml[iml] = 1.0
        cos_v.append(abs(float(B[0] @ ev)))
        cos_ml.append(abs(float(B[1] @ eml)))
        if len(cos_v) >= n_check:
            break
    if not cos_v:
        return None
    return float(np.median(cos_v)), float(np.median(cos_ml))


def build(cohort, use_known=False):
    L = SC.loaders()[cohort]
    recs = []
    for R in L():
        acc0 = np.asarray(R["acc"], float)
        lab = np.asarray(R["lab"]).astype(int)
        n = min(len(acc0), len(lab))
        acc0, lab = acc0[:n], lab[:n]
        if n < 30 * FS:
            continue
        bad = ~np.isfinite(acc0)
        if bad.any():
            if bad.any(1).mean() > 0.02:
                continue
            for j in range(3):
                m = ~np.isfinite(acc0[:, j])
                if m.any():
                    acc0[m, j] = np.interp(np.flatnonzero(m), np.flatnonzero(~m), acc0[~m, j])
            if not np.isfinite(acc0).all():
                continue
        if use_known and cohort in KNOWN:
            iv, iml, iap = KNOWN[cohort]
            acc = acc0[:, [iv, iml, iap]]
        else:
            acc, _ = derive_axes(acc0)
        r = K.build.__wrapped__ if hasattr(K.build, "__wrapped__") else None
        recs.append((R["subj"], acc, lab, n))
    # reuse Stage K's feature construction by feeding it the reoriented signal
    out = []
    for subj, acc, lab, n in recs:
        A = K.axis_feats(acc)
        mag = np.linalg.norm(acc, axis=1); mag = mag - np.nanmean(mag)
        m_lo = K.trail(K.bp(mag, 0.5, 3.0) ** 2, 2.0)
        m_fz = K.trail(K.bp(mag, 3.0, 8.0) ** 2, 2.0)
        m_lo_b = K.trail(K.bp(mag, 0.5, 3.0) ** 2, K.BASE)
        X_mag = np.stack([np.log1p(m_lo), np.log1p(m_fz),
                          np.log((m_fz + 1e-12) / (m_lo + 1e-12)),
                          np.log((m_lo + 1e-12) / (m_lo_b + 1e-12))], 1)
        X_ax = np.stack([v for nm in K.AX for v in
                         (np.log1p(A[nm]["lo_s"]), np.log1p(A[nm]["fz_s"]),
                          A[nm]["lo_r"], A[nm]["fz_r"])], 1)
        ml, ap = A["ML"], A["AP"]
        mis = np.stack([
            np.log((ml["lo_s"] + 1e-12) / (ap["lo_s"] + 1e-12)),
            ml["lo_r"] - ap["lo_r"],
            np.log((ml["fz_s"] + 1e-12) / (ap["lo_s"] + 1e-12)),
            np.maximum(ml["lo_r"], 0) * np.maximum(-ap["lo_r"], 0),
            np.log((A["V"]["fz_s"] + ml["fz_s"] + 1e-12) / (ap["lo_s"] + 1e-12)),
        ], 1)
        idx = np.arange(int(K.WIN * FS) - 1, n, FS)
        if len(idx) < 8:
            continue
        t = idx / FS
        ivs = F.episodes(lab)
        Lw = int(K.WIN * FS)
        y_maj = np.array([1 if lab[max(e - Lw + 1, 0):e + 1].mean() >= 0.5 else 0
                          for e in idx], np.int8)
        y_on = np.zeros(len(idx), np.int8)
        drop = np.zeros(len(idx), bool); infog = np.zeros(len(idx), bool)
        for a, b in ivs:
            y_on[(t >= a) & (t <= a + K.TAU_LAB)] = 1
            drop |= (t > a + K.TAU_LAB) & (t <= a + K.TAU_LAB + K.GUARD)
            drop |= (t >= a - K.GUARD) & (t < a)
            infog |= (t >= a) & (t <= b)
        drop |= infog & (y_on == 0)
        rec_h = n / FS / 3600
        fog_h = sum(b - a for a, b in ivs) / 3600
        out.append(dict(subj=subj, t=t, X_mag=X_mag[idx], X_ax=X_ax[idx], X_mis=mis[idx],
                        y_on=y_on, y_maj=y_maj, drop=drop, ivs=ivs,
                        nonfog_h=max(rec_h - fog_h, 0.0)))
    return out


def main(cohorts):
    print("axis derivation check against documented conventions")
    print(f"  {'cohort':<10}{'|cos| with documented V':>26}{'|cos| with documented ML':>27}")
    for c in cohorts:
        r = check_derivation(c)
        if r:
            print(f"  {F.NAME[c]:<10}{r[0]:>26.3f}{r[1]:>27.3f}")
    print("  (1.00 = the derivation recovers the documented axis exactly)\n")

    allr = {}
    for c in cohorts:
        t0 = time.time()
        recs = build(c)
        if not recs:
            print(f"{F.NAME[c]}: no recordings"); continue
        Xm = np.concatenate([r["X_mis"] for r in recs])
        y = np.concatenate([r["y_on"] for r in recs])
        k = (~np.concatenate([r["drop"] for r in recs])) & np.isfinite(Xm).all(1)
        aucs = []
        for i in range(Xm.shape[1]):
            try:
                aucs.append(roc_auc_score(y[k], Xm[k, i]))
            except Exception:
                aucs.append(np.nan)
        print(f"\n{'='*100}\n==== {F.NAME[c]} ==== {len(recs)} rec, "
              f"{len({r['subj'] for r in recs})} subj, "
              f"{sum(len(r['ivs']) for r in recs)} episodes ({time.time()-t0:.0f}s)")
        print("  mismatch-feature AUC: " +
              "  ".join(f"{a:.3f}" for a in aucs) +
              f"   (best {np.nanmax(aucs):.3f})", flush=True)
        row = {}
        for nm, keys in K.ARMS.items():
            b = K.loso(recs, keys)
            if not b:
                continue
            bc = H.calibrate(b)
            r = {}
            for tol, tl in [(2.0, "timely2"), (4.0, "timely4")]:
                for src in (b, bc):
                    fr = H.froc(src, tol)
                    for bu in BUDGETS:
                        r[(tl, bu)] = max(r.get((tl, bu), -1), H.best_at(fr, "timely", bu))
                    if tol == 2.0:
                        for bu in BUDGETS:
                            r[("monitor", bu)] = max(r.get(("monitor", bu), -1),
                                                     H.best_at(fr, "recall", bu))
                        r["fa50_monitor"] = min(r.get("fa50_monitor", 9e9),
                                                H.fa_needed(fr, "recall", 0.5))
            row[nm] = r
            print(f"  {nm:<38} mon@10={r[('monitor',10.)]:.3f} mon@20={r[('monitor',20.)]:.3f}"
                  f"  cue4@10={r[('timely4',10.)]:.3f} cue4@20={r[('timely4',20.)]:.3f}"
                  f"  | FA/h for mon 0.50 = " +
                  (f"{r['fa50_monitor']:.0f}" if r['fa50_monitor'] < 1e8 else ">1000"),
                  flush=True)
        allr[c] = row
        np.savez(os.path.join(F.CODE, "stageK6_results.npz"), res=np.array(allr, dtype=object))

    print(f"\n\n{'='*112}\nSUMMARY -- gain from decomposing the axes, all cohorts\n{'='*112}")
    for metric, lbl in [(("monitor", 10.0), "monitoring @10 FA/h"),
                        (("monitor", 20.0), "monitoring @20 FA/h"),
                        (("timely4", 10.0), "cue @4 s, @10 FA/h"),
                        (("timely4", 20.0), "cue @4 s, @20 FA/h")]:
        print(f"\n--- {lbl} ---")
        hdr = f"{'arm':<38}" + "".join(f"{F.NAME[c]:>11}" for c in cohorts) + f"{'MEAN':>9}"
        print(hdr); print("-" * len(hdr))
        for nm in K.ARMS:
            v = [allr.get(c, {}).get(nm, {}).get(metric, np.nan) for c in cohorts]
            print(f"{nm:<38}" + "".join(f"{x:>11.3f}" for x in v) + f"{np.nanmean(v):>9.3f}")
    print("\nsaved stageK6_results.npz")


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if x in COH]
    main(a or COH)
